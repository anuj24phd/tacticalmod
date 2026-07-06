#!/usr/bin/env python3
"""
TACTICAL-MOD BENCHMARK TRAINING (v2 — with crash-resume support)
================================================================
Trains YOLOv8-X, YOLOv11-X, YOLOv12-X, RT-DETR-L on the merged corpus
with identical protocols and three fixed seeds.

NEW IN THIS VERSION: handles two kinds of resume automatically.
  * Between architectures: completed runs (results.json exists) are skipped.
  * Mid-architecture: if weights/last.pt exists for a run, we resume from
    that checkpoint rather than restarting from epoch 0.

So if your machine crashes mid-training, just re-run the same command.
Whatever epoch had finished writing last.pt is where it picks back up.

Usage:
    # Full benchmark, all four archs, one seed
    python train_benchmark.py --arch all --seed 42 \\
        --data outputs/military_unified_dataset/dataset.yaml --yes
"""

import argparse
import json
import os

# Reduce CUDA memory fragmentation — must be set before torch initializes CUDA.
# This is what lets memory-heavy models like RT-DETR-L fit on 16 GB GPUs.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ARCHITECTURES = {
    'yolov8x': {
        'loader': 'YOLO',
        'pretrained': 'yolov8x.pt',
        'family': 'cnn-single-stage',
        'overrides': {},
    },
    'yolo11x': {
        'loader': 'YOLO',
        'pretrained': 'yolo11x.pt',
        'family': 'cnn-single-stage',
        'overrides': {'batch': 8},  # C2PSA attention OOMs at 16 on a 16 GB GPU
    },
    'yolo12x': {
        'loader': 'YOLO',
        'pretrained': 'yolo12x.pt',
        'family': 'attention-cnn',
        # lr0=0.001 matches v8x/v11x and prevents the NaN divergence seen at 0.005.
        # Longer warmup (5 epochs) is an added stability aid for the attention blocks.
        'overrides': {'batch': 8, 'lr0': 0.001, 'warmup_epochs': 5.0},
    },
    'rtdetr-l': {
        'loader': 'RTDETR',
        'pretrained': 'rtdetr-l.pt',
        'family': 'transformer-real-time',
        # batch=2 is the largest that fits on a 16 GB A4000 even with expandable_segments.
        # Deformable attention's self-attention softmax allocation grows with batch and
        # OOMs at batch=4 mid-epoch despite fragmentation mitigation.
        'overrides': {'batch': 2, 'lr0': 0.0001},
    },
    'deformable_detr': {
        'loader': 'HF',
        'pretrained': 'SenseTime/deformable-detr',
        'family': 'transformer-full',
        'overrides': {'batch': 4, 'lr0': 0.00002},
    },
}

SHARED_PROTOCOL = {
    'epochs': 100, 'imgsz': 640, 'batch': 16, 'workers': 8,
    'optimizer': 'AdamW', 'lr0': 0.001, 'lrf': 0.01,
    'momentum': 0.937, 'weight_decay': 0.0005,
    'warmup_epochs': 3.0, 'warmup_momentum': 0.8, 'warmup_bias_lr': 0.1,
    'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4,
    'degrees': 10.0, 'translate': 0.1, 'scale': 0.5,
    'fliplr': 0.5, 'mosaic': 1.0, 'mixup': 0.1,
    'val': True, 'save': True, 'save_period': 25, 'plots': True,
    'pretrained': True, 'verbose': True,
}

BENCHMARK_ROOT = Path('runs/benchmark')


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def merge_protocol(arch_spec, cli_overrides):
    cfg = dict(SHARED_PROTOCOL)
    cfg.update(arch_spec.get('overrides', {}))
    cfg.update({k: v for k, v in cli_overrides.items() if v is not None})
    return cfg


def _last_completed_epoch(run_dir: Path) -> int:
    """Read results.csv and return the highest epoch number written."""
    csv_path = run_dir / 'results.csv'
    if not csv_path.exists():
        return -1
    try:
        with open(csv_path) as f:
            lines = [ln for ln in f.readlines() if ln.strip()]
        if len(lines) < 2:
            return -1
        # First non-header row — column 0 is "epoch"
        last_row = lines[-1].split(',')
        return int(float(last_row[0].strip()))
    except Exception:
        return -1


def train_ultralytics_fresh(loader_cls, arch_name, arch_spec, seed,
                             data_yaml, run_name, cfg, device):
    """Start training from a pretrained backbone (epoch 0)."""
    print(f"\n📥 Loading {arch_name} from {arch_spec['pretrained']}")
    try:
        model = loader_cls(arch_spec['pretrained'])
    except Exception as e:
        print(f"❌ Cannot load {arch_spec['pretrained']}: {e}")
        print(f"   Hint: pip install --upgrade ultralytics")
        return None

    kwargs = dict(cfg)
    kwargs.update({
        'data': data_yaml, 'device': device, 'seed': seed,
        'project': str(BENCHMARK_ROOT), 'name': run_name, 'exist_ok': True,
    })

    print(f"\n🎬 Training {arch_name} | seed={seed} | "
          f"epochs={kwargs['epochs']} | batch={kwargs['batch']} | lr0={kwargs['lr0']}")
    t0 = time.time()
    model.train(**kwargs)
    elapsed = time.time() - t0

    print(f"\n📊 Final validation: {arch_name} seed={seed}")
    val = model.val()
    return _build_result(arch_name, arch_spec, seed, val, elapsed,
                          kwargs['epochs'], run_name)


def train_ultralytics_resume(loader_cls, arch_name, arch_spec, seed,
                              run_dir, cfg, run_name):
    """Resume from last.pt where the previous run stopped."""
    last_ckpt = run_dir / 'weights' / 'last.pt'
    last_epoch = _last_completed_epoch(run_dir)
    target_epochs = cfg['epochs']

    print(f"\n🔄 RESUME: found {last_ckpt}")
    print(f"   Last completed epoch in results.csv: {last_epoch}")
    print(f"   Target epochs: {target_epochs}")

    if last_epoch >= target_epochs - 1:
        print(f"   Training appears already complete; running validation only.")
        try:
            model = loader_cls(str(last_ckpt))
            val = model.val()
            return _build_result(arch_name, arch_spec, seed, val, 0.0,
                                  target_epochs, run_name)
        except Exception as e:
            print(f"   ⚠️  Validation-only path failed: {e}")
            return None

    try:
        model = loader_cls(str(last_ckpt))
        print(f"   Calling model.train(resume=True) ...")
        t0 = time.time()
        model.train(resume=True)
        elapsed = time.time() - t0

        print(f"\n📊 Final validation: {arch_name} seed={seed}")
        val = model.val()
        return _build_result(arch_name, arch_spec, seed, val, elapsed,
                              target_epochs, run_name)
    except Exception as e:
        print(f"   ❌ Resume failed: {e}")
        print(f"   The checkpoint may be corrupt or written mid-flush.")
        print(f"   Options:")
        print(f"     1. Delete {run_dir} entirely to start fresh")
        print(f"     2. Try last.pt from an earlier save_period checkpoint")
        return None


def _build_result(arch_name, arch_spec, seed, val, elapsed, epochs, run_name):
    return {
        'architecture': arch_name,
        'family': arch_spec['family'],
        'seed': seed,
        'mAP_50': float(val.box.map50),
        'mAP_50_95': float(val.box.map),
        'precision': float(val.box.mp),
        'recall': float(val.box.mr),
        'training_time_seconds': elapsed,
        'epochs_completed': epochs,
        'run_dir': str(BENCHMARK_ROOT / run_name),
    }


def train_ultralytics(arch_name, arch_spec, seed, data_yaml, run_name, cfg, device):
    """Dispatch: resume if checkpoint exists, otherwise train fresh."""
    from ultralytics import YOLO, RTDETR
    loader_cls = YOLO if arch_spec['loader'] == 'YOLO' else RTDETR

    run_dir = BENCHMARK_ROOT / run_name
    last_ckpt = run_dir / 'weights' / 'last.pt'

    if last_ckpt.exists():
        return train_ultralytics_resume(loader_cls, arch_name, arch_spec,
                                          seed, run_dir, cfg, run_name)
    else:
        return train_ultralytics_fresh(loader_cls, arch_name, arch_spec,
                                         seed, data_yaml, run_name, cfg, device)


def train_deformable_detr(*args, **kwargs):
    print("\n⚠️  Deformable DETR uses a separate HF harness — skipping.")
    return None


def run_one(arch_name, seed, data_yaml, cli_overrides, device):
    if arch_name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {arch_name}")

    arch_spec = ARCHITECTURES[arch_name]
    cfg = merge_protocol(arch_spec, cli_overrides)
    set_all_seeds(seed)
    run_name = f"{arch_name}_seed{seed}"
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)

    # Skip if final result already written
    marker = BENCHMARK_ROOT / run_name / 'results.json'
    if marker.exists():
        print(f"⏭️  {run_name} already complete (results.json found). Skipping.")
        with open(marker) as f:
            return json.load(f)

    if arch_spec['loader'] == 'HF':
        result = train_deformable_detr()
    else:
        result = train_ultralytics(arch_name, arch_spec, seed, data_yaml,
                                    run_name, cfg, device)

    if result is not None:
        with open(marker, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"✅ Saved {marker}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--arch', type=str, default='all',
        help=f'Architecture or comma-list or "all". Options: {list(ARCHITECTURES.keys())}')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--seeds', type=str, default='42,123,456')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch', type=int, default=None)
    parser.add_argument('--imgsz', type=int, default=None)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--yes', action='store_true', help='Skip confirmation')
    args = parser.parse_args()

    print("=" * 72)
    print("🚀 TACTICAL-MOD BENCHMARK TRAINING (with resume support)")
    print("=" * 72)

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"❌ Dataset YAML not found: {data_yaml}")
        sys.exit(1)

    device = args.device if args.device else (0 if torch.cuda.is_available() else 'cpu')

    if args.arch == 'all':
        arch_list = [a for a in ARCHITECTURES if a != 'deformable_detr']
    else:
        arch_list = [a.strip() for a in args.arch.split(',')]
        bad = set(arch_list) - set(ARCHITECTURES.keys())
        if bad:
            print(f"❌ Unknown: {bad}")
            sys.exit(1)

    seeds = [args.seed] if args.seed is not None else [int(s) for s in args.seeds.split(',')]
    cli_overrides = {'epochs': args.epochs, 'batch': args.batch,
                     'imgsz': args.imgsz, 'workers': args.workers}

    n_runs = len(arch_list) * len(seeds)
    est_days = n_runs * 3
    print(f"\n📋 Plan: {len(arch_list)} arch × {len(seeds)} seeds = {n_runs} runs")
    print(f"   Architectures: {arch_list}")
    print(f"   Seeds: {seeds}")
    print(f"   Device: {device}")
    print(f"   Rough estimate: ~{est_days} GPU-days at 100 epochs")
    print(f"   (Completed runs and partial-checkpoint runs auto-resume.)")

    if n_runs > 1 and not args.yes:
        if input("\n▶️  Proceed? [y/N]: ").lower() != 'y':
            print("⏸️  Cancelled.")
            return

    all_results = []
    for arch_name in arch_list:
        for seed in seeds:
            print(f"\n{'#' * 72}\n# Run {len(all_results)+1}/{n_runs}: "
                  f"{arch_name} seed={seed}\n{'#' * 72}")
            try:
                r = run_one(arch_name, seed, str(data_yaml), cli_overrides, device)
                if r is not None:
                    all_results.append(r)
            except KeyboardInterrupt:
                print("\n⏸️  Interrupted. Partial results preserved.")
                print("   Re-run this command to resume from the current checkpoint.")
                break
            except Exception as e:
                print(f"\n❌ Run failed: {e}")
                import traceback; traceback.print_exc()

    print(f"\n{'=' * 72}\n✅ BENCHMARK TRAINING COMPLETE\n{'=' * 72}")
    print(f"\n📊 Completed {len(all_results)} / {n_runs} runs")
    for r in all_results:
        print(f"   {r['architecture']:18} seed={r['seed']:4}  "
              f"mAP@0.5={r['mAP_50']:.4f}  mAP@0.5:0.95={r['mAP_50_95']:.4f}")

    if all_results:
        with open(BENCHMARK_ROOT / 'all_results.json', 'w') as f:
            json.dump(all_results, f, indent=2)

    print("\n🎯 Next: python evaluate_benchmark.py --runs-dir runs/benchmark --data " + str(data_yaml))


if __name__ == '__main__':
    main()
