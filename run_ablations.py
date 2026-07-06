#!/usr/bin/env python3
"""
TACTICAL-MOD ABLATION RUNNER
============================================================================
Generates `ablation_results.json` for the four paper ablations (paper Sec. 5.4):

  A. dataset      Leave-one-out over the 8 sources  (trains 8 models)
  B. balancing    none / image-level / annotation-level (trains 3 models)
  C. modelsize    YOLOv8  n / s / m / l / x  (trains 4; x already done)
  D. crossdataset per-source: unified model vs single-source specialist
                  (unified-on-source = re-score only; specialist = trains 1/src)

COMPUTE REALITY — read this first
----------------------------------------------------------------------------
Only the "unified model scored on each source" half of (D) is free
(it just re-validates your existing best.pt on a filtered val split).
Everything else needs NEW trainings:  A=8, B=2 extra, C=4 extra, D=8 specialists.
At ~the time your main run took, that is real GPU time. Run the pieces you
need with --which, and use --eval-only to (re)score whatever checkpoints
already exist without retraining.

The training config below MIRRORS your args.yaml (100 ep, AdamW, lr0 0.001,
batch 16, 640, close_mosaic 10, mixup 0.1, ...) so ablation models are
trained on the SAME protocol as the headline model — otherwise the deltas
are not comparable. Ablations default to a SINGLE seed (42) to stay
tractable; say so in the caption ("single seed"). Pass --seeds 42 123 456
if you want 3-seed ablations (3x the cost).

Usage examples
----------------------------------------------------------------------------
  # Free: score the unified model on each source (no training)
  python run_ablations.py --which crossdataset --eval-only \
      --unified-run runs/benchmark/yolov8x_seed42 \
      --data outputs/military_unified_dataset/dataset.yaml

  # Leave-one-out (trains 8 models, then evals)
  python run_ablations.py --which dataset \
      --data outputs/military_unified_dataset/dataset.yaml

  # Model-size scaling
  python run_ablations.py --which modelsize \
      --data outputs/military_unified_dataset/dataset.yaml

  # Balancing (you must pre-build the 3 dataset yamls with your prep pipeline)
  python run_ablations.py --which balancing \
      --bal-none   outputs/ds_none/dataset.yaml \
      --bal-image  outputs/ds_image/dataset.yaml \
      --bal-annot  outputs/military_unified_dataset/dataset.yaml

  # Everything you can, then write the JSON
  python run_ablations.py --which all --data .../dataset.yaml \
      --unified-run runs/benchmark/yolov8x_seed42
"""

import argparse, json, time, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import yaml  # pyyaml

# ---------------------------------------------------------------------------
# CONFIG — verify these against YOUR setup before running.
# ---------------------------------------------------------------------------

CLASS_NAMES = {
    0: 'Personnel', 1: 'Tank', 2: 'Armored Vehicle', 3: 'Military Truck',
    4: 'Military Jeep', 5: 'Fighter Jet', 6: 'Helicopter', 7: 'Military Drone',
    8: 'Bomber/Tpt', 9: 'Military Ship', 10: 'Artillery/Radar',
    11: 'Military Equipment', 12: 'Civilian',
}

# Training protocol — copied from your args.yaml so ablations match the
# headline model. Change here if your headline recipe changes.
TRAIN_CFG = dict(
    epochs=100, batch=16, imgsz=640, optimizer='AdamW',
    lr0=0.001, lrf=0.01, momentum=0.937, weight_decay=0.0005,
    warmup_epochs=3.0, close_mosaic=10, mosaic=1.0, mixup=0.1,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0, translate=0.1,
    scale=0.5, fliplr=0.5, erasing=0.4, pretrained=True, amp=True,
    deterministic=True, val=True,
)

# The 8 sources and the filename substrings that identify each one.
# >>> VERIFY: these are inferred from sample filenames (e.g. "dota_P1120",
#     "military_023191"). Adjust patterns to match how YOUR images are named.
SOURCE_PATTERNS = {
    'DOTA':       ['dota'],
    'RarePlanes': ['rareplanes', 'rp_', 'rareplane'],
    'HRSC2016':   ['hrsc'],
    'MTARSI':     ['mtarsi'],
    'VEDAI':      ['vedai'],
    'COWC':       ['cowc'],
    'VisDrone':   ['visdrone', 'vis_', 'uav'],
    'MilObject':  ['military_', 'milobj', 'mil_obj'],
}

MODEL_SIZES = {  # paper Table: model-size scaling
    'yolov8n': 'yolov8n.pt', 'yolov8s': 'yolov8s.pt', 'yolov8m': 'yolov8m.pt',
    'yolov8l': 'yolov8l.pt', 'yolov8x': 'yolov8x.pt',
}

# ---------------------------------------------------------------------------
# Core helpers (mirror evaluate_benchmark.py conventions)
# ---------------------------------------------------------------------------

def device_str(d):
    if d:
        return d
    return 0 if torch.cuda.is_available() else 'cpu'


def eval_run(weights, data_yaml, split, device):
    """Validate a checkpoint; return overall + per-class mAP@0.5 (correct metric)."""
    from ultralytics import YOLO, RTDETR
    weights = Path(weights)
    if not weights.exists():
        print(f"   !! missing weights: {weights}")
        return None
    loader = RTDETR if 'rtdetr' in weights.parent.parent.name.lower() else YOLO
    model = loader(str(weights))
    v = model.val(data=data_yaml, split=split, device=device, verbose=False)
    overall = {'mAP_50': float(v.box.map50), 'mAP_50_95': float(v.box.map),
               'precision': float(v.box.mp), 'recall': float(v.box.mr)}
    per_class = {}
    for pos, cid in enumerate(v.box.ap_class_index):
        cid = int(cid)
        per_class[str(cid)] = {'name': CLASS_NAMES.get(cid, str(cid)),
                               'mAP_50': float(v.box.ap50[pos])}
    return {'overall': overall, 'per_class': per_class}


def measure_fps_params(weights, imgsz=640, device=0, n_warmup=50, n_iter=200):
    from ultralytics import YOLO
    weights = Path(weights)
    if not weights.exists():
        return {}
    net = YOLO(str(weights)).model.to(device).eval()
    params_M = sum(p.numel() for p in net.parameters()) / 1e6
    try:
        x = torch.zeros(1, 3, imgsz, imgsz, device=device)
        with torch.no_grad():
            for _ in range(n_warmup):
                net(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n_iter):
                net(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.time() - t0) / n_iter * 1000.0
        return {'params_M': params_M, 'latency_ms': ms, 'fps': 1000.0 / ms}
    except Exception as e:
        print(f"   !! fps measure failed: {e}")
        return {'params_M': params_M}


def train_model(model_pt, data_yaml, name, runs_dir, seed, device, extra=None):
    """Train one model and return its run dir (skips if best.pt already exists)."""
    from ultralytics import YOLO
    run_dir = Path(runs_dir) / name
    best = run_dir / 'weights' / 'best.pt'
    if best.exists():
        print(f"   = exists, skip train: {name}")
        return run_dir
    cfg = dict(TRAIN_CFG)
    if extra:
        cfg.update(extra)
    print(f"   + train {name} (seed {seed})")
    YOLO(model_pt).train(data=data_yaml, project=str(runs_dir), name=name,
                         seed=seed, device=device, exist_ok=True, **cfg)
    return run_dir


def agg_seeds(eval_list):
    """eval_list: list of overall dicts -> mean/std."""
    def st(key):
        vals = [e[key] for e in eval_list]
        return (float(np.mean(vals)),
                float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    m50, s50 = st('mAP_50')
    m95, s95 = st('mAP_50_95')
    return {'mAP_50_mean': m50, 'mAP_50_std': s50,
            'mAP_50_95_mean': m95, 'mAP_50_95_std': s95, 'n': len(eval_list)}


# ---------------------------------------------------------------------------
# Dataset-yaml manipulation (for leave-one-out and per-source splits)
# ---------------------------------------------------------------------------

def _list_images(path):
    path = Path(path)
    if path.is_file():            # a .txt listing image paths
        return [l.strip() for l in path.read_text().splitlines() if l.strip()]
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    return [str(p) for p in path.rglob('*') if p.suffix.lower() in exts]


def _source_of(img_path):
    name = Path(img_path).name.lower()
    for src, pats in SOURCE_PATTERNS.items():
        if any(p in name for p in pats):
            return src
    return None


def make_filtered_yaml(base_yaml, out_dir, tag, keep=None, drop=None, which='train'):
    """Write a temp dataset yaml whose `which` split is filtered by source.
       keep=<src>  -> keep only that source;  drop=<src> -> remove that source."""
    base = yaml.safe_load(Path(base_yaml).read_text())
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    imgs = _list_images(Path(base_yaml).parent / base[which]) \
        if not Path(base[which]).is_absolute() else _list_images(base[which])
    sel = []
    for im in imgs:
        s = _source_of(im)
        if keep and s == keep:
            sel.append(im)
        elif drop and s != drop:
            sel.append(im)
    lst = out_dir / f'{which}_{tag}.txt'
    lst.write_text('\n'.join(sel) + '\n')
    new = dict(base)
    new[which] = str(lst)
    yml = out_dir / f'dataset_{tag}.yaml'
    yml.write_text(yaml.safe_dump(new))
    print(f"   ~ {tag}: {len(sel)}/{len(imgs)} images for split '{which}' -> {yml}")
    return str(yml)


# ---------------------------------------------------------------------------
# Ablation drivers
# ---------------------------------------------------------------------------

def ablation_dataset(args, device):
    """A. Leave-one-out: train YOLOv8x with each source removed; eval on full val."""
    out = {'baseline': None, 'removed': {}}
    seed = args.seeds[0]
    # baseline = your existing full model
    base_run = Path(args.unified_run) if args.unified_run else \
        Path(args.runs_dir) / f'yolov8x_seed{seed}'
    be = eval_run(base_run / 'weights' / 'best.pt', args.data, args.split, device)
    if be:
        out['baseline'] = be['overall']
    for src in SOURCE_PATTERNS:
        name = f'loo_drop_{src}_seed{seed}'
        if args.eval_only:
            run_dir = Path(args.runs_dir) / name
        else:
            yml = make_filtered_yaml(args.data, args.ablation_dir, f'drop_{src}',
                                     drop=src, which='train')
            run_dir = train_model('yolov8x.pt', yml, name, args.runs_dir, seed, device)
        ev = eval_run(run_dir / 'weights' / 'best.pt', args.data, args.split, device)
        if ev:
            d = ev['overall']['mAP_50'] - (out['baseline']['mAP_50'] if out['baseline'] else 0)
            out['removed'][src] = {'mAP_50': ev['overall']['mAP_50'], 'delta': d}
    return out


def ablation_balancing(args, device):
    """B. none / image-level / annotation-level — needs 3 prebuilt dataset yamls."""
    out = {}
    seed = args.seeds[0]
    mapping = {'none': args.bal_none, 'image_level': args.bal_image,
               'annotation_level': args.bal_annot}
    for tag, yml in mapping.items():
        if not yml:
            print(f"   !! balancing '{tag}': no yaml provided (build it with your "
                  f"prep pipeline); skipping.")
            continue
        name = f'bal_{tag}_seed{seed}'
        run_dir = Path(args.runs_dir) / name if args.eval_only else \
            train_model('yolov8x.pt', yml, name, args.runs_dir, seed, device)
        # eval each on ITS OWN val split (the balanced/unbalanced one it trained on)
        ev = eval_run(run_dir / 'weights' / 'best.pt', yml, args.split, device)
        if ev:
            out[tag] = ev['overall']
    return out


def ablation_modelsize(args, device):
    """C. YOLOv8 n/s/m/l/x on the unified dataset."""
    out = {}
    seed = args.seeds[0]
    for key, pt in MODEL_SIZES.items():
        name = f'{key}_seed{seed}'
        # reuse the existing x run if present
        run_dir = Path(args.runs_dir) / name
        if not (run_dir / 'weights' / 'best.pt').exists() and not args.eval_only:
            run_dir = train_model(pt, args.data, name, args.runs_dir, seed, device)
        ev = eval_run(run_dir / 'weights' / 'best.pt', args.data, args.split, device)
        hw = measure_fps_params(run_dir / 'weights' / 'best.pt', device=device)
        if ev:
            out[key] = {**ev['overall'], **hw}
    return out


def ablation_crossdataset(args, device):
    """D. per-source: unified model vs single-source specialist on per-source val."""
    out = {}
    seed = args.seeds[0]
    unified = Path(args.unified_run) if args.unified_run else \
        Path(args.runs_dir) / f'yolov8x_seed{seed}'
    for src in SOURCE_PATTERNS:
        # per-source VAL subset (free: just filter + re-score the unified model)
        src_yaml = make_filtered_yaml(args.data, args.ablation_dir, f'val_{src}',
                                      keep=src, which='val')
        uni = eval_run(unified / 'weights' / 'best.pt', src_yaml, args.split, device)
        entry = {'tmod': uni['overall']['mAP_50'] if uni else None, 'single': None}
        # specialist: train on this source's TRAIN only, eval on its val
        if not args.eval_only:
            tr_yaml = make_filtered_yaml(args.data, args.ablation_dir, f'train_{src}',
                                         keep=src, which='train')
            # merge: we need both train(filtered) and val(filtered) in one yaml
            m = yaml.safe_load(Path(tr_yaml).read_text())
            m['val'] = yaml.safe_load(Path(src_yaml).read_text())['val']
            spec_yaml = Path(args.ablation_dir) / f'dataset_spec_{src}.yaml'
            spec_yaml.write_text(yaml.safe_dump(m))
            run_dir = train_model('yolov8x.pt', str(spec_yaml),
                                  f'spec_{src}_seed{seed}', args.runs_dir, seed, device)
            sev = eval_run(run_dir / 'weights' / 'best.pt', str(spec_yaml),
                           args.split, device)
            if sev:
                entry['single'] = sev['overall']['mAP_50']
        out[src] = entry
    return out


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--which', default='all',
                   choices=['all', 'dataset', 'balancing', 'modelsize', 'crossdataset'])
    p.add_argument('--data', help='unified dataset yaml (same one used for training)')
    p.add_argument('--runs-dir', default='runs/ablation')
    p.add_argument('--ablation-dir', default='outputs/ablation_tmp')
    p.add_argument('--unified-run', help='dir of the headline YOLOv8x run (for baseline/cross)')
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--eval-only', action='store_true',
                   help='do not train; only score checkpoints that already exist')
    p.add_argument('--device', default=None)
    p.add_argument('--bal-none'); p.add_argument('--bal-image'); p.add_argument('--bal-annot')
    p.add_argument('--output-dir', default='outputs/benchmark')
    args = p.parse_args()

    dev = device_str(args.device)
    Path(args.ablation_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 72 + f"\nABLATION RUNNER (split={args.split}, seeds={args.seeds}, "
          f"eval_only={args.eval_only})\n" + "=" * 72)

    results = {'split': args.split, 'seeds': args.seeds, 'protocol': TRAIN_CFG}
    todo = ['dataset', 'balancing', 'modelsize', 'crossdataset'] \
        if args.which == 'all' else [args.which]

    if 'dataset' in todo:
        print("\n[A] dataset leave-one-out");      results['dataset_loo'] = ablation_dataset(args, dev)
    if 'balancing' in todo:
        print("\n[B] balancing strategy");          results['balancing'] = ablation_balancing(args, dev)
    if 'modelsize' in todo:
        print("\n[C] model-size scaling");          results['modelsize'] = ablation_modelsize(args, dev)
    if 'crossdataset' in todo:
        print("\n[D] cross-dataset generalization");results['crossdataset'] = ablation_crossdataset(args, dev)

    out = Path(args.output_dir) / 'ablation_results.json'
    out.write_text(json.dumps(results, indent=2))
    print(f"\nDONE -> {out}")
    print("Send this file back and it drops straight into paper Sec. 5.4.")


if __name__ == '__main__':
    main()
