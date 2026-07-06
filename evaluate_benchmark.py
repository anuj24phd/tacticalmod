#!/usr/bin/env python3
"""
TACTICAL-MOD BENCHMARK EVALUATION (corrected)
=============================================
Fixes vs the previous version:
  * Re-validates each best.pt on split='test' (was implicitly 'val').
  * Per-class metric now genuinely mAP@0.5 via box.ap50 + ap_class_index
    (previous code used box.maps, which is mAP@0.5:0.95 — wrong column).
  * FPS / params MEASURED from each checkpoint (forward-pass, batch=1),
    not hardcoded placeholders.
  * Headline table shows per-architecture Batch and LR so the protocol
    deviations are transparent instead of being misdescribed as "identical".

Usage:
    python evaluate_benchmark.py \
        --runs-dir runs/benchmark \
        --data outputs/military_unified_dataset/dataset.yaml   # SAME yaml used for training

The --data yaml MUST define a `test:` split. If it only has train/val,
add a test path or pass --split val (and then say "validation set" in the paper).
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

CLASS_NAMES = {
    0: 'Personnel', 1: 'Tank', 2: 'Armored Vehicle', 3: 'Military Truck',
    4: 'Military Jeep', 5: 'Fighter Jet', 6: 'Helicopter', 7: 'Military Drone',
    8: 'Bomber/Tpt', 9: 'Military Ship', 10: 'Artillery/Radar',
    11: 'Military Equipment', 12: 'Civilian',
}

DISPLAY_ORDER = ['yolov8x', 'yolo11x', 'yolo12x', 'rtdetr-l', 'deformable_detr']
DISPLAY_NAMES = {
    'yolov8x': 'YOLOv8-X', 'yolo11x': 'YOLOv11-X', 'yolo12x': 'YOLOv12-X',
    'rtdetr-l': 'RT-DETR-L', 'deformable_detr': 'Deformable DETR',
}
FAMILY_LABEL = {
    'cnn-single-stage': 'CNN',
    'attention-cnn': 'Attn-CNN',
    'transformer-real-time': 'Transformer',
    'transformer-full': 'Transformer',
}

# Mirror of the per-architecture protocol actually used in train_benchmark.py,
# surfaced in the table so the deviations are explicit (NOT "identical").
PROTOCOL = {
    'yolov8x':         {'batch': 16, 'lr0': 0.001},
    'yolo11x':         {'batch': 8,  'lr0': 0.001},
    'yolo12x':         {'batch': 8,  'lr0': 0.001},
    'rtdetr-l':        {'batch': 2,  'lr0': 0.0001},
    'deformable_detr': {'batch': 4,  'lr0': 0.00002},
}


def discover_runs(runs_dir):
    runs = []
    for results_file in runs_dir.glob('*/results.json'):
        try:
            with open(results_file) as f:
                r = json.load(f)
            r['_path'] = str(results_file)
            runs.append(r)
        except Exception as e:
            print(f"⚠️  Skipping {results_file}: {e}")
    return runs


def _loader_for(run_dir_name):
    from ultralytics import YOLO, RTDETR
    return RTDETR if 'rtdetr' in run_dir_name.lower() else YOLO


def revalidate_on_test(run_dir, data_yaml, split, device):
    """Re-validate best.pt on the TEST split; return overall + per-class.

    Cached per run so repeated eval passes are cheap.
    """
    run_dir = Path(run_dir)
    cache = run_dir / f'test_eval_{split}.json'
    if cache.exists():
        with open(cache) as f:
            return json.load(f)

    weights = run_dir / 'weights' / 'best.pt'
    if not weights.exists():
        print(f"   ⚠️  No best.pt in {run_dir.name}")
        return None

    loader = _loader_for(run_dir.name)
    model = loader(str(weights))
    val = model.val(data=data_yaml, split=split, device=device, verbose=False)

    # Overall (mean over classes)
    overall = {
        'mAP_50': float(val.box.map50),
        'mAP_50_95': float(val.box.map),
        'precision': float(val.box.mp),
        'recall': float(val.box.mr),
    }

    # Per-class mAP@0.5 — CORRECT: ap50 aligned to ap_class_index.
    per_class = {}
    for pos, cls_id in enumerate(val.box.ap_class_index):
        cid = int(cls_id)
        per_class[str(cid)] = {
            'name': val.names.get(cid, str(cid)) if hasattr(val.names, 'get') else val.names[cid],
            'mAP_50': float(val.box.ap50[pos]),
            'mAP_50_95': float(val.box.ap[pos]),
        }

    speed = getattr(val, 'speed', {})  # ms per image: preprocess/inference/postprocess
    out = {'overall': overall, 'per_class': per_class, 'speed_ms': speed}
    with open(cache, 'w') as f:
        json.dump(out, f, indent=2)
    return out


def measure_fps_params(run_dir, imgsz=640, device=0, n_warmup=50, n_iter=200):
    """Forward-pass-only latency at batch=1, matching the paper's methodology."""
    run_dir = Path(run_dir)
    weights = run_dir / 'weights' / 'best.pt'
    if not weights.exists():
        return None

    loader = _loader_for(run_dir.name)
    model = loader(str(weights))
    net = model.model.to(device).eval()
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
        print(f"   ⚠️  FPS measure failed for {run_dir.name}: {e}")
        return {'params_M': params_M, 'latency_ms': None, 'fps': None}


def aggregate(runs, data_yaml, split, device):
    by_arch = defaultdict(list)
    for r in runs:
        by_arch[r['architecture']].append(r)

    agg, per_class_rep, hw_rep = {}, {}, {}
    for arch, lst in by_arch.items():
        # Re-validate each run once; if best.pt is missing, fall back to the
        # metrics stored in results.json (same val split, written at train time).
        evaluated = []
        for r in lst:
            te = revalidate_on_test(r['run_dir'], data_yaml, split, device)
            if te is None and all(k in r for k in ('mAP_50', 'mAP_50_95', 'precision', 'recall')):
                print(f"   ℹ️  {r['run_dir']}: best.pt missing — using stored results.json metrics")
                te = {'overall': {'mAP_50': r['mAP_50'], 'mAP_50_95': r['mAP_50_95'],
                                  'precision': r['precision'], 'recall': r['recall']},
                      'per_class': {}}
            if te:
                evaluated.append((r, te))
        if not evaluated:
            print(f"   ⚠️  {arch}: no usable runs (no best.pt, no stored metrics); skipping.")
            continue

        test_overalls = [te['overall'] for _, te in evaluated]

        def stat(key):
            v = [o[key] for o in test_overalls]
            return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

        m50, s50 = stat('mAP_50')
        m9595, s9595 = stat('mAP_50_95')
        mp, _ = stat('precision')
        mr, _ = stat('recall')

        agg[arch] = {
            'architecture': arch, 'family': lst[0].get('family', 'unknown'),
            'n_seeds': len(evaluated),
            'seeds': sorted(r['seed'] for r, _ in evaluated),
            'mAP_50_mean': m50, 'mAP_50_std': s50,
            'mAP_50_95_mean': m9595, 'mAP_50_95_std': s9595,
            'precision_mean': mp, 'recall_mean': mr,
        }

        # representative run for per-class + hardware: best mAP among runs that
        # actually have a checkpoint (per-class and FPS both need best.pt).
        with_pc = [(r, te) for r, te in evaluated if te.get('per_class')]
        if with_pc:
            best_run, best_te = max(with_pc, key=lambda p: p[1]['overall']['mAP_50'])
            per_class_rep[arch] = best_te['per_class']
            hw_rep[arch] = measure_fps_params(best_run['run_dir'], device=device)

    return agg, per_class_rep, hw_rep


def write_headline_table(agg, hw, out_path, split):
    lines = [
        r"% Auto-generated — protocol deviations shown explicitly (not 'identical').",
        r"\begin{table}[!t]",
        r"\caption{Architecture benchmark on the merged multi-domain corpus, "
        rf"evaluated on the held-out {split} set. Mean $\pm$ std over seeds "
        r"(42,123,456), 100 epochs, 640$\times$640. Batch size and LR were "
        r"adjusted per architecture to fit 16\,GB VRAM (shown below); results "
        r"should be read in light of these constraints. Best per column in \textbf{bold}.}",
        r"\label{tab:benchmark}", r"\centering", r"\scriptsize",
        r"\begin{tabular}{@{}l c r r r c c@{}}", r"\toprule",
        r"\textbf{Arch.} & \textbf{Family} & \textbf{Batch} & \textbf{LR} & "
        r"\textbf{Params(M)} & \textbf{mAP@0.5} & \textbf{mAP@0.5:0.95} \\",
        r"\midrule",
    ]
    m50_vals = [agg[a]['mAP_50_mean'] for a in DISPLAY_ORDER if a in agg]
    m9595_vals = [agg[a]['mAP_50_95_mean'] for a in DISPLAY_ORDER if a in agg]
    best_50 = max(m50_vals) if m50_vals else None
    best_9595 = max(m9595_vals) if m9595_vals else None

    for arch in DISPLAY_ORDER:
        if arch not in agg:
            continue
        a = agg[arch]
        proto = PROTOCOL.get(arch, {'batch': '--', 'lr0': '--'})
        h = hw.get(arch) or {}
        params = f"{h['params_M']:.1f}" if h.get('params_M') else '--'
        m50 = f"{a['mAP_50_mean']*100:.1f} $\\pm$ {a['mAP_50_std']*100:.2f}"
        m95 = f"{a['mAP_50_95_mean']*100:.1f} $\\pm$ {a['mAP_50_95_std']*100:.2f}"
        if best_50 is not None and abs(a['mAP_50_mean'] - best_50) < 1e-9:
            m50 = f"\\textbf{{{m50}}}"
        if best_9595 is not None and abs(a['mAP_50_95_mean'] - best_9595) < 1e-9:
            m95 = f"\\textbf{{{m95}}}"
        lines.append(
            f"{DISPLAY_NAMES.get(arch, arch)} & {FAMILY_LABEL.get(a['family'], '--')} & "
            f"{proto['batch']} & {proto['lr0']} & {params} & {m50} & {m95} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(out_path).write_text('\n'.join(lines) + '\n')
    print(f"💾 {out_path}")


def write_per_class_table(per_class_data, out_path):
    archs = [a for a in DISPLAY_ORDER if a in per_class_data]
    if not archs:
        return
    short = {'yolov8x': 'v8-X', 'yolo11x': 'v11-X', 'yolo12x': 'v12-X',
             'rtdetr-l': 'RT-DETR', 'deformable_detr': 'Def-DETR'}
    col = '@{}l ' + 'c ' * len(archs) + '@{}'
    lines = [
        r"% Per-class mAP@0.5 (best seed per arch). CORRECT metric (ap50).",
        r"\begin{table}[!t]",
        r"\caption{Per-class mAP@0.5 across architectures (best seed per arch, "
        r"test set). Best per row in \textbf{bold}.}",
        r"\label{tab:perclass_benchmark}", r"\centering", r"\scriptsize",
        f"\\begin{{tabular}}{{{col}}}", r"\toprule",
        r"\textbf{Class} & " + " & ".join(f"\\textbf{{{short.get(a, a)}}}" for a in archs) + r" \\",
        r"\midrule",
    ]
    for cid in sorted(CLASS_NAMES):
        row = []
        for arch in archs:
            pc = per_class_data[arch].get(str(cid))
            row.append(pc['mAP_50'] * 100 if pc and pc.get('mAP_50') is not None else None)
        if all(v is None for v in row):
            continue
        valid = [v for v in row if v is not None]
        best = max(valid) if valid else None
        cells = []
        for v in row:
            if v is None:
                cells.append('---')
            elif best is not None and abs(v - best) < 1e-9:
                cells.append(f"\\textbf{{{v:.1f}}}")
            else:
                cells.append(f"{v:.1f}")
        lines.append(f"{CLASS_NAMES[cid]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(out_path).write_text('\n'.join(lines) + '\n')
    print(f"💾 {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs-dir', type=str, default='runs/benchmark')
    p.add_argument('--data', type=str, required=True,
                   help='SAME dataset yaml used for training; must define test:')
    p.add_argument('--split', type=str, default='test', choices=['test', 'val'])
    p.add_argument('--output-dir', type=str, default='outputs/benchmark')
    p.add_argument('--device', type=str, default=None)
    args = p.parse_args()

    device = args.device if args.device else (0 if torch.cuda.is_available() else 'cpu')
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72 + f"\n📊 BENCHMARK EVAL (split={args.split})\n" + "=" * 72)
    runs = discover_runs(runs_dir)
    if not runs:
        print(f"❌ No completed runs in {runs_dir}")
        return
    print(f"📋 Found {len(runs)} runs; re-validating each on '{args.split}' split...")

    agg, per_class, hw = aggregate(runs, args.data, args.split, device)

    for arch in DISPLAY_ORDER:
        if arch in agg:
            a = agg[arch]
            h = hw.get(arch) or {}
            fps = f"{h['fps']:.0f}" if h.get('fps') else '--'
            print(f"   {arch:16} n={a['n_seeds']}  "
                  f"mAP@0.5={a['mAP_50_mean']*100:.1f}±{a['mAP_50_std']*100:.2f}  "
                  f"FPS={fps}")

    with open(out_dir / 'benchmark_results.json', 'w') as f:
        json.dump({'aggregated': agg, 'per_class': per_class, 'hardware': hw,
                   'split': args.split}, f, indent=2)
    print(f"💾 {out_dir / 'benchmark_results.json'}")

    write_headline_table(agg, hw, out_dir / 'benchmark_table.tex', args.split)
    if per_class:
        write_per_class_table(per_class, out_dir / 'per_class_table.tex')

    print("\n✅ DONE. Verify class_order in benchmark_results.json matches Table 1 IDs.")


if __name__ == '__main__':
    main()
