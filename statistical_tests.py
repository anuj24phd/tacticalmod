#!/usr/bin/env python3
"""
TACTICAL-MOD STATISTICAL SIGNIFICANCE TESTS (Priority 3)
=========================================================
Paired tests between every pair of architectures so reviewers can see
"is YOLOv11-X significantly better than YOLOv8-X, or within noise?"

Per-image AP scores are paired across architectures evaluated on the SAME
images — pairing is the entire point. Two tests reported per pair:

  Wilcoxon signed-rank : non-parametric, no normality assumption
  Paired t-test        : parametric, more power if data is roughly normal

Outputs:
  outputs/benchmark/significance_matrix.tex  — pairwise p-value table
  outputs/benchmark/significance_summary.txt — verdict per pair

Usage:
    python statistical_tests.py --runs-dir runs/benchmark \\
        --data outputs/yolo_all_datasets/dataset.yaml
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

DISPLAY_ORDER = ['yolov8x', 'yolo11x', 'yolo12x', 'rtdetr-l', 'deformable_detr']
DISPLAY_NAMES = {
    'yolov8x': 'YOLOv8-X', 'yolo11x': 'YOLOv11-X', 'yolo12x': 'YOLOv12-X',
    'rtdetr-l': 'RT-DETR-L', 'deformable_detr': 'Def-DETR',
}


def _iou_xywh_norm(a, b):
    """IoU between two normalized cx,cy,w,h boxes."""
    ax1, ay1 = a[0] - a[2]/2, a[1] - a[3]/2
    ax2, ay2 = a[0] + a[2]/2, a[1] + a[3]/2
    bx1, by1 = b[0] - b[2]/2, b[1] - b[3]/2
    bx2, by2 = b[0] + b[2]/2, b[1] + b[3]/2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def compute_per_image_ap(weights_path, data_yaml, is_rtdetr):
    """Compute per-image AP for one trained checkpoint.

    Strategy: manual prediction loop over the val split. For each image,
    score = fraction of GT boxes that have a class-matched, IoU>=0.5
    prediction. Slower than Ultralytics' built-in but gives a per-image
    number that pairs cleanly across architectures (which is what we need).

    Cached at runs/benchmark/<run>/per_image_ap.json — one-time cost.
    """
    cache = weights_path.parent.parent / 'per_image_ap.json'
    if cache.exists():
        with open(cache) as f:
            return json.load(f)

    try:
        from ultralytics import YOLO, RTDETR
        loader = RTDETR if is_rtdetr else YOLO
        model = loader(str(weights_path))
    except Exception as e:
        print(f"   ❌ Load failed: {e}")
        return None

    import yaml as yaml_lib
    with open(data_yaml) as f:
        cfg = yaml_lib.safe_load(f)
    base = Path(cfg.get('path', '.'))
    val_dir = base / cfg['val']
    label_dir = Path(str(val_dir).replace('images', 'labels'))
    if not val_dir.exists():
        print(f"   ❌ val dir not found: {val_dir}")
        return None

    img_paths = sorted(list(val_dir.glob('*.jpg')) + list(val_dir.glob('*.png')))
    print(f"   🔎 Per-image pass over {len(img_paths)} images "
          f"for {weights_path.parent.parent.name}")

    scores = {}
    for i, img_path in enumerate(img_paths):
        if i % 500 == 0 and i > 0:
            print(f"      {i}/{len(img_paths)}...")

        label_path = label_dir / (img_path.stem + '.txt')
        if not label_path.exists():
            continue

        gt_boxes = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    gt_boxes.append([float(x) for x in parts])
        if not gt_boxes:
            scores[img_path.name] = 1.0
            continue

        try:
            pred = model.predict(str(img_path), verbose=False, conf=0.25)[0]
            if pred.boxes is None or len(pred.boxes) == 0:
                scores[img_path.name] = 0.0
                continue

            pred_classes = pred.boxes.cls.cpu().numpy()
            pred_xywhn = pred.boxes.xywhn.cpu().numpy()

            matched = 0
            for gt in gt_boxes:
                gt_cls = int(gt[0])
                gt_box = gt[1:]
                for p_idx, p_cls in enumerate(pred_classes):
                    if int(p_cls) != gt_cls:
                        continue
                    if _iou_xywh_norm(gt_box, pred_xywhn[p_idx]) >= 0.5:
                        matched += 1
                        break
            scores[img_path.name] = matched / len(gt_boxes)
        except Exception:
            scores[img_path.name] = 0.0

    with open(cache, 'w') as f:
        json.dump(scores, f)
    print(f"   ✅ Cached {len(scores)} scores → {cache}")
    return scores


def collect_aligned_scores(runs_dir, data_yaml):
    """For each architecture: average per-image scores across its seeds.

    Returns dict {arch: np.array of per-image scores aligned to common images}.
    """
    by_arch_then_image = defaultdict(lambda: defaultdict(list))

    for results_file in sorted(runs_dir.glob('*/results.json')):
        with open(results_file) as f:
            run = json.load(f)
        arch = run['architecture']
        weights = results_file.parent / 'weights' / 'best.pt'
        if not weights.exists():
            continue
        is_rtdetr = 'rtdetr' in arch.lower()
        per_image = compute_per_image_ap(weights, data_yaml, is_rtdetr)
        if not per_image:
            continue
        for img_name, ap in per_image.items():
            by_arch_then_image[arch][img_name].append(ap)

    # Average across seeds, then intersect to find common images
    arch_vec = {}
    common = None
    for arch, by_img in by_arch_then_image.items():
        arch_vec[arch] = {img: float(np.mean(vals)) for img, vals in by_img.items()}
        keys = set(arch_vec[arch].keys())
        common = keys if common is None else (common & keys)

    if not common:
        return {}

    common = sorted(common)
    return {arch: np.array([arch_vec[arch][img] for img in common])
            for arch in arch_vec}


def run_pairwise_tests(aligned):
    try:
        from scipy.stats import wilcoxon, ttest_rel
    except ImportError:
        print("❌ scipy not installed: pip install scipy")
        return None

    archs = list(aligned.keys())
    rows = []
    for i, a in enumerate(archs):
        for b in archs[i+1:]:
            x, y = aligned[a], aligned[b]
            mean_diff = float(np.mean(x - y))

            try:
                w_stat, w_p = wilcoxon(x, y, zero_method='wilcox',
                                         alternative='two-sided')
            except ValueError:
                w_stat, w_p = 0.0, 1.0
            t_stat, t_p = ttest_rel(x, y)

            verdict = 'n.s.'
            if w_p < 0.001:
                verdict = '*** (p<0.001)'
            elif w_p < 0.01:
                verdict = '** (p<0.01)'
            elif w_p < 0.05:
                verdict = '* (p<0.05)'

            rows.append({
                'A': a, 'B': b,
                'mean_A': float(np.mean(x)), 'mean_B': float(np.mean(y)),
                'mean_diff': mean_diff,
                'wilcoxon_stat': float(w_stat), 'wilcoxon_p': float(w_p),
                'ttest_stat': float(t_stat), 'ttest_p': float(t_p),
                'verdict': verdict, 'n_images': int(len(x)),
            })
    return rows


def write_significance_tex(rows, out_path):
    lines = [
        r"% Auto-generated by statistical_tests.py — paste into Section 5.7",
        r"\begin{table}[!t]",
        r"\caption{Pairwise statistical significance between architectures on "
        r"per-image AP. Wilcoxon signed-rank $p$-value reported; paired $t$-test "
        r"shown in parentheses for cross-reference. Significant pairs are starred.}",
        r"\label{tab:significance}",
        r"\centering", r"\scriptsize",
        r"\begin{tabular}{@{}l l c c c@{}}",
        r"\toprule",
        r"\textbf{A} & \textbf{B} & \textbf{Mean diff (A--B)} & "
        r"\textbf{Wilcoxon $p$} & \textbf{Verdict} \\",
        r"\midrule",
    ]
    for r in rows:
        a_name = DISPLAY_NAMES.get(r['A'], r['A'])
        b_name = DISPLAY_NAMES.get(r['B'], r['B'])
        diff_str = f"{r['mean_diff']:+.4f}"
        # Show paired-t p in parens after Wilcoxon
        p_str = f"{r['wilcoxon_p']:.4g} ({r['ttest_p']:.4g})"
        lines.append(f"{a_name} & {b_name} & {diff_str} & {p_str} & {r['verdict']} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"💾 {out_path}")


def write_significance_summary(rows, out_path):
    with open(out_path, 'w') as f:
        f.write("PAIRWISE SIGNIFICANCE SUMMARY\n" + "=" * 72 + "\n\n")
        for r in rows:
            f.write(f"{r['A']} vs {r['B']}  (n={r['n_images']} images)\n")
            f.write(f"   mean A = {r['mean_A']:.4f}  mean B = {r['mean_B']:.4f}  "
                    f"diff = {r['mean_diff']:+.4f}\n")
            f.write(f"   Wilcoxon: stat={r['wilcoxon_stat']:.4f}, "
                    f"p={r['wilcoxon_p']:.4g}\n")
            f.write(f"   t-test:   stat={r['ttest_stat']:.4f}, "
                    f"p={r['ttest_p']:.4g}\n")
            f.write(f"   Verdict:  {r['verdict']}\n\n")
    print(f"💾 {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-dir', type=str, default='runs/benchmark')
    p.add_argument('--data', type=str, required=True,
        help='Dataset YAML — needed to re-run per-image inference')
    p.add_argument('--output-dir', type=str, default='outputs/benchmark')
    args = p.parse_args()

    print("=" * 72 + "\n📈 STATISTICAL SIGNIFICANCE TESTS\n" + "=" * 72)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔎 Collecting per-image scores across architectures...")
    aligned = collect_aligned_scores(runs_dir, args.data)
    if not aligned:
        print("❌ No aligned per-image scores. Did training complete?")
        return

    n_common = len(next(iter(aligned.values())))
    print(f"✅ {len(aligned)} architectures, {n_common} paired images")

    print("\n📊 Running pairwise tests...")
    rows = run_pairwise_tests(aligned)
    if not rows:
        return

    print("\n📋 Pairwise verdicts:")
    for r in rows:
        a_name = DISPLAY_NAMES.get(r['A'], r['A'])
        b_name = DISPLAY_NAMES.get(r['B'], r['B'])
        print(f"   {a_name:14} vs {b_name:14}  "
              f"diff={r['mean_diff']:+.4f}  p={r['wilcoxon_p']:.4g}  {r['verdict']}")

    write_significance_tex(rows, out_dir / 'significance_matrix.tex')
    write_significance_summary(rows, out_dir / 'significance_summary.txt')

    with open(out_dir / 'significance_raw.json', 'w') as f:
        json.dump(rows, f, indent=2)

    print(f"\n{'=' * 72}\n✅ SIGNIFICANCE TESTING COMPLETE\n{'=' * 72}")
    print(f"\n🎯 Next: python plot_pr_with_ci.py --runs-dir runs/benchmark")


if __name__ == '__main__':
    main()
