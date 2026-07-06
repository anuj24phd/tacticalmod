#!/usr/bin/env python3
"""
TACTICAL-MOD CONFUSION COMPARISON (Priority 3)
===============================================
Generates side-by-side confusion matrices for YOLOv8-X (your original)
and RT-DETR-L (the transformer). The headline question for reviewers:

  Does the transformer architecture fix the 39% jeep → armored-vehicle
  confusion that the journal paper reports?

The script extracts confusion matrices from saved validation runs and
focuses the analysis on the jeep (class 4) and armored_vehicle (class 2)
cells specifically — those are the operationally concerning ones.

If the transformer reduces this confusion: it's a substantive finding
that justifies the deployment recommendation ("RT-DETR-L for
accuracy-critical use cases"). If it doesn't: that's also a valid
finding ("the problem is in the data, not the architecture").

Usage:
    python confusion_comparison.py --runs-dir runs/benchmark \\
        --data outputs/yolo_all_datasets/dataset.yaml \\
        --arch-a yolov8x --arch-b rtdetr-l
"""

import argparse
import json
from pathlib import Path
import numpy as np

CLASS_NAMES = {
    0: 'Personnel', 1: 'Tank', 2: 'Armored Veh.', 3: 'Mil. Truck',
    4: 'Mil. Jeep', 5: 'Fighter', 6: 'Helicopter', 7: 'Mil. Drone',
    8: 'Bomber/Tpt', 9: 'Mil. Ship', 10: 'Artill./Radar',
    11: 'Mil. Equip.', 12: 'Civilian', 13: 'background',
}

DISPLAY_NAMES = {
    'yolov8x': 'YOLOv8-X', 'yolo11x': 'YOLOv11-X', 'yolo12x': 'YOLOv12-X',
    'rtdetr-l': 'RT-DETR-L', 'deformable_detr': 'Def-DETR',
}

JEEP_IDX = 4
ARMORED_IDX = 2


def extract_confusion_matrix(run_dir, data_yaml):
    """Pull the normalized confusion matrix from Ultralytics val output.

    Strategy: run val() and grab `results.confusion_matrix.matrix` which
    is the raw matrix. Then normalize columns (per-true-class) so each
    column sums to 1.0 — matches what we report in the journal paper.
    """
    weights = run_dir / 'weights' / 'best.pt'
    if not weights.exists():
        print(f"   ⚠️  No best.pt in {run_dir.name}")
        return None

    try:
        from ultralytics import YOLO, RTDETR
        loader = RTDETR if 'rtdetr' in run_dir.name.lower() else YOLO
        model = loader(str(weights))
        results = model.val(data=data_yaml, verbose=False, plots=False)
    except Exception as e:
        print(f"   ❌ val() failed: {e}")
        return None

    try:
        cm = results.confusion_matrix.matrix  # shape (nc+1, nc+1) typically
        cm = np.asarray(cm, dtype=float)
    except Exception as e:
        print(f"   ❌ confusion matrix extraction failed: {e}")
        return None

    # Normalize columns (per true class)
    col_sums = cm.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1
    cm_norm = cm / col_sums
    return cm_norm


def plot_side_by_side(cm_a, name_a, cm_b, name_b, out_path):
    import matplotlib.pyplot as plt

    n_classes = min(cm_a.shape[0], 13)  # ignore background row if present
    labels = [CLASS_NAMES[i] for i in range(n_classes)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, cm, name in [(axes[0], cm_a, name_a), (axes[1], cm_b, name_b)]:
        sub = cm[:n_classes, :n_classes]
        im = ax.imshow(sub, cmap='Blues', vmin=0, vmax=1, aspect='auto')

        # Annotate diagonal and the jeep/armored cells
        for i in range(n_classes):
            for j in range(n_classes):
                if i == j or (i == ARMORED_IDX and j == JEEP_IDX):
                    val = sub[i, j]
                    if val > 0.001:
                        color = 'white' if val > 0.5 else 'black'
                        ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                                color=color, fontsize=8)

        # Highlight the jeep→armored cell with a red box
        from matplotlib.patches import Rectangle
        rect = Rectangle((JEEP_IDX - 0.5, ARMORED_IDX - 0.5), 1, 1,
                          fill=False, edgecolor='red', linewidth=2.5)
        ax.add_patch(rect)

        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('True Class', fontsize=10)
        ax.set_ylabel('Predicted Class', fontsize=10)

        jeep_to_armored = sub[ARMORED_IDX, JEEP_IDX]
        ax.set_title(f"{name}\nJeep→Armored: {jeep_to_armored*100:.1f}%",
                     fontsize=11)

        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)

    plt.suptitle("Confusion Comparison: Does the Transformer Fix Jeep↔Armored?",
                  fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"💾 {out_path}")


def write_analysis(cm_a, name_a, cm_b, name_b, out_path):
    """Text report focusing on the jeep↔armored cell and overall confusion."""
    a_j2a = cm_a[ARMORED_IDX, JEEP_IDX]
    b_j2a = cm_b[ARMORED_IDX, JEEP_IDX]
    delta = b_j2a - a_j2a

    a_j_correct = cm_a[JEEP_IDX, JEEP_IDX]
    b_j_correct = cm_b[JEEP_IDX, JEEP_IDX]

    with open(out_path, 'w') as f:
        f.write("CROSS-ARCHITECTURE CONFUSION ANALYSIS\n" + "=" * 72 + "\n\n")
        f.write(f"Focus: jeep (class {JEEP_IDX}) → armored vehicle "
                f"(class {ARMORED_IDX})\n\n")

        f.write(f"{name_a}:\n")
        f.write(f"   Jeep correctly classified:      {a_j_correct*100:.1f}%\n")
        f.write(f"   Jeep misclassified as armored:  {a_j2a*100:.1f}%\n\n")

        f.write(f"{name_b}:\n")
        f.write(f"   Jeep correctly classified:      {b_j_correct*100:.1f}%\n")
        f.write(f"   Jeep misclassified as armored:  {b_j2a*100:.1f}%\n\n")

        f.write(f"Change (B - A): {delta*100:+.1f} percentage points\n\n")

        if abs(delta) < 0.02:
            f.write("Verdict: NO SUBSTANTIAL CHANGE. The jeep↔armored confusion\n")
            f.write("appears to be data-driven rather than architecture-driven.\n")
            f.write("Implication for the paper: argue that fine-grained ground-\n")
            f.write("vehicle disambiguation needs additional features (movement\n")
            f.write("patterns, context, multi-temporal) regardless of backbone.\n")
        elif delta < -0.05:
            f.write(f"Verdict: {name_b} REDUCES the confusion. This is a real\n")
            f.write("architectural finding — global attention helps disambiguate\n")
            f.write("fine-grained ground-vehicle classes. Use in deployment rec.\n")
        else:
            f.write(f"Verdict: {name_b} does not improve the confusion.\n")
            f.write("Recommend {name_a} for ground-vehicle scenarios specifically.\n")

        # Also report overall change in correct classifications
        f.write("\n\nPer-class correct-classification rate change (B - A):\n")
        f.write("-" * 72 + "\n")
        for i in range(min(cm_a.shape[0], 13)):
            d = cm_b[i, i] - cm_a[i, i]
            f.write(f"   {CLASS_NAMES.get(i, str(i)):20s}  "
                    f"{cm_a[i,i]*100:5.1f}% → {cm_b[i,i]*100:5.1f}%  "
                    f"({d*100:+.1f} pp)\n")

    print(f"💾 {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-dir', type=str, default='runs/benchmark')
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--arch-a', type=str, default='yolov8x')
    p.add_argument('--arch-b', type=str, default='rtdetr-l')
    p.add_argument('--seed', type=int, default=42,
        help='Which seed to use for the comparison (one rep per arch)')
    p.add_argument('--output-dir', type=str, default='outputs/benchmark/figures')
    args = p.parse_args()

    print("=" * 72 + "\n🔬 CONFUSION COMPARISON\n" + "=" * 72)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    run_a = runs_dir / f"{args.arch_a}_seed{args.seed}"
    run_b = runs_dir / f"{args.arch_b}_seed{args.seed}"
    if not run_a.exists() or not run_b.exists():
        print(f"❌ Missing runs: {run_a.exists()=}, {run_b.exists()=}")
        return

    print(f"\n🔎 Extracting confusion matrix for {args.arch_a} seed {args.seed}")
    cm_a = extract_confusion_matrix(run_a, args.data)
    print(f"🔎 Extracting confusion matrix for {args.arch_b} seed {args.seed}")
    cm_b = extract_confusion_matrix(run_b, args.data)

    if cm_a is None or cm_b is None:
        print("❌ Could not extract both confusion matrices")
        return

    name_a = DISPLAY_NAMES.get(args.arch_a, args.arch_a)
    name_b = DISPLAY_NAMES.get(args.arch_b, args.arch_b)

    plot_side_by_side(cm_a, name_a, cm_b, name_b,
                      out_dir / 'confusion_comparison.png')
    write_analysis(cm_a, name_a, cm_b, name_b,
                   out_dir.parent / 'confusion_analysis.txt')

    # Save raw matrices for the appendix
    np.save(out_dir.parent / f'cm_{args.arch_a}.npy', cm_a)
    np.save(out_dir.parent / f'cm_{args.arch_b}.npy', cm_b)

    print(f"\n{'=' * 72}\n✅ CONFUSION COMPARISON COMPLETE\n{'=' * 72}")
    print(f"\n🎯 Read confusion_analysis.txt — the verdict drives your "
          "deployment recommendation in Section 8.")


if __name__ == '__main__':
    main()
