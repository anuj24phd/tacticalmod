#!/usr/bin/env python3
"""
Explicit-run benchmark eval.
Points directly at the verified COMPLETE run directories (100 epochs, best.pt
present), bypassing results.json discovery — which is unreliable in this folder
because failed re-launches left empty dirs and auto-incremented duplicates.

Edit RUNS if you finish more seeds. Validates each best.pt on the val split,
reports per-architecture mean +/- std (where >1 seed exists), per-class mAP@0.5,
and FPS. All numbers are VALIDATION-set (no held-out test split exists).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

RUNS_DIR = Path("runs/benchmark")
DATA = "outputs/military_unified_dataset/dataset.yaml"
SPLIT = "val"

# arch -> list of (seed, dirname). ONLY verified complete runs.
RUNS = {
    "yolov8x":  [(42, "yolov8x_seed424"), (123, "yolov8x_seed123"), (456, "yolov8x_seed456")],
    "yolo11x":  [(42, "yolo11x_seed42")],                       # only seed 42 finished
    "yolo12x":  [(42, "yolo12x_seed42")],                       # only seed 42 finished
    "rtdetr-l": [(42, "rtdetr-l_seed42_noamp_b1_probe")],       # 10-epoch probe — UNDERTRAINED
}
RTDETR_ARCHS = {"rtdetr-l"}
DISPLAY = {"yolov8x": "YOLOv8-X", "yolo11x": "YOLOv11-X",
           "yolo12x": "YOLOv12-X", "rtdetr-l": "RT-DETR-L"}
UNDERTRAINED = {"rtdetr-l"}   # flagged so it is not mistaken for a peer baseline


def load(arch, ckpt):
    from ultralytics import YOLO, RTDETR
    return (RTDETR if arch in RTDETR_ARCHS else YOLO)(str(ckpt))


def measure_fps(arch, ckpt, imgsz=640, device=0, warmup=30, n=150):
    m = load(arch, ckpt)
    net = m.model.to(device).eval()
    params_M = sum(p.numel() for p in net.parameters()) / 1e6
    try:
        x = torch.zeros(1, 3, imgsz, imgsz, device=device)
        with torch.no_grad():
            for _ in range(warmup):
                net(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n):
                net(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.time() - t0) / n * 1000.0
        return {"params_M": round(params_M, 1), "latency_ms": round(ms, 2),
                "fps": round(1000.0 / ms, 1)}
    except Exception as e:
        print(f"   FPS measure failed for {arch}: {e}")
        return {"params_M": round(params_M, 1), "latency_ms": None, "fps": None}


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    out = {}
    print(f"Evaluating on split='{SPLIT}'\n" + "=" * 60)
    for arch, runs in RUNS.items():
        per_seed, per_class_rep, fps = [], None, None
        for seed, dname in runs:
            bp = RUNS_DIR / dname / "weights" / "best.pt"
            if not bp.exists():
                print(f"  !! {dname}: best.pt missing — skipping")
                continue
            r = load(arch, bp).val(data=DATA, split=SPLIT, device=device, verbose=False)
            row = {"seed": seed, "dir": dname,
                   "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
                   "P": float(r.box.mp), "R": float(r.box.mr)}
            per_seed.append(row)
            print(f"  {DISPLAY[arch]:11} seed={seed:<4} {dname:32} "
                  f"mAP50={row['mAP50']:.4f}  mAP50-95={row['mAP50_95']:.4f}")
            if per_class_rep is None:
                per_class_rep = {r.names[int(c)]: {"mAP50": round(float(r.box.ap50[i]), 4),
                                                   "mAP50_95": round(float(r.box.ap[i]), 4)}
                                 for i, c in enumerate(r.box.ap_class_index)}
                fps = measure_fps(arch, bp, device=device)
        if not per_seed:
            continue
        m50 = [s["mAP50"] for s in per_seed]
        m95 = [s["mAP50_95"] for s in per_seed]
        out[arch] = {
            "display": DISPLAY[arch], "undertrained": arch in UNDERTRAINED,
            "n_seeds": len(per_seed), "seeds": [s["seed"] for s in per_seed],
            "mAP50_mean": float(np.mean(m50)),
            "mAP50_std": float(np.std(m50, ddof=1)) if len(m50) > 1 else 0.0,
            "mAP50_95_mean": float(np.mean(m95)),
            "mAP50_95_std": float(np.std(m95, ddof=1)) if len(m95) > 1 else 0.0,
            "hardware": fps, "per_seed": per_seed, "per_class": per_class_rep,
        }

    Path("outputs").mkdir(exist_ok=True)
    json.dump(out, open("outputs/benchmark_explicit.json", "w"), indent=2)

    print("\n" + "=" * 60 + f"\nSUMMARY (val split)\n" + "=" * 60)
    for arch, a in out.items():
        tag = "  [UNDERTRAINED 10ep]" if a["undertrained"] else ""
        fps = a["hardware"]["fps"] if a["hardware"] else "?"
        print(f"{a['display']:11} n={a['n_seeds']} seeds={a['seeds']}  "
              f"mAP50={a['mAP50_mean']*100:.2f}+/-{a['mAP50_std']*100:.2f}  "
              f"mAP50-95={a['mAP50_95_mean']*100:.2f}+/-{a['mAP50_95_std']*100:.2f}  "
              f"FPS={fps}{tag}")
    print("\nSaved outputs/benchmark_explicit.json")


if __name__ == "__main__":
    main()
