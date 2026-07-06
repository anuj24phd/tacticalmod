# Tactical-MOD

**Unifying Eight Heterogeneous Military Imagery Datasets into a Single Corpus
and Real-Time Detection Baseline**

Anuj Agrawal, Rajesh Rohilla — Delhi Technological University / BEL

This repository contains the full pipeline to (1) rebuild the Tactical-MOD
unified corpus from eight public datasets, (2) train the YOLOv8-X baseline,
and (3) reproduce every number in the paper. **No images are redistributed
here** — each source dataset must be downloaded from its official page under
its own license; this repo provides the conversion and assembly recipe.

## Headline results (validation split, 3 seeds)

| Model      | mAP@0.5      | mAP@0.5:0.95 | FPS (RTX A4000, b=1) | Params |
|------------|--------------|--------------|----------------------|--------|
| YOLOv8-X   | 66.2 ± 0.3   | 45.7 ± 0.3   | 35.8                 | 68.2M  |
| YOLOv11-X  | 65.9 ± 0.2   | 44.9 ± 0.2   | 41.5                 | 56.9M  |
| YOLOv12-X  | 64.2 ± 0.5   | 43.4 ± 0.3   | 27.2                 | 59.1M  |
| RT-DETR-L  | <1 (diverged)| —            | 29.9                 | 32.8M  |

13 classes: personnel, tank, armored vehicle, military truck, military jeep,
fighter jet, helicopter, military drone, bomber/transport, military ship,
artillery/radar, military equipment, civilian.

## Repository contents

| File | Purpose |
|---|---|
| `convert_*.py` / conversion scripts | Per-source annotation harmonization (OBB, GeoJSON, VOC XML, MOT sequences, centroids → YOLO) |
| `quick_fix_labels.py` | Keyword repair of malformed free-text labels |
| `balance_dataset.py` | Annotation-level balancing (Algorithm 1 in the paper; `--max-civilian 30000`) |
| `train_benchmark.py` | Multi-architecture training at the shared 100-epoch protocol (crash-resume supported) |
| `eval_explicit.py` | Re-validates completed checkpoints; produces the benchmark JSON |
| `statistical_tests.py` | Pairwise Wilcoxon / paired-t significance between architectures |
| `run_ablations.py` | Per-source evaluation of the unified model |
| `confusion_comparison.py` | Cross-architecture confusion-matrix comparison |
| `dataset.yaml` | Unified 13-class dataset config |

## Rebuilding the corpus

1. **Download the eight source datasets** (official pages; observe each license):
   - DOTA — https://captain-whu.github.io/DOTA/
   - RarePlanes — https://www.cosmiqworks.org/rareplanes/
   - HRSC2016 — via the dataset authors' release
   - MTARSI — via the dataset authors' release
   - VEDAI — https://downloads.greyc.fr/vedai/
   - COWC — https://gdo152.llnl.gov/cowc/
   - VisDrone2019-DET — https://github.com/VisDrone/VisDrone-Dataset
   - Military Object Dataset — public release used in prior work [1,3]

   Place them under `datasets/<Name>/` matching the paths in the conversion
   scripts.

2. **Harmonize annotations** (five formats → YOLO):
   ```bash
   python convert_all.py --datasets-dir datasets/ \
       --out outputs/military_unified_dataset
   python quick_fix_labels.py outputs/military_unified_dataset
   ```

3. **Balance** (Algorithm 1; civilian cap 30,000):
   ```bash
   python balance_dataset.py \
       --dataset-path outputs/military_unified_dataset --max-civilian 30000
   ```

Expected final corpus: **128,626 annotations** across 13 classes
(civilian 25,138 = 19.5%).

> Note (disclosed in the paper §4.2/§6.2): the 70/15/15 split is image-level
> random, not source-stratified; RarePlanes/VEDAI/COWC contribute no
> validation labels under this split, and per-class semantics inherit the
> source→class mapping in paper Table 3.

## Training the baseline

```bash
python train_benchmark.py --arch yolov8x --seeds 42,123,456 \
    --data outputs/military_unified_dataset/dataset.yaml --yes
```
Protocol: 100 epochs, AdamW, lr0 0.001 (lrf 0.01), batch 16, 640×640,
mosaic (off last 10 epochs), mixup 0.1, AMP, on a single RTX A4000 16 GB.
Runs land in `runs/benchmark/<arch>_seed<seed>/`.

## Evaluation

```bash
# headline + per-class + measured FPS
python eval_explicit.py

# per-source performance of the unified model (no training)
python run_ablations.py \
    --data outputs/military_unified_dataset/dataset.yaml \
    --unified-run runs/benchmark/yolov8x_seed42

# pairwise significance between architectures
python statistical_tests.py --runs-dir runs/benchmark \
    --data outputs/military_unified_dataset/dataset.yaml
```

## Citation

```bibtex
@article{agrawal2026tacticalmod,
  title   = {Tactical-MOD: Unifying Eight Heterogeneous Military Imagery
             Datasets into a Single Corpus and Real-Time Detection Baseline},
  author  = {Agrawal, Anuj and Rohilla, Rajesh},
  journal = {Defence Technology (under review)},
  year    = {2026}
}
```

## License

Code: MIT. **Images/annotations of the source datasets remain under their
original licenses and are not redistributed here.**
