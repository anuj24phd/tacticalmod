#!/usr/bin/env python3
"""
TACTICAL-MOD PER-SOURCE EVALUATION (fixed)
==========================================
Scores an existing checkpoint on each source's slice of the val split.
NO TRAINING. Fixes vs previous version:
  * Source matched by EXACT first filename token (military/mtarsi/dota/
    visdrone/hrsc) -- the 5 sources actually present in val.
  * Filtered list files are written with ABSOLUTE image paths, and the
    temp yaml drops the 'path' root, so Ultralytics no longer doubles paths.
  * Default unified run = runs/benchmark/yolov8x_seed424 (the real dir).

Usage:
  python eval_per_source.py \
      --data outputs/military_unified_dataset/dataset.yaml \
      --unified-run runs/benchmark/yolov8x_seed424

Output: outputs/benchmark/ablation_results.json  (per-source overall +
per-class mAP@0.5, plus image/label counts for the paper table).
"""
import argparse, json
from pathlib import Path
import torch, yaml

CLASS_NAMES = {0:'Personnel',1:'Tank',2:'Armored Vehicle',3:'Military Truck',
 4:'Military Jeep',5:'Fighter Jet',6:'Helicopter',7:'Military Drone',
 8:'Bomber/Tpt',9:'Military Ship',10:'Artillery/Radar',
 11:'Military Equipment',12:'Civilian'}

# EXACT first-token prefixes present in the val split (verified by user):
SOURCES = {
    'MilObject': 'military',
    'MTARSI':    'mtarsi',
    'DOTA':      'dota',
    'VisDrone':  'visdrone',
    'HRSC2016':  'hrsc',
}

def eval_ckpt(weights, data_yaml, device):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    v = m.val(data=str(data_yaml), split='val', device=device, verbose=False)
    out = {'mAP_50': float(v.box.map50), 'mAP_50_95': float(v.box.map),
           'precision': float(v.box.mp), 'recall': float(v.box.mr),
           'per_class': {}}
    for pos, cid in enumerate(v.box.ap_class_index):
        cid = int(cid)
        out['per_class'][str(cid)] = {'name': CLASS_NAMES.get(cid, str(cid)),
                                      'mAP_50': round(float(v.box.ap50[pos]), 4)}
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--unified-run', default='runs/benchmark/yolov8x_seed424')
    p.add_argument('--tmp-dir', default='outputs/ablation_tmp')
    p.add_argument('--output-dir', default='outputs/benchmark')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    device = args.device if args.device else (0 if torch.cuda.is_available() else 'cpu')
    base = yaml.safe_load(Path(args.data).read_text())
    root = Path(base.get('path', '.')).expanduser().resolve()
    val_rel = base['val']
    val_dir = (root / val_rel) if not Path(val_rel).is_absolute() else Path(val_rel)
    if not val_dir.exists():
        raise SystemExit(f"val dir not found: {val_dir}")

    weights = Path(args.unified_run) / 'weights' / 'best.pt'
    if not weights.exists():
        raise SystemExit(f"best.pt not found: {weights}\n(ls runs/benchmark/ and pass --unified-run)")

    tmp = Path(args.tmp_dir); tmp.mkdir(parents=True, exist_ok=True)
    outd = Path(args.output_dir); outd.mkdir(parents=True, exist_ok=True)

    # bucket val images by exact first token before '_'
    all_imgs = sorted([p for p in val_dir.iterdir()
                       if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    print(f"val images: {len(all_imgs)}")
    buckets = {name: [] for name in SOURCES}
    unmatched = 0
    for im in all_imgs:
        tok = im.name.split('_', 1)[0].lower()
        for name, pref in SOURCES.items():
            if tok == pref:
                buckets[name].append(im.resolve())
                break
        else:
            unmatched += 1
    if unmatched:
        print(f"NOTE: {unmatched} images matched no source prefix")

    results = {'split': 'val', 'unified_run': str(args.unified_run),
               'note': ('Per-source evaluation of the single unified model. '
                        'RarePlanes/VEDAI/COWC have zero val images under the '
                        'current random split and cannot be evaluated.'),
               'per_source': {}}

    for name, imgs in buckets.items():
        print(f"\n=== {name}: {len(imgs)} val images ===")
        if not imgs:
            results['per_source'][name] = {'val_images': 0, 'skipped': True}
            continue
        lst = tmp / f'val_{name}.txt'
        lst.write_text('\n'.join(str(i) for i in imgs) + '\n')
        # yaml WITHOUT 'path' root; absolute txt path; absolute image paths inside
        cfg = {'train': str(lst),  # required key; unused for val
               'val': str(lst.resolve()),
               'names': base['names']}
        yml = tmp / f'dataset_{name}.yaml'
        yml.write_text(yaml.safe_dump(cfg))
        try:
            r = eval_ckpt(weights, yml, device)
            r['val_images'] = len(imgs)
            results['per_source'][name] = r
            print(f"   mAP@0.5={r['mAP_50']*100:.1f}  mAP@.5:.95={r['mAP_50_95']*100:.1f}")
        except Exception as e:
            print(f"   FAILED: {e}")
            results['per_source'][name] = {'val_images': len(imgs), 'error': str(e)}

    out = outd / 'ablation_results.json'
    out.write_text(json.dumps(results, indent=2))
    print(f"\nDONE -> {out}\nSend this file back for the paper table.")

if __name__ == '__main__':
    main()
