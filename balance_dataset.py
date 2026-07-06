#!/usr/bin/env python3
"""
BALANCE MILITARY DATASET
========================
Fixes class imbalance by undersampling the civilian class (67.5% → ~15-20%)

Before:
  civilian: 281,649 (67.5%) ← TOO DOMINANT
  
After:
  civilian: ~30,000 (15-20%) ← Balanced with military classes

Usage:
    python balance_dataset.py --dataset-path outputs/military_unified_dataset
"""

import os
import random
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import argparse

def analyze_dataset(dataset_path):
    """Analyze class distribution"""
    dataset_path = Path(dataset_path)
    
    class_names = {
        0: 'military_personnel',
        1: 'tank',
        2: 'armored_vehicle',
        3: 'military_truck',
        4: 'military_jeep',
        5: 'fighter_jet',
        6: 'helicopter',
        7: 'military_drone',
        8: 'bomber_transport',
        9: 'military_ship',
        10: 'artillery_radar',
        11: 'military_equipment',
        12: 'civilian',
    }
    
    class_counts = defaultdict(int)
    class_files = defaultdict(list)  # class_id -> list of (img_path, label_path)
    
    for split in ['train', 'val']:
        label_dir = dataset_path / 'labels' / split
        img_dir = dataset_path / 'images' / split
        
        if not label_dir.exists():
            continue
        
        for label_path in label_dir.glob('*.txt'):
            img_path = img_dir / (label_path.stem + '.jpg')
            
            if not img_path.exists():
                # Try other extensions
                for ext in ['.png', '.jpeg', '.bmp']:
                    candidate = img_dir / (label_path.stem + ext)
                    if candidate.exists():
                        img_path = candidate
                        break
            
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            # Get all classes in this image
            classes_in_image = set()
            for line in lines:
                parts = line.strip().split()
                if parts:
                    cls = int(parts[0])
                    class_counts[cls] += 1
                    classes_in_image.add(cls)
            
            # Track files by primary class (for removal decisions)
            for cls in classes_in_image:
                class_files[cls].append((img_path, label_path, split))
    
    return class_counts, class_files, class_names


def balance_dataset(dataset_path, max_civilian=30000, backup=True):
    """Balance dataset by removing excess civilian annotations"""
    
    dataset_path = Path(dataset_path)
    
    print("="*70)
    print("📊 ANALYZING DATASET")
    print("="*70)
    
    class_counts, class_files, class_names = analyze_dataset(dataset_path)
    
    # Print before stats
    print("\n📈 BEFORE BALANCING:")
    print("-"*50)
    total = sum(class_counts.values())
    for cls_id in sorted(class_counts.keys()):
        count = class_counts[cls_id]
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"   {cls_id:2d} {class_names.get(cls_id, 'unknown'):25s}: {count:7d} ({pct:5.1f}%) {bar}")
    print("-"*50)
    print(f"   TOTAL: {total:,}")
    
    current_civilian = class_counts.get(12, 0)
    
    if current_civilian <= max_civilian:
        print(f"\n   ✅ Civilian count ({current_civilian}) already <= {max_civilian}")
        return
    
    excess = current_civilian - max_civilian
    print(f"\n   Current civilian: {current_civilian:,}")
    print(f"   Target max: {max_civilian:,}")
    print(f"   Need to remove: {excess:,} civilian annotations")
    
    # =========================================================================
    # STRATEGY: Remove civilian annotations from label files
    # Priority: Remove from images with MANY civilians first
    # =========================================================================
    
    # Collect all label files with civilian annotations
    files_with_civilians = []  # (label_path, img_path, split, civilian_count, has_military)
    
    for split in ['train', 'val']:
        label_dir = dataset_path / 'labels' / split
        img_dir = dataset_path / 'images' / split
        
        if not label_dir.exists():
            continue
        
        for label_path in label_dir.glob('*.txt'):
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            civilian_count = 0
            has_military = False
            
            for line in lines:
                parts = line.strip().split()
                if parts:
                    cls = int(parts[0])
                    if cls == 12:
                        civilian_count += 1
                    else:
                        has_military = True
            
            if civilian_count > 0:
                img_path = img_dir / (label_path.stem + '.jpg')
                files_with_civilians.append({
                    'label_path': label_path,
                    'img_path': img_path,
                    'split': split,
                    'civilian_count': civilian_count,
                    'has_military': has_military
                })
    
    print(f"\n   Found {len(files_with_civilians)} files with civilian annotations")
    
    # Separate into civilian-only and mixed
    civilian_only = [f for f in files_with_civilians if not f['has_military']]
    mixed_files = [f for f in files_with_civilians if f['has_military']]
    
    print(f"   - Civilian-only images: {len(civilian_only)}")
    print(f"   - Mixed (civilian + military): {len(mixed_files)}")
    
    # Backup directory
    if backup:
        backup_dir = dataset_path / 'backup_civilian'
        backup_dir.mkdir(exist_ok=True)
        (backup_dir / 'images').mkdir(exist_ok=True)
        (backup_dir / 'labels').mkdir(exist_ok=True)
        (backup_dir / 'modified_labels_backup').mkdir(exist_ok=True)
    
    removed_annotations = 0
    removed_images = 0
    modified_files = 0
    
    # =========================================================================
    # STEP 1: Remove civilian-only images entirely
    # =========================================================================
    if civilian_only and removed_annotations < excess:
        print(f"\n🗑️  STEP 1: Removing civilian-only images...")
        
        # Sort by civilian count (remove high-count first for efficiency)
        civilian_only.sort(key=lambda x: x['civilian_count'], reverse=True)
        
        for f in tqdm(civilian_only, desc="   Removing civilian-only"):
            if removed_annotations >= excess:
                break
            
            try:
                label_path = f['label_path']
                img_path = f['img_path']
                
                # Backup
                if backup:
                    if img_path.exists():
                        shutil.copy(str(img_path), str(backup_dir / 'images' / img_path.name))
                    shutil.copy(str(label_path), str(backup_dir / 'labels' / label_path.name))
                
                # Remove
                if img_path.exists():
                    os.remove(img_path)
                os.remove(label_path)
                
                removed_annotations += f['civilian_count']
                removed_images += 1
                
            except Exception as e:
                continue
        
        print(f"   ✅ Removed {removed_images} civilian-only images ({removed_annotations} annotations)")
    
    # =========================================================================
    # STEP 2: Remove civilian annotations from mixed images
    # =========================================================================
    if removed_annotations < excess and mixed_files:
        print(f"\n🗑️  STEP 2: Removing civilian annotations from mixed images...")
        print(f"   Still need to remove: {excess - removed_annotations:,} annotations")
        
        # Sort by civilian count (process high-count first)
        mixed_files.sort(key=lambda x: x['civilian_count'], reverse=True)
        
        for f in tqdm(mixed_files, desc="   Modifying mixed files"):
            if removed_annotations >= excess:
                break
            
            try:
                label_path = f['label_path']
                
                # Read current labels
                with open(label_path, 'r') as file:
                    lines = file.readlines()
                
                # Backup original
                if backup:
                    shutil.copy(str(label_path), 
                               str(backup_dir / 'modified_labels_backup' / label_path.name))
                
                # Filter out civilian annotations
                new_lines = []
                civilians_removed_this_file = 0
                
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        cls = int(parts[0])
                        if cls == 12:  # Civilian
                            if removed_annotations < excess:
                                removed_annotations += 1
                                civilians_removed_this_file += 1
                                continue  # Skip this annotation
                        new_lines.append(line)
                
                # Write back (only military annotations remain)
                if new_lines:
                    with open(label_path, 'w') as file:
                        file.writelines(new_lines)
                    modified_files += 1
                else:
                    # If no lines left, remove the file
                    os.remove(label_path)
                    img_path = f['img_path']
                    if img_path.exists():
                        os.remove(img_path)
                    removed_images += 1
                
            except Exception as e:
                continue
        
        print(f"   ✅ Modified {modified_files} files, removed {removed_images} empty files")
    
    print(f"\n   📊 TOTAL REMOVED: {removed_annotations:,} civilian annotations")
    
    if backup:
        print(f"   📁 Backups saved to: {backup_dir}")
    
    # =========================================================================
    # Re-analyze and show results
    # =========================================================================
    print("\n" + "="*70)
    print("📊 AFTER BALANCING")
    print("="*70)
    
    class_counts_after, _, _ = analyze_dataset(dataset_path)
    
    print("\n📈 NEW CLASS DISTRIBUTION:")
    print("-"*50)
    total = sum(class_counts_after.values())
    for cls_id in sorted(class_counts_after.keys()):
        count = class_counts_after[cls_id]
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"   {cls_id:2d} {class_names.get(cls_id, 'unknown'):25s}: {count:7d} ({pct:5.1f}%) {bar}")
    print("-"*50)
    print(f"   TOTAL: {total:,}")
    
    # Calculate improvement
    old_civilian_pct = class_counts.get(12, 0) / sum(class_counts.values()) * 100
    new_civilian_pct = class_counts_after.get(12, 0) / total * 100 if total > 0 else 0
    
    print(f"\n   📉 Civilian: {old_civilian_pct:.1f}% → {new_civilian_pct:.1f}%")
    
    if new_civilian_pct < old_civilian_pct:
        print(f"   ✅ Successfully balanced! Military classes now more prominent.")
    else:
        print(f"   ⚠️ Could not reduce further.")


def main():
    parser = argparse.ArgumentParser(description='Balance Military Dataset')
    parser.add_argument('--dataset-path', type=str, default='outputs/military_unified_dataset',
                       help='Path to unified dataset')
    parser.add_argument('--max-civilian', type=int, default=30000,
                       help='Maximum civilian annotations to keep')
    parser.add_argument('--no-backup', action='store_true',
                       help='Delete files instead of backing up')
    
    args = parser.parse_args()
    
    balance_dataset(args.dataset_path, args.max_civilian, backup=not args.no_backup)


if __name__ == '__main__':
    main()