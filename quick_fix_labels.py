#!/usr/bin/env python3
"""
Quick fix for corrupt labels in unified dataset
"""

import os
from pathlib import Path

def fix_corrupt_labels(dataset_path):
    dataset_path = Path(dataset_path)
    
    fixed = 0
    errors = []
    
    for split in ['train', 'val', 'test']:
        label_dir = dataset_path / 'labels' / split
        if not label_dir.exists():
            continue
        
        for label_path in label_dir.glob('*.txt'):
            try:
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                new_lines = []
                file_needs_fix = False
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    # Check if first part is numeric
                    try:
                        class_id = int(parts[0])
                        # Valid line
                        new_lines.append(line + '\n')
                    except ValueError:
                        # Corrupt - has text instead of number
                        file_needs_fix = True
                        errors.append(f"{label_path.name}: '{parts[0]}'")
                        
                        # Try to fix: extract class from text
                        text_class = parts[0].lower()
                        
                        # Map common text labels to IDs
                        if 'soldier' in text_class or 'personnel' in text_class or 'person' in text_class:
                            class_id = 0
                        elif 'tank' in text_class:
                            class_id = 1
                        elif 'armor' in text_class or 'apc' in text_class:
                            class_id = 2
                        elif 'truck' in text_class:
                            class_id = 3
                        elif 'jeep' in text_class or 'humvee' in text_class:
                            class_id = 4
                        elif 'jet' in text_class or 'fighter' in text_class or 'plane' in text_class:
                            class_id = 5
                        elif 'heli' in text_class:
                            class_id = 6
                        elif 'drone' in text_class or 'uav' in text_class:
                            class_id = 7
                        elif 'bomber' in text_class or 'transport' in text_class:
                            class_id = 8
                        elif 'ship' in text_class:
                            class_id = 9
                        elif 'artillery' in text_class or 'radar' in text_class:
                            class_id = 10
                        elif 'equipment' in text_class:
                            class_id = 11
                        elif 'civilian' in text_class or 'car' in text_class:
                            class_id = 12
                        else:
                            class_id = 0  # Default to personnel for camouflage_soldier
                        
                        # Reconstruct line
                        new_line = f"{class_id} {' '.join(parts[1:5])}\n"
                        new_lines.append(new_line)
                
                if file_needs_fix and new_lines:
                    with open(label_path, 'w') as f:
                        f.writelines(new_lines)
                    fixed += 1
                    print(f"   ✅ Fixed: {label_path.name}")
                    
            except Exception as e:
                print(f"   ❌ Error: {label_path.name}: {e}")
    
    print(f"\n{'='*50}")
    print(f"Fixed {fixed} files")
    
    if errors:
        print(f"\nCorrupt entries found:")
        for err in errors[:20]:
            print(f"   {err}")

if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'outputs/military_unified_dataset'
    fix_corrupt_labels(path)
