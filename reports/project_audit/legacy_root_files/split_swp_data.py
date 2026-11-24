import os
import shutil
from pathlib import Path
from datetime import datetime
import re

# Define source SWP folders
swp_193 = Path(r"E:\VSSC_Project\AIA 193 & 211\SDO_AIA_Daily_Dataset\raw\SWP_193")
swp_211 = Path(r"E:\VSSC_Project\AIA 193 & 211\SDO_AIA_Daily_Dataset\raw\SWP_211")

# Define date ranges for split
# Training: 2010-2016, Testing: 2017-2019, Validation: 2020-2025
split_dates = {
    'train': (2010, 2016),
    'test': (2017, 2019),
    'val': (2020, 2025)
}

def get_split(year):
    """Determine which split a year belongs to"""
    for split_name, (start_year, end_year) in split_dates.items():
        if start_year <= year <= end_year:
            return split_name
    return 'val'

def organize_swp_channel(source_dir, channel_name):
    """Organize SWP data into train/test/val splits"""
    
    # Create output directory structure
    output_base = Path(r"E:\VSSC_Project\AIA 193 & 211\SDO_AIA_Daily_Dataset\raw\SWP_split")
    
    for split_name in ['train', 'test', 'val']:
        split_dir = output_base / split_name / channel_name / channel_name
        split_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all FITS files recursively
    pattern = re.compile(r"^AIA(\d{4})(\d{2})(\d{2})_.*\.fits$", re.IGNORECASE)
    
    moved = {'train': 0, 'test': 0, 'val': 0}
    skipped = 0
    
    files = [f for f in source_dir.rglob('*.fits') if pattern.match(f.name)]
    
    print(f"Processing {len(files)} files from {channel_name} channel...")
    
    for file in files:
        match = pattern.match(file.name)
        if not match:
            skipped += 1
            continue
        
        year, month, day = map(int, match.groups())
        
        # Validate date
        try:
            datetime(year, month, day)
        except ValueError:
            skipped += 1
            continue
        
        # Determine split
        split = get_split(year)
        
        # Source structure: SWP_193/193/YYYY/MM/DD/AIAYYYYMMDD_0000_0193.fits
        # We need to reconstruct the relative path from the YYYY/MM/DD part
        # file.parts will be: (drive, 'SWP_193', '193', year, month_num, day, filename)
        
        # Get the YYYY/MM/DD portion from the file path
        # Parts indices: [0]=drive, [1]=SWP_193, [2]=193, [3]=year, [4]=month, [5]=day, [6]=filename
        # But month and day may be single digit in the path, need to format properly
        
        filename = file.name
        
        # Create target folder: YYYY/MM/DD with zero-padded month/day
        target_folder = f"{year}/{month:02d}/{day:02d}"
        
        # Target path: SWP_split/split/channel/channel/YYYY/MM/DD/filename.fits
        target_dir = output_base / split / channel_name / channel_name / target_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        
        target_file = target_dir / filename
        
        # Copy file (preserve metadata)
        shutil.copy2(str(file), str(target_file))
        moved[split] += 1
    
    print(f"Split results for {channel_name}:")
    print(f"  Train: {moved['train']} files")
    print(f"  Test: {moved['test']} files")
    print(f"  Val: {moved['val']} files")
    print(f"  Skipped: {skipped} files")
    print()
    
    return moved

# Process both channels
print("=" * 60)
print("SPLITTING SWP DATA FOR TRAIN/TEST/VAL")
print("=" * 60)
print()

moved_193 = organize_swp_channel(swp_193, '193')
moved_211 = organize_swp_channel(swp_211, '211')

print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"193 Channel - Train: {moved_193['train']}, Test: {moved_193['test']}, Val: {moved_193['val']}")
print(f"211 Channel - Train: {moved_211['train']}, Test: {moved_211['test']}, Val: {moved_211['val']}")
print()
total = moved_193['train'] + moved_193['test'] + moved_193['val'] + \
        moved_211['train'] + moved_211['test'] + moved_211['val']
print(f"Total files moved: {total}")