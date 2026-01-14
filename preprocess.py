"""
DATA PREPROCESSING FOR FLOOR PLAN DETECTOR
===========================================
Organizes images into training-ready structure:
- Copies floor plans from colorful/ folder
- Helps you add non-floor plan images
- Creates train/val/test splits

Run: python data_preprocess.py
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

# ==========================================
# CONFIGURATION
# ==========================================
print("\n" + "="*70)
print("📁 FLOOR PLAN DETECTOR - DATA PREPROCESSING")
print("="*70)

# Source folders
FLOORPLAN_SOURCE = r'C:\Users\user\Desktop\Data_Preprocessing\colorful'
NON_FLOORPLAN_SOURCE = r"C:\Users\user\Desktop\UPSclae_image\non_floder_image"

# Output folder
OUTPUT_ROOT = r'C:\Users\user\Desktop\Data_Preprocessing\dataset'

print(f"\n📂 Folders:")
print(f"   Floor plans from: {FLOORPLAN_SOURCE}")
print(f"   Non-floor plans from: {NON_FLOORPLAN_SOURCE}")
print(f"   Output to: {OUTPUT_ROOT}")
print("="*70 + "\n")

# ==========================================
# STEP 1: COLLECT FLOOR PLAN IMAGES
# ==========================================
def collect_floorplan_images():
    """Find all floor plan images"""
    print("🔍 Step 1: Collecting floor plan images...")
    
    if not os.path.exists(FLOORPLAN_SOURCE):
        print(f"❌ ERROR: Floor plan folder not found: {FLOORPLAN_SOURCE}")
        return []
    
    images = []
    for root, dirs, files in os.walk(FLOORPLAN_SOURCE):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                images.append(os.path.join(root, file))
    
    print(f"✅ Found {len(images)} floor plan images\n")
    return images

# ==========================================
# STEP 2: COLLECT NON-FLOOR PLAN IMAGES
# ==========================================
def collect_non_floorplan_images():
    """Find all non-floor plan images"""
    print("🔍 Step 2: Collecting non-floor plan images...")
    
    if not os.path.exists(NON_FLOORPLAN_SOURCE):
        print(f"⚠️  Non-floor plan folder not found!")
        print(f"\n💡 IMPORTANT: You need negative examples!")
        print(f"   Create this folder: {NON_FLOORPLAN_SOURCE}")
        print(f"\n   Add 50-100 images that are NOT floor plans:")
        print(f"   • Nature photos (landscapes, trees)")
        print(f"   • People photos (portraits, groups)")
        print(f"   • Objects (products, food, animals)")
        print(f"   • Buildings (exterior photos)")
        print(f"   • Abstract art")
        print(f"\n   Download from:")
        print(f"   • https://unsplash.com/ (free)")
        print(f"   • https://pixabay.com/ (free)")
        print(f"   • Your personal photos")
        return []
    
    images = []
    for root, dirs, files in os.walk(NON_FLOORPLAN_SOURCE):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                images.append(os.path.join(root, file))
    
    print(f"✅ Found {len(images)} non-floor plan images\n")
    return images

# ==========================================
# STEP 3: CREATE FOLDER STRUCTURE
# ==========================================
def create_folder_structure():
    """Create train/val/test folders"""
    print("📂 Step 3: Creating folder structure...")
    
    folders = [
        os.path.join(OUTPUT_ROOT, 'train', 'floorplan'),
        os.path.join(OUTPUT_ROOT, 'train', 'not_floorplan'),
        os.path.join(OUTPUT_ROOT, 'val', 'floorplan'),
        os.path.join(OUTPUT_ROOT, 'val', 'not_floorplan'),
        os.path.join(OUTPUT_ROOT, 'test', 'floorplan'),
        os.path.join(OUTPUT_ROOT, 'test', 'not_floorplan'),
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"   ✅ {folder}")
    
    print()

# ==========================================
# STEP 4: SPLIT AND COPY IMAGES
# ==========================================
def split_and_copy_images(floorplan_images, non_floorplan_images):
    """Split images into train/val/test and copy"""
    print("📋 Step 4: Splitting and copying images...")
    print("-" * 70)
    
    if len(floorplan_images) == 0:
        print("❌ ERROR: No floor plan images found!")
        return False
    
    if len(non_floorplan_images) == 0:
        print("❌ ERROR: No non-floor plan images found!")
        print("\n💡 This is CRITICAL! Without negative examples:")
        print("   • Model will classify EVERYTHING as floor plan")
        print("   • It won't learn what is NOT a floor plan")
        print("   • Training will be useless!")
        return False
    
    # Shuffle
    random.seed(42)
    random.shuffle(floorplan_images)
    random.shuffle(non_floorplan_images)
    
    # Split floor plans (70% train, 15% val, 15% test)
    fp_train, fp_temp = train_test_split(floorplan_images, test_size=0.3, random_state=42)
    fp_val, fp_test = train_test_split(fp_temp, test_size=0.5, random_state=42)
    
    # Split non-floor plans
    nfp_train, nfp_temp = train_test_split(non_floorplan_images, test_size=0.3, random_state=42)
    nfp_val, nfp_test = train_test_split(nfp_temp, test_size=0.5, random_state=42)
    
    print(f"\n📊 Data Split:")
    print(f"   TRAIN:")
    print(f"      Floor plans: {len(fp_train)}")
    print(f"      Not floor plans: {len(nfp_train)}")
    print(f"      Total: {len(fp_train) + len(nfp_train)}")
    
    print(f"\n   VALIDATION:")
    print(f"      Floor plans: {len(fp_val)}")
    print(f"      Not floor plans: {len(nfp_val)}")
    print(f"      Total: {len(fp_val) + len(nfp_val)}")
    
    print(f"\n   TEST:")
    print(f"      Floor plans: {len(fp_test)}")
    print(f"      Not floor plans: {len(nfp_test)}")
    print(f"      Total: {len(fp_test) + len(nfp_test)}")
    
    # Copy files
    print("\n📦 Copying files...")
    
    def copy_files(file_list, dest_folder, prefix):
        for idx, src_path in enumerate(file_list):
            ext = os.path.splitext(src_path)[1]
            dest_name = f"{prefix}_{idx:04d}{ext}"
            dest_path = os.path.join(dest_folder, dest_name)
            try:
                shutil.copy2(src_path, dest_path)
                if (idx + 1) % 20 == 0:
                    print(f"   Copied {idx + 1}/{len(file_list)} to {prefix}...", end='\r')
            except Exception as e:
                print(f"\n   ⚠️ Error copying {src_path}: {e}")
        print(f"   ✅ Copied {len(file_list)} to {prefix}          ")
    
    # Copy train
    copy_files(fp_train, os.path.join(OUTPUT_ROOT, 'train', 'floorplan'), 'train_fp')
    copy_files(nfp_train, os.path.join(OUTPUT_ROOT, 'train', 'not_floorplan'), 'train_nfp')
    
    # Copy val
    copy_files(fp_val, os.path.join(OUTPUT_ROOT, 'val', 'floorplan'), 'val_fp')
    copy_files(nfp_val, os.path.join(OUTPUT_ROOT, 'val', 'not_floorplan'), 'val_nfp')
    
    # Copy test
    copy_files(fp_test, os.path.join(OUTPUT_ROOT, 'test', 'floorplan'), 'test_fp')
    copy_files(nfp_test, os.path.join(OUTPUT_ROOT, 'test', 'not_floorplan'), 'test_nfp')
    
    print("-" * 70 + "\n")
    return True

# ==========================================
# MAIN
# ==========================================
def main():
    print("Starting preprocessing...\n")
    
    # Step 1: Collect floor plans
    floorplan_images = collect_floorplan_images()
    
    # Step 2: Collect non-floor plans
    non_floorplan_images = collect_non_floorplan_images()
    
    # Check if we have both classes
    total = len(floorplan_images) + len(non_floorplan_images)
    
    if total == 0:
        print("="*70)
        print("❌ NO IMAGES FOUND!")
        print("="*70)
        print("\n📝 Action Required:")
        print("   1. Check floor plan folder exists with images")
        print("   2. Create non-floor plan folder with images")
        print("   3. Run this script again")
        print("="*70 + "\n")
        return
    
    if len(non_floorplan_images) == 0:
        print("="*70)
        print("⚠️  CRITICAL: NO NON-FLOOR PLAN IMAGES!")
        print("="*70)
        print("\nWhy this is a problem:")
        print("   • Your model will only see floor plans")
        print("   • It will classify EVERYTHING as floor plan")
        print("   • It won't learn what is NOT a floor plan")
        print("\nWhat to do:")
        print(f"   1. Create folder: {NON_FLOORPLAN_SOURCE}")
        print("   2. Add 50-100 regular photos:")
        print("      • Nature/landscapes")
        print("      • People/portraits")  
        print("      • Objects/products")
        print("      • Building exteriors")
        print("   3. Run this script again")
        print("\nWhere to get images:")
        print("   • https://unsplash.com/ (free)")
        print("   • https://pixabay.com/ (free)")
        print("   • Your phone photos")
        print("="*70 + "\n")
        return
    
    # Check balance
    ratio = len(floorplan_images) / len(non_floorplan_images)
    
    if ratio > 3 or ratio < 0.33:
        print("⚠️  WARNING: Imbalanced dataset!")
        print(f"   Floor plans: {len(floorplan_images)}")
        print(f"   Non-floor plans: {len(non_floorplan_images)}")
        print(f"   Ratio: {ratio:.2f}:1")
        print("\n💡 For best results, aim for roughly equal numbers")
        print("   (between 0.5:1 and 2:1 ratio)\n")
        
        response = input("Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            print("Cancelled. Add more images and try again.\n")
            return
    
    # Step 3: Create folders
    create_folder_structure()
    
    # Step 4: Split and copy
    success = split_and_copy_images(floorplan_images, non_floorplan_images)
    
    if success:
        print("="*70)
        print("✨ PREPROCESSING COMPLETE!")
        print("="*70)
        print(f"\n📁 Dataset ready at: {OUTPUT_ROOT}")
        print(f"\n📊 Final Dataset:")
        print(f"   Total images: {total}")
        print(f"   • Floor plans: {len(floorplan_images)}")
        print(f"   • Non-floor plans: {len(non_floorplan_images)}")
        print(f"\n✅ Data is balanced and ready for training!")
        print("\n📝 Next Step:")
        print("   python train.py")
        print("="*70 + "\n")
    else:
        print("="*70)
        print("❌ PREPROCESSING FAILED")
        print("="*70)
        print("\nPlease fix the issues above and try again.\n")

if __name__ == '__main__':
    main()