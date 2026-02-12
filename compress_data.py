import nibabel as nib
import glob
import os

# This pattern looks into all subfolders (HGG, LGG) and their patient folders
data_path = "E:/MICCAI_BraTS_2019_Data_Training/**/*.nii"

# Search recursively for all .nii files
files = glob.glob(data_path, recursive=True)
print(f"Found {len(files)} files to convert.")

for file_path in files:
    # Skip if already compressed to avoid duplicates
    if file_path.endswith('.gz'):
        continue
        
    output_path = file_path + ".gz"
    
    # Only convert if the .gz version doesn't exist yet
    if not os.path.exists(output_path):
        print(f"Compressing: {os.path.basename(file_path)}")
        img = nib.load(file_path)
        nib.save(img, output_path)
    else:
        print(f"Skipping (already exists): {os.path.basename(output_path)}")

print("Processing complete!")
