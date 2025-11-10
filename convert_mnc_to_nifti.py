import nibabel as nib
import os

input_file = "subject04_t1w_p4.mnc"  # correct filename
output_file = "subject04_t1w_p4.nii.gz"

print("🔍 Checking file:", input_file)
if not os.path.exists(input_file):
    raise FileNotFoundError(f"❌ File not found: {input_file}")

print("📥 Loading .mnc file...")
img = nib.load(input_file)

print("💾 Saving as .nii.gz...")
nib.save(img, output_file)

print(f"✅ Converted successfully → {output_file}")
