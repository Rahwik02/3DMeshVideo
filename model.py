from huggingface_hub import snapshot_download
import os

# Where you want to store the model
local_dir = "./model"

# Make sure the folder exists
os.makedirs(local_dir, exist_ok=True)

# Download entire model snapshot from Hugging Face
snapshot_download(
    repo_id="jadechoghari/vfusion3d",
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # ensures full copy instead of symlinks
    resume_download=True           # continue if interrupted
)

print(f"Model downloaded and saved to {local_dir}")
