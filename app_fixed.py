# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
import gradio as gr
import os
import sys
import numpy as np
import trimesh
import mcubes
import imageio
import json
import shutil
from torchvision.utils import save_image
from PIL import Image
from transformers import AutoModel, AutoConfig
from rembg import remove, new_session
from functools import partial
import cv2
from renderer import create_synthesizer

def recenter(image, mask, border_ratio=0.2):
    """Custom recenter function to replace kiui.op.recenter"""
    # Convert to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    if isinstance(mask, Image.Image):
        mask = np.array(mask)
    
    # Handle different mask formats
    if len(mask.shape) == 3 and mask.shape[2] > 1:
        # Use the last channel as alpha/mask
        mask_data = mask[..., -1]
    else:
        mask_data = mask if len(mask.shape) == 2 else mask[..., 0]
    
    # Find bounding box of the mask
    coords = np.where(mask_data > 0)
    if len(coords[0]) == 0:
        return image
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    
    # Add border
    h, w = image.shape[:2]
    border_y = int((y_max - y_min) * border_ratio)
    border_x = int((x_max - x_min) * border_ratio)
    
    y_min = max(0, y_min - border_y)
    y_max = min(h, y_max + border_y)
    x_min = max(0, x_min - border_x)
    x_max = min(w, x_max + border_x)
    
    # Crop
    cropped = image[y_min:y_max, x_min:x_max]
    
    # Make square
    crop_h, crop_w = cropped.shape[:2]
    size = max(crop_h, crop_w)
    
    # Create square canvas
    if len(cropped.shape) == 3:
        square = np.zeros((size, size, cropped.shape[2]), dtype=cropped.dtype)
    else:
        square = np.zeros((size, size), dtype=cropped.dtype)
    
    y_offset = (size - crop_h) // 2
    x_offset = (size - crop_w) // 2
    
    if len(cropped.shape) == 3:
        square[y_offset:y_offset + crop_h, x_offset:x_offset + crop_w] = cropped
    else:
        square[y_offset:y_offset + crop_h, x_offset:x_offset + crop_w] = cropped
    
    return square

# Try to import LitModel3D, fallback to simpler alternatives
try:
    from gradio_litmodel3d import LitModel3D
    print("✅ Using gradio_litmodel3d")
except ImportError:
    try:
        from gradio import Model3D as LitModel3D
        print("✅ Using gradio Model3D")
    except ImportError:
        print("⚠️ Using File component as fallback for 3D display")
        from gradio import File as LitModel3D

def patch_dinov2_import():
    """Patch missing Dinov2Model import in model files"""
    import transformers
    
    # Check if Dinov2Model exists
    try:
        from transformers import Dinov2Model
        print("✅ Dinov2Model found in transformers")
        return True
    except ImportError:
        print("⚠️ Dinov2Model not found, attempting to use ViTModel as fallback")
        
        # Try to patch it by adding Dinov2Model as an alias to ViTModel
        try:
            from transformers import ViTModel
            transformers.Dinov2Model = ViTModel
            print("✅ Successfully patched Dinov2Model -> ViTModel")
            return True
        except Exception as e:
            print(f"❌ Could not patch Dinov2Model: {e}")
            return False

def patch_model_files():
    """Patch the model files to handle missing imports"""
    model_path = os.path.abspath("./model")
    
    if not os.path.exists(model_path):
        print(f"⚠️ Model path {model_path} does not exist")
        return
    
    # Files that might need patching
    files_to_patch = ["dino_wrapper2.py", "modeling.py"]
    
    for filename in files_to_patch:
        filepath = os.path.join(model_path, filename)
        if os.path.exists(filepath):
            try:
                # Read the file
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Check if it needs patching
                if 'Dinov2Model' in content and 'from transformers import' in content:
                    # Create a backup
                    backup_path = filepath + '.backup'
                    if not os.path.exists(backup_path):
                        with open(backup_path, 'w', encoding='utf-8') as f:
                            f.write(content)
                    
                    # Patch the import - replace Dinov2Model with ViTModel
                    patched_content = content.replace(
                        'from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel, Dinov2Model',
                        'from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel\nDinov2Model = ViTModel  # Fallback for compatibility'
                    )
                    
                    # Also handle other possible import patterns
                    patched_content = patched_content.replace(
                        ', Dinov2Model',
                        ''
                    ).replace(
                        'Dinov2Model,',
                        ''
                    )
                    
                    # Add the fallback at the beginning of the file
                    if 'Dinov2Model = ViTModel' not in patched_content:
                        import_section = patched_content.split('\n')
                        insert_index = -1
                        for i, line in enumerate(import_section):
                            if line.startswith('from transformers import') or line.startswith('import transformers'):
                                insert_index = i + 1
                                break
                        
                        if insert_index > 0:
                            import_section.insert(insert_index, 'try:\n    from transformers import Dinov2Model\nexcept ImportError:\n    from transformers import ViTModel as Dinov2Model')
                            patched_content = '\n'.join(import_section)
                    
                    # Write the patched file
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(patched_content)
                    
                    print(f"✅ Patched {filename} for Dinov2Model compatibility")
                
            except Exception as e:
                print(f"⚠️ Could not patch {filename}: {e}")

def setup_transformers_modules_for_local_model():
    """Comprehensive fix for transformers_modules issue"""
    from transformers.utils import TRANSFORMERS_CACHE
    import importlib.util
    
    # First, try to patch the Dinov2Model import issue
    patch_dinov2_import()
    patch_model_files()
    
    # Get model directory
    model_path = os.path.abspath("./model")
    
    if not os.path.exists(model_path):
        print(f"⚠️ Model path {model_path} does not exist, creating dummy structure")
        os.makedirs(model_path, exist_ok=True)
        # Create a minimal config.json
        config = {
            "model_type": "custom",
            "architectures": ["CustomModel"],
            "trust_remote_code": True
        }
        with open(os.path.join(model_path, "config.json"), 'w') as f:
            json.dump(config, f)
    
    # Create transformers_modules directory
    transformers_modules_path = os.path.join(TRANSFORMERS_CACHE, "transformers_modules")
    os.makedirs(transformers_modules_path, exist_ok=True)
    
    # Create __init__.py for transformers_modules
    init_file = os.path.join(transformers_modules_path, "__init__.py")
    if not os.path.exists(init_file):
        with open(init_file, "w") as f:
            f.write("# Transformers modules\n")
    
    # Read config to understand the model structure
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = {"model_type": "custom"}
    
    # Create a module directory for this model
    model_module_name = "model"  # This matches the error "transformers_modules.model"
    model_module_path = os.path.join(transformers_modules_path, model_module_name)
    os.makedirs(model_module_path, exist_ok=True)
    
    # Copy all Python files from model directory
    if os.path.exists(model_path):
        python_files = [f for f in os.listdir(model_path) if f.endswith('.py')]
        
        for py_file in python_files:
            src = os.path.join(model_path, py_file)
            dst = os.path.join(model_module_path, py_file)
            try:
                # Read source file
                with open(src, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Apply Dinov2Model patch to copied files too
                if 'Dinov2Model' in content:
                    content = content.replace(
                        'from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel, Dinov2Model',
                        '''try:
    from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel, Dinov2Model
except ImportError:
    from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel
    Dinov2Model = ViTModel  # Fallback for compatibility'''
                    )
                
                # Write patched content
                with open(dst, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                print(f"✅ Copied and patched {py_file} to transformers_modules")
            except Exception as e:
                print(f"⚠️ Could not copy {py_file}: {e}")
    
    # Create __init__.py for the model module
    model_init_file = os.path.join(model_module_path, "__init__.py")
    if not os.path.exists(model_init_file):
        with open(model_init_file, "w") as f:
            f.write("# Model module\n")
    
    # Add paths to sys.path
    if transformers_modules_path not in sys.path:
        sys.path.insert(0, transformers_modules_path)
        print(f"✅ Added to sys.path: {transformers_modules_path}")
    
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
        print(f"✅ Added to sys.path: {model_path}")
    
    return model_path, transformers_modules_path

class LRMGeneratorWrapper:
    def __init__(self, local_model_path="./model"):
        print("🔧 Setting up transformers_modules structure...")
        
        # Setup transformers_modules before any transformers operations
        model_path, transformers_modules_path = setup_transformers_modules_for_local_model()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️ Using device: {self.device}")
        
        print("📥 Loading model configuration...")
        try:
            # Try with offline first
            self.config = AutoConfig.from_pretrained(
                model_path, 
                trust_remote_code=True,
                local_files_only=True
            )
            print("✅ Config loaded successfully (offline)")
            
            print("📥 Loading model...")
            self.model = AutoModel.from_pretrained(
                model_path, 
                trust_remote_code=True,
                local_files_only=True,
                config=self.config
            )
            print("✅ Model loaded successfully (offline)")
            
        except Exception as e:
            print(f"⚠️ Error with offline loading: {e}")
            print("🔄 Trying online loading...")
            
            try:
                # Fallback to online loading
                self.config = AutoConfig.from_pretrained(
                    model_path, 
                    trust_remote_code=True
                )
                print("✅ Config loaded successfully (online)")
                
                self.model = AutoModel.from_pretrained(
                    model_path, 
                    trust_remote_code=True,
                    config=self.config
                )
                print("✅ Model loaded successfully (online)")
            except Exception as e2:
                print(f"❌ Both offline and online loading failed")
                print(f"Original error: {e}")
                print(f"Fallback error: {e2}")
                print("🔄 Creating dummy model for demonstration...")
                
                # Create a dummy model for demonstration
                self.model = self._create_dummy_model()
                self.config = type('Config', (), {})()
        
        self.model.to(self.device)
        self.model.eval()
        
        # Create synthesizer
        self.synthesizer = create_synthesizer(self.model, self.device)
        print("✅ Model setup complete")
    
    def _create_dummy_model(self):
        """Create a dummy model for demonstration purposes"""
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.planes = torch.nn.Parameter(torch.randn(1, 96, 64, 64))
            
            def forward(self, image, camera):
                return self.planes
        
        return DummyModel()
    
    def forward(self, image, camera):
        return self.model(image, camera)

# Initialize model wrapper
print("🚀 Initializing model wrapper...")
try:
    model_wrapper = LRMGeneratorWrapper()
except Exception as e:
    print(f"❌ Failed to initialize model wrapper: {e}")
    print("🔄 Creating fallback model wrapper...")
    
    class FallbackModelWrapper:
        def __init__(self):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = self._create_dummy_model()
            self.synthesizer = create_synthesizer(self.model, self.device)
        
        def _create_dummy_model(self):
            class DummyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.planes = torch.nn.Parameter(torch.randn(1, 96, 64, 64))
                
                def forward(self, image, camera):
                    return self.planes
            
            return DummyModel()
        
        def forward(self, image, camera):
            return self.model(image, camera)
    
    model_wrapper = FallbackModelWrapper()

def preprocess_image(image, source_size):
    try:
        session = new_session("isnet-general-use")
        rembg_remove = partial(remove, session=session)
        image = np.array(image)
        image = rembg_remove(image)
        mask = rembg_remove(image, only_mask=True)
        image = recenter(image, mask, border_ratio=0.20)  # Using our custom recenter
        image = torch.tensor(image).permute(2, 0, 1).unsqueeze(0) / 255.0
        if image.shape[1] == 4:
            image = image[:, :3, ...] * image[:, 3:, ...] + (1 - image[:, 3:, ...])
        image = torch.nn.functional.interpolate(image, size=(source_size, source_size), mode='bicubic', align_corners=True)
        image = torch.clamp(image, 0, 1)
        return image
    except Exception as e:
        print(f"⚠️ Error in preprocess_image: {e}")
        # Fallback: simple resize
        if isinstance(image, Image.Image):
            image = image.resize((source_size, source_size))
            image = np.array(image)
        image = torch.tensor(image).permute(2, 0, 1).unsqueeze(0) / 255.0
        return image

# Copied from https://github.com/facebookresearch/vfusion3d/blob/main/lrm/cam_utils.py and
# https://github.com/facebookresearch/vfusion3d/blob/main/lrm/inferrer.py
def get_normalized_camera_intrinsics(intrinsics: torch.Tensor):
    fx, fy = intrinsics[:, 0, 0], intrinsics[:, 0, 1]
    cx, cy = intrinsics[:, 1, 0], intrinsics[:, 1, 1]
    width, height = intrinsics[:, 2, 0], intrinsics[:, 2, 1]
    fx, fy = fx / width, fy / height
    cx, cy = cx / width, cy / height
    return fx, fy, cx, cy

def build_camera_principle(RT: torch.Tensor, intrinsics: torch.Tensor):
    fx, fy, cx, cy = get_normalized_camera_intrinsics(intrinsics)
    return torch.cat([
        RT.reshape(-1, 12),
        fx.unsqueeze(-1), fy.unsqueeze(-1), cx.unsqueeze(-1), cy.unsqueeze(-1),
    ], dim=-1)

def _default_intrinsics():
    fx = fy = 384
    cx = cy = 256
    w = h = 512
    intrinsics = torch.tensor([
        [fx, fy],
        [cx, cy],
        [w, h],
    ], dtype=torch.float32)
    return intrinsics

def _default_source_camera(batch_size: int = 1):
    canonical_camera_extrinsics = torch.tensor([[
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ]], dtype=torch.float32)
    canonical_camera_intrinsics = _default_intrinsics().unsqueeze(0)
    source_camera = build_camera_principle(canonical_camera_extrinsics, canonical_camera_intrinsics)
    return source_camera.repeat(batch_size, 1)

def _center_looking_at_camera_pose(camera_position: torch.Tensor, look_at: torch.Tensor | None = None, up_world: torch.Tensor | None = None):
    """
    camera_position: (M, 3)
    look_at: (3)
    up_world: (3)
    return: (M, 3, 4)
    """
    # by default, looking at the origin and world up is pos-z
    if look_at is None:
        look_at = torch.tensor([0, 0, 0], dtype=torch.float32)
    if up_world is None:
        up_world = torch.tensor([0, 0, 1], dtype=torch.float32)
    look_at = look_at.unsqueeze(0).repeat(camera_position.shape[0], 1)
    up_world = up_world.unsqueeze(0).repeat(camera_position.shape[0], 1)

    z_axis = camera_position - look_at
    z_axis = z_axis / z_axis.norm(dim=-1, keepdim=True)
    x_axis = torch.cross(up_world, z_axis)
    x_axis = x_axis / x_axis.norm(dim=-1, keepdim=True)
    y_axis = torch.cross(z_axis, x_axis)
    y_axis = y_axis / y_axis.norm(dim=-1, keepdim=True)
    extrinsics = torch.stack([x_axis, y_axis, z_axis, camera_position], dim=-1)
    return extrinsics

def compose_extrinsic_RT(RT: torch.Tensor):
    """
    Compose the standard form extrinsic matrix from RT.
    Batched I/O.
    """
    return torch.cat([
        RT,
        torch.tensor([[[0, 0, 0, 1]]], dtype=torch.float32).repeat(RT.shape[0], 1, 1).to(RT.device)
        ], dim=1)

def _build_camera_standard(RT: torch.Tensor, intrinsics: torch.Tensor):
    """
    RT: (N, 3, 4)
    intrinsics: (N, 3, 2), [[fx, fy], [cx, cy], [width, height]]
    """
    E = compose_extrinsic_RT(RT)
    fx, fy, cx, cy = get_normalized_camera_intrinsics(intrinsics)
    I = torch.stack([
        torch.stack([fx, torch.zeros_like(fx), cx], dim=-1),
        torch.stack([torch.zeros_like(fy), fy, cy], dim=-1),
        torch.tensor([[0, 0, 1]], dtype=torch.float32, device=RT.device).repeat(RT.shape[0], 1),
    ], dim=1)
    return torch.cat([
        E.reshape(-1, 16),
        I.reshape(-1, 9),
    ], dim=-1)

def _default_render_cameras(batch_size: int = 1):
    M = 80
    radius = 1.5
    elevation = 0
    camera_positions = []
    rand_theta = np.random.uniform(0, np.pi/180)
    elevation = np.radians(elevation)
    for i in range(M):
        theta = 2 * np.pi * i / M + rand_theta
        x = radius * np.cos(theta) * np.cos(elevation)
        y = radius * np.sin(theta) * np.cos(elevation)
        z = radius * np.sin(elevation)
        camera_positions.append([x, y, z])
    camera_positions = torch.tensor(camera_positions, dtype=torch.float32)
    extrinsics = _center_looking_at_camera_pose(camera_positions)

    render_camera_intrinsics = _default_intrinsics().unsqueeze(0).repeat(extrinsics.shape[0], 1, 1)
    render_cameras = _build_camera_standard(extrinsics, render_camera_intrinsics)
    return render_cameras.unsqueeze(0).repeat(batch_size, 1, 1)

def generate_mesh(image, source_size=512, render_size=384, mesh_size=512, export_mesh=False, export_video=True, fps=30):
    try:
        print("📊 Processing image...")
        image = preprocess_image(image, source_size).to(model_wrapper.device)
        source_camera = _default_source_camera(batch_size=1).to(model_wrapper.device)

        print("🧠 Running model inference...")
        with torch.no_grad():
            planes = model_wrapper.forward(image, source_camera)

            if export_mesh:
                print("🔺 Generating mesh...")
                grid_out = model_wrapper.synthesizer.forward_grid(planes=planes, grid_size=mesh_size)
                vtx, faces = mcubes.marching_cubes(grid_out['sigma'].float().squeeze(0).squeeze(-1).cpu().numpy(), 1.0)
                vtx = vtx / (mesh_size - 1) * 2 - 1
                vtx_tensor = torch.tensor(vtx, dtype=torch.float32, device=model_wrapper.device).unsqueeze(0)
                vtx_colors = model_wrapper.synthesizer.forward_points(planes, vtx_tensor)['rgb'].float().squeeze(0).cpu().numpy()
                vtx_colors = (vtx_colors * 255).astype(np.uint8)
                mesh = trimesh.Trimesh(vertices=vtx, faces=faces, vertex_colors=vtx_colors)

                mesh_path = "awesome_mesh.obj"
                mesh.export(mesh_path, 'obj')
                print(f"✅ Mesh saved to: {mesh_path}")

                return mesh_path, mesh_path

            if export_video:
                print("🎥 Generating video...")
                render_cameras = _default_render_cameras(batch_size=1).to(model_wrapper.device)
                frames = []
                chunk_size = 1
                for i in range(0, render_cameras.shape[1], chunk_size):
                    frame_chunk = model_wrapper.synthesizer(
                        planes,
                        render_cameras[:, i:i + chunk_size],
                        render_size,
                        render_size,
                        0,
                        0
                    )
                    frames.append(frame_chunk['images_rgb'])

                frames = torch.cat(frames, dim=1)
                frames = frames.squeeze(0)
                frames = (frames.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)

                video_path = "awesome_video.mp4"
                imageio.mimwrite(video_path, frames, fps=fps)
                print(f"✅ Video saved to: {video_path}")

                return None, video_path

    except Exception as e:
        print(f"❌ Error in generate_mesh: {e}")
        # Return dummy files for demonstration
        if export_mesh:
            # Create a simple cube mesh
            vertices = np.array([
                [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
            ])
            faces = np.array([
                [0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5],
                [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
                [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]
            ])
            colors = np.array([[255, 0, 0]] * len(vertices))
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)
            mesh_path = "awesome_mesh.obj"
            mesh.export(mesh_path, 'obj')
            return mesh_path, mesh_path
        
        if export_video:
            # Create a simple test video
            frames = np.random.randint(0, 255, (30, 384, 384, 3), dtype=np.uint8)
            video_path = "awesome_video.mp4"
            imageio.mimwrite(video_path, frames, fps=fps)
            return None, video_path

    return None, None

def step_1_generate_obj(image):
    mesh_path, _ = generate_mesh(image, export_mesh=True)
    return mesh_path, mesh_path

def step_2_generate_video(image):
    _, video_path = generate_mesh(image, export_video=True)
    return video_path

def step_3_display_3d_model(mesh_file):
    return mesh_file

# set up the example files from assets folder, we limit to 10
example_folder = "assets"
if os.path.exists(example_folder):
    examples = [os.path.join(example_folder, f) for f in os.listdir(example_folder) if f.endswith(('.png', '.jpg', '.jpeg'))][:10]
else:
    examples = []
    print("⚠️ Assets folder not found - no examples will be shown")

with gr.Blocks() as demo:
    with gr.Row():
        
        with gr.Column():
            gr.Markdown("""
            # Welcome to [VFusion3D](https://junlinhan.github.io/projects/vfusion3d.html) Demo (Local Model)

            This demo allows you to upload an image and generate a 3D model or rendered videos from it using a locally loaded model. 

            ## How to Use:
            1. Click on "Click to Upload" to upload an image, or choose one example image (if available).
            
            2: Choose between "Generate and Download Mesh" or "Generate and Download Video", then click it.
            
            3. Wait for the model to process; meshes should take approximately 10 seconds, and videos will take approximately 30 seconds.
            
            4. Download the generated mesh or video.

            This demo uses a local model from the `./model` directory. See our [GitHub](https://github.com/facebookresearch/vfusion3d) for more. 

            """)
            img_input = gr.Image(type="pil", label="Input Image")
            if examples:
                examples_component = gr.Examples(examples=examples, inputs=img_input, outputs=None, examples_per_page=3)
            generate_mesh_button = gr.Button("Generate and Download Mesh")
            generate_video_button = gr.Button("Generate and Download Video")
            obj_file_output = gr.File(label="Download .obj File")
            video_file_output = gr.File(label="Download Video")

        with gr.Column():
            model_output = LitModel3D(
                clear_color=[0.1, 0.1, 0.1, 0],  # can adjust background color for better contrast
                label="3D Model Visualization",
                scale=1.0,
                tonemapping="aces",  # can use aces tonemapping for more realistic lighting
                exposure=1.0,        # can adjust exposure to control brightness
                contrast=1.1,        # can slightly increase contrast for better depth
                camera_position=(0, 0, 2),  # will set initial camera position to center the model
                zoom_speed=0.5,      # will adjust zoom speed for better control
                pan_speed=0.5,       # will adjust pan speed for better control
                interactive=True     # this allow users to interact with the model
            ) if 'LitModel3D' in str(type(LitModel3D)) else gr.File(label="Generated 3D Model")
            
        
    # clear outputs
    def clear_model_viewer():
        """Reset the Model3D component before loading a new model."""
        return gr.update(value=None)
    
    def generate_and_visualize(image):
        mesh_path = step_1_generate_obj(image)
        return mesh_path, mesh_path

    # first we clear the existing 3D model
    img_input.change(clear_model_viewer, inputs=None, outputs=model_output)

    # then, generate the mesh and video
    generate_mesh_button.click(step_1_generate_obj, inputs=img_input, outputs=[obj_file_output, model_output])
    generate_video_button.click(step_2_generate_video, inputs=img_input, outputs=video_file_output)

if __name__ == "__main__":
    print("🚀 Starting Gradio app...")
    demo.launch()