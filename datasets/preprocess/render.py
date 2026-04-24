# # import os
# # # os.environ["PYOPENGL_PLATFORM"] = "osmesa"
# # import trimesh
# # import numpy as np
# # import argparse
# # import json

# # # -----------------------------------------------------------
# # # NO GPU SELECTION HERE — IoU IS CPU ONLY
# # # This avoids invalid device ordinal inside CUDA_VISIBLE_DEVICES namespace.
# # # -----------------------------------------------------------
# # print("[INFO] calculate_iou.py running (CPU-only, no GPU enforced).")

# # from src.utils.data_utils import normalize_mesh
# # from src.utils.render_utils import render_single_view, render_single_view_software

# # RADIUS = 4
# # IMAGE_SIZE = (2048, 2048)
# # LIGHT_INTENSITY = 2.5
# # NUM_ENV_LIGHTS = 36

# # if __name__ == '__main__':
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--input', type=str, default='assets/objects/scissors.glb')
# #     parser.add_argument('--output', type=str, default='preprocessed_data')
# #     args = parser.parse_args()

# #     input_path = args.input
# #     output_path = args.output

# #     assert os.path.exists(input_path), f'{input_path} does not exist'

# #     mesh_name = os.path.basename(input_path).split('.')[0]
# #     output_path = os.path.join(output_path, mesh_name)
# #     if not os.path.exists(output_path):
# #         os.makedirs(output_path)

# #     mesh = normalize_mesh(trimesh.load(input_path, process=False))
# #     mesh = mesh.to_geometry()
# #     print(f'Loaded mesh from {input_path}, #vertices: {len(mesh.vertices)}, #faces: {len(mesh.faces)}')
# #     image = render_single_view(
# #     # image = render_single_view_software(
# #         mesh,
# #         radius=RADIUS,
# #         image_size=IMAGE_SIZE,
# #         light_intensity=LIGHT_INTENSITY,
# #         num_env_lights=NUM_ENV_LIGHTS,
# #         return_type='pil'
# #     )
# #     print(f'Rendered single view image with size: {image.size}')
# #     image.save(os.path.join(output_path, f'rendering.png'))

# import os
# import argparse
# import trimesh
# import numpy as np
# from src.utils.data_utils import normalize_mesh
# p3d = True
# try:
#     from src.utils.render_utils import render_single_view, render_single_view_t3d
# except ImportError:
#     from src.utils.render_utils import render_single_view
#     p3d = False

# # -----------------------------------------------------------
# # GPU SELECTION — REQUIRED FOR RENDERING (EGL)
# # -----------------------------------------------------------
# gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
# try:
#     gpu = int(gpu_env.split(",")[0])
# except:
#     gpu = 0

# os.environ["EGL_DEVICE_ID"] = str(gpu)
# os.environ["PYOPENGL_PLATFORM"] = "egl"
# os.environ["TRIMESH_NO_BLENDER"] = "1"

# print(f"[GPU SELECT] render.py using GPU {gpu} via EGL")

# # -----------------------------------------------------------
# # Constants
# # -----------------------------------------------------------
# RADIUS = 4
# IMAGE_SIZE = (2048, 2048)
# LIGHT_INTENSITY = 2.5
# NUM_ENV_LIGHTS = 36


# def force_to_trimesh(mesh):
#     """
#     Convert Trimesh.Scene / Path3D into a clean Trimesh.
#     Required for Objaverse objects that are often Path3D.
#     """
#     if isinstance(mesh, trimesh.Scene):
#         return mesh.dump(concatenate=True)

#     if isinstance(mesh, trimesh.Path3D):
#         print("[WARNING] Path3D encountered — converting to placeholder mesh.")
#         return trimesh.Trimesh(vertices=np.zeros((1, 3)),
#                                faces=np.zeros((0, 3), dtype=np.int64))

#     if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
#         return mesh

#     return trimesh.Trimesh(vertices=np.zeros((1, 3)),
#                            faces=np.zeros((0, 3), dtype=np.int64))


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", type=str)
#     parser.add_argument("--output", type=str)
#     args = parser.parse_args()

#     input_path = args.input
#     out_root = args.output

#     assert os.path.exists(input_path), f"{input_path} does not exist"

#     mesh_id = os.path.basename(input_path).split(".")[0]
#     save_dir = os.path.join(out_root, mesh_id)
#     os.makedirs(save_dir, exist_ok=True)

#     # -----------------------------------------------------------
#     # Load mesh safely
#     # -----------------------------------------------------------
#     raw = trimesh.load(input_path, process=False)
#     mesh = normalize_mesh(raw)
#     mesh = force_to_trimesh(mesh)

#     print(f"[INFO] Loaded mesh {mesh_id}")
#     print(f"       vertices={len(mesh.vertices)}, faces={len(mesh.faces)}")

#     # -----------------------------------------------------------
#     # Use EGL renderer
#     # -----------------------------------------------------------
#     if p3d:
#         img = render_single_view_t3d(
#             mesh,
#             radius=RADIUS,
#             image_size=IMAGE_SIZE,
#             light_intensity=LIGHT_INTENSITY,
#             num_env_lights=NUM_ENV_LIGHTS,
#             return_type="pil",
#         )
#     else:
#         img = render_single_view(
#             mesh,
#             radius=RADIUS,
#             image_size=IMAGE_SIZE,
#             light_intensity=LIGHT_INTENSITY,
#             num_env_lights=NUM_ENV_LIGHTS,
#             return_type="pil",
#         )

#     save_path = os.path.join(save_dir, "rendering.png")
#     img.save(save_path)
#     print(f"[INFO] Saved rendering: {save_path}")


import os


# ========= FORCE CPU OFFSCREEN OPENGL =========
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ.pop("DISPLAY", None)

import trimesh
import numpy as np
import argparse
import json

from src.utils.data_utils import normalize_mesh
from src.utils.render_utils import render_single_view

RADIUS = 4
IMAGE_SIZE = (2048, 2048)
LIGHT_INTENSITY = 2.5
NUM_ENV_LIGHTS = 36

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='assets/objects/scissors.glb')
    parser.add_argument('--output', type=str, default='preprocessed_data')
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output

    assert os.path.exists(input_path), f'{input_path} does not exist'

    mesh_name = os.path.basename(input_path).split('.')[0]
    output_path = os.path.join(output_path, mesh_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)


    loaded = trimesh.load(input_path, process=False)

    if isinstance(loaded, trimesh.Scene):
        geometries = [
            g for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh)
        ]
        if len(geometries) == 0:
            raise ValueError("Scene contains no Trimesh geometry")
        mesh = trimesh.util.concatenate(geometries)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported mesh type: {type(loaded)}")


    mesh = normalize_mesh(mesh)
    # mesh = mesh.to_geometry()
    image = render_single_view(
        mesh,
        radius=RADIUS,
        image_size=IMAGE_SIZE,
        light_intensity=LIGHT_INTENSITY,
        num_env_lights=NUM_ENV_LIGHTS,
        return_type='pil'
    )
    image.save(os.path.join(output_path, f'rendering.png'))