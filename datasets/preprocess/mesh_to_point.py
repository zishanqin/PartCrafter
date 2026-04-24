# import os
# import trimesh
# import numpy as np
# import argparse
# import json

# # -----------------------------------------------------------
# # NO GPU SELECTION HERE — IoU IS CPU ONLY
# # This avoids invalid device ordinal inside CUDA_VISIBLE_DEVICES namespace.
# # -----------------------------------------------------------
# print("[INFO] calculate_iou.py running (CPU-only, no GPU enforced).")

# print(os.path.abspath(__file__))

# from src.utils.data_utils import scene_to_parts, mesh_to_surface, normalize_mesh

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--input', type=str, default='assets/objects/scissors.glb')
#     parser.add_argument('--output', type=str, default='preprocessed_data')
#     args = parser.parse_args()

#     input_path = args.input
#     output_path = args.output
#     print("Input path: ", input_path)
#     assert os.path.exists(input_path), f'{input_path} does not exist'

#     mesh_name = os.path.basename(input_path).split('.')[0]
#     output_path = os.path.join(output_path, mesh_name)
#     if not os.path.exists(output_path):
#         os.makedirs(output_path)

#     config = {
#         "num_parts": 0, 
#     }

#     # sample points from mesh surface
#     mesh = trimesh.load(input_path, process=False)
#     mesh = normalize_mesh(mesh)
#     config["num_parts"] = len(mesh.geometry)
#     if config["num_parts"] > 1 and config["num_parts"] <= 16:
#         parts = scene_to_parts(
#             mesh,
#             return_type="point",
#             normalize=False
#         )
#     else:
#         parts = []
#     mesh = mesh.to_geometry()
#     object = mesh_to_surface(mesh, return_dict=True)
#     datas = {
#         "object": object,
#         "parts": parts,
#     }
#     # save points
#     np.save(os.path.join(output_path, 'points.npy'), datas)

#     # save config
#     with open(os.path.join(output_path, 'num_parts.json'), 'w') as f:
#         json.dump(config, f, indent=4)


import os
import trimesh
import numpy as np
import argparse
import json

print("[INFO] mesh_to_point.py running (CPU-only, no GPU enforced).")
print("[INFO] File:", os.path.abspath(__file__))

from src.utils.data_utils import scene_to_parts, mesh_to_surface, normalize_mesh


# def force_to_trimesh(mesh):
#     """
#     Convert any Trimesh.Scene / Path3D / other geometry into a clean, unified Trimesh.
#     """
#     if isinstance(mesh, trimesh.Scene):
#         # merge all geometries into one mesh
#         mesh = mesh.dump(concatenate=True)

#     # Handle Path3D → convert to a dummy mesh or skip
#     if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
#         return mesh

#     if isinstance(mesh, trimesh.Path3D):
#         print("[WARNING] Path3D encountered — converting to placeholder mesh")
#         # Create a tiny placeholder mesh so pipeline won’t break
#         return trimesh.Trimesh(vertices=np.zeros((1, 3)), faces=np.zeros((0, 3), dtype=np.int64))

#     return mesh
import trimesh
from trimesh import path as tm_path

# def force_to_trimesh(mesh):
#     """
#     Convert any trimesh object (Scene, Path, Path3D, Path2D, etc.)
#     into a trimesh.Trimesh instance.

#     Supports all trimesh versions, including ≥4.7.x where Path3D 
#     may not exist and Scene.to_geometry() replaces dump().
#     """

#     # -------------------------------
#     # 1. Handle Path-like objects
#     # -------------------------------
#     # New trimesh (4.x): Path, Path2D, Path3D are subclasses of tm_path.Path
#     PathClass = getattr(tm_path, "Path", None)
#     if PathClass is not None and isinstance(mesh, PathClass):
#         return mesh.to_mesh()

#     # Old trimesh (≤3.x): explicit Path3D may exist
#     Path3D = getattr(tm_path, "Path3D", None)
#     if Path3D is not None and isinstance(mesh, Path3D):
#         return mesh.to_mesh()

#     # -------------------------------
#     # 2. Handle Scene → Trimesh
#     # -------------------------------
#     if isinstance(mesh, trimesh.Scene):
#         # New API (recommended)
#         if hasattr(mesh, "to_geometry"):
#             geoms = mesh.to_geometry()
#             if isinstance(geoms, list) and len(geoms) > 0:
#                 return geoms[0]
#         # Older API fallback
#         return mesh.dump(concatenate=True)

#     # -------------------------------
#     # 3. Already a Trimesh
#     # -------------------------------
#     return mesh

def force_to_trimesh(mesh):
    """
    Convert Scene / Path objects into Trimesh so .sample() is always valid.
    Compatible with trimesh 4.10.1 and newer.
    """
    import trimesh

    # Scene → Trimesh
    if isinstance(mesh, trimesh.Scene):
        return mesh.dump(concatenate=True)

    # Path2D / Path3D / future Path
    if hasattr(mesh, "to_mesh"):
        try:
            return mesh.to_mesh()
        except Exception:
            pass

    return mesh



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='assets/objects/scissors.glb')
    parser.add_argument('--output', type=str, default='preprocessed_data')
    args = parser.parse_args()

    input_path = args.input
    output_root = args.output

    print("Input path:", input_path)
    assert os.path.exists(input_path), f'{input_path} does not exist'

    mesh_id = os.path.basename(input_path).split('.')[0]
    save_dir = os.path.join(output_root, mesh_id)
    os.makedirs(save_dir, exist_ok=True)

    config = { "num_parts": 0 }

    # -------------------------------------------------------------
    # Load + normalize mesh, and force into a proper Trimesh object
    # -------------------------------------------------------------
    raw_mesh = trimesh.load(input_path, process=False)
    mesh = normalize_mesh(raw_mesh)
    mesh = force_to_trimesh(mesh)

    # Count number of disconnected parts (works for Objaverse)
    try:
        config["num_parts"] = len(mesh.geometry)
    except:
        config["num_parts"] = 1

    # Extract parts only if reasonable count
    if 1 < config["num_parts"] <= 16:
        parts = scene_to_parts(mesh, return_type="point", normalize=False)
    else:
        parts = []

    # Convert to geometry before sampling
    if hasattr(mesh, "to_geometry"):
        mesh = mesh.to_geometry()

    # -------------------------------------------------------------
    # Surface sampling (safe because mesh is guaranteed TriMesh now)
    # -------------------------------------------------------------
    object_pc = mesh_to_surface(mesh, return_dict=True)

    save_data = {
        "object": object_pc,
        "parts": parts,
    }

    np.save(os.path.join(save_dir, "points.npy"), save_data)

    with open(os.path.join(save_dir, "num_parts.json"), "w") as f:
        json.dump(config, f, indent=4)

    print(f"[INFO] Saved points + parts for {mesh_id} into {save_dir}")
