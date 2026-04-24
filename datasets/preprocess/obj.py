import os
import json
import argparse
import time
from glob import glob
from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        type=str,
        default='/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/glbs'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/preprocessed'
    )
    args = parser.parse_args()

    input_root = args.input
    output_root = args.output

    assert os.path.exists(input_root), f'{input_root} does not exist'
    os.makedirs(output_root, exist_ok=True)

    # -------------------------------------------------
    # Project root for PYTHONPATH (CRITICAL FIX)
    # -------------------------------------------------
    PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter"
    PYTHON = f"PYTHONPATH={PROJECT_ROOT} python"

    # -------------------------------------------------
    # 1. Find all GLBs recursively
    # -------------------------------------------------
    glb_files = sorted(glob(os.path.join(input_root, '**', '*.glb'), recursive=True), reverse=True)
    # n = len(glb_files)
    # q = n // 4

    # first_quarter  = glb_files[0 : q]
    # second_quarter = glb_files[q : 2*q]
    # third_quarter  = glb_files[2*q : 3*q]
    # fourth_quarter = glb_files[3*q : n]

    # glb_files = third_quarter
    print(f'Found {len(glb_files)} GLB files')

    # -------------------------------------------------
    # 2. Preprocess each GLB
    # -------------------------------------------------
    for mesh_path in tqdm(glb_files, desc='Preprocessing GLBs'):
        rel_path = os.path.relpath(mesh_path, input_root)
        rel_dir = os.path.dirname(rel_path)           # e.g. 000-000
        mesh_name = os.path.basename(mesh_path)
        obj_id = mesh_name.replace('.glb', '')

        # ✅ CONSISTENT output layout
        export_mesh_folder = os.path.join(output_root)
        os.makedirs(export_mesh_folder, exist_ok=True)

        # # 1. Sample points
        # os.system(
        #     f"{PYTHON} datasets/preprocess/mesh_to_point.py "
        #     f"--input {mesh_path} --output {export_mesh_folder}"
        # )

        # # 2. Render images
        
        export_rendering_path = os.path.join(export_mesh_folder, obj_id, 'rendering.png')
        if not os.path.exists(export_rendering_path):
            print("Rendering mesh:", mesh_path, "into", export_rendering_path)
            os.system(
                f"{PYTHON} datasets/preprocess/render.py "
                f"--input {mesh_path} --output {export_mesh_folder}"
            )

        # 3. Remove background
        export_rendering_path = os.path.join(export_mesh_folder, obj_id, 'rendering.png')

        print(export_rendering_path)
        if os.path.exists(export_rendering_path) and not os.path.exists(os.path.join(export_mesh_folder, obj_id, 'rendering_rmbg.png')):
            print("processing existing rendering:", export_rendering_path)
            os.system(
                f"{PYTHON} datasets/preprocess/rmbg.py "
                f"--input {export_rendering_path} --output {export_mesh_folder}"
            )
        else:
            print("Rendering missing rendering:", export_rendering_path)
            # 2. Render images
            os.system(
                f"{PYTHON} datasets/preprocess/render.py "
                f"--input {mesh_path} --output {export_mesh_folder}"
            )

        # # 4. Calculate IoU
        if os.path.exists(os.path.join(export_mesh_folder, obj_id, 'iou.json')):
            print("Skipping existing IoU:", os.path.join(export_mesh_folder, obj_id, 'iou.json'))
            continue
        else:
            # print("Calculating IoU for:", mesh_path)
            os.system(
                f"{PYTHON} datasets/preprocess/calculate_iou.py "
                f"--input {mesh_path} --output {export_mesh_folder}"
            )

        time.sleep(0.2)

    # -------------------------------------------------
    # 3. Generate object_part_configs.json
    # -------------------------------------------------
    configs = []

    for mesh_path in tqdm(glb_files, desc='Generating configs'):
        rel_path = os.path.relpath(mesh_path, input_root)
        rel_dir = os.path.dirname(rel_path)
        mesh_name = os.path.basename(mesh_path)
        obj_id = mesh_name.replace('.glb', '')

        mesh_out_dir = os.path.join(output_root, rel_dir, obj_id)

        num_parts_path = os.path.join(mesh_out_dir, 'num_parts.json')
        surface_path = os.path.join(mesh_out_dir, 'points.npy')
        image_path = os.path.join(mesh_out_dir, 'rendering_rmbg.png')
        iou_path = os.path.join(mesh_out_dir, 'iou.json')

        config = {
            "dataset": "objaverse",
            "file": mesh_name,
            "num_parts": 0,
            "valid": False,
            "mesh_path": mesh_path,
            "surface_path": None,
            "image_path": None,
            "iou_mean": 0.0,
            "iou_max": 0.0
        }

        try:
            config["num_parts"] = json.load(open(num_parts_path))["num_parts"]

            if os.path.exists(iou_path):
                iou_config = json.load(open(iou_path))
                config["iou_mean"] = iou_config.get("iou_mean", 0.0)
                config["iou_max"] = iou_config.get("iou_max", 0.0)

            assert os.path.exists(surface_path)
            assert os.path.exists(image_path)

            config["surface_path"] = surface_path
            config["image_path"] = image_path
            config["valid"] = True

            configs.append(config)

        except Exception:
            continue

    # -------------------------------------------------
    # 4. Save configs
    # -------------------------------------------------
    configs_path = os.path.join(output_root, 'object_part_configs.json')
    with open(configs_path, 'w') as f:
        json.dump(configs, f, indent=4)

    print(f"Saved {len(configs)} valid configs to {configs_path}")
