# # import os
# # import json
# # import argparse
# # import time
# # from tqdm import tqdm

# # if __name__ == '__main__':
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--input', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet')
# #     parser.add_argument('--output', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet')
# #     args = parser.parse_args()

# #     input_path = args.input
# #     output_path = args.output

# #     assert os.path.exists(input_path), f'{input_path} does not exist'

# #     if not os.path.exists(output_path):
# #         os.makedirs(output_path)
   
# #     os.environ['PYTHONPATH'] = '/scratch3/qin017/codebase/2025/PartCrafter'
# #     # os.environ['PYOPENGL_PLATFORM'] = 'glx'
# #     # os.environ['PYOPENGL_PLATFORM'] = 'egl'          # force headless OpenGL
# #     # os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'            # avoid trying to use GPU drivers

# #     # for mesh_name in tqdm(os.listdir(input_path)):
# #     for root, dirs, files in os.walk(input_path):
# #         for mesh_name in files:
# #             if not mesh_name.lower().endswith('.glb'):
# #                 print(f"Skipped {mesh_name}!")
# #                 continue
# #             mesh_path = os.path.join(root, mesh_name)
# #             # 1. Sample points from mesh surface
# #             os.system(f"python3 datasets/preprocess/mesh_to_point.py --input {mesh_path} --output {output_path}")
# #             # 2. Render images
# #             os.system(f"python3 datasets/preprocess/render.py --input {mesh_path} --output {output_path}")
# #             # 3. Remove background for rendered images and resize to 90%
# #             export_mesh_folder = os.path.join(output_path, mesh_name.replace('.glb', ''))
# #             export_rendering_path = os.path.join(export_mesh_folder, 'rendering.png')
# #             os.system(f"python3 datasets/preprocess/rmbg.py --input {export_rendering_path} --output {output_path}")
# #             # 4. (Optional) Calculate IoU
# #             os.system(f"python3 datasets/preprocess/calculate_iou.py --input {mesh_path} --output {output_path}")
# #             time.sleep(1)
    
# #     # generate configs
# #     configs = []
# #     for mesh_name in tqdm(os.listdir(input_path)):
# #         mesh_path = os.path.join(output_path, mesh_name.replace('.glb', ''))
# #         num_parts_path = os.path.join(mesh_path, 'num_parts.json')
# #         surface_path = os.path.join(mesh_path, 'points.npy')
# #         image_path = os.path.join(mesh_path, 'rendering_rmbg.png')
# #         iou_path = os.path.join(mesh_path, 'iou.json')
# #         config = {
# #             "file": mesh_name,
# #             "num_parts": 0,
# #             "valid": False,
# #             "mesh_path": os.path.join(input_path, mesh_name),
# #             "surface_path": None,
# #             "image_path": None,
# #             "iou_mean": 0.0,
# #             "iou_max": 0.0
# #         }
# #         try:
# #             config["num_parts"] = json.load(open(num_parts_path))['num_parts']
# #             iou_config = json.load(open(iou_path))
# #             config['iou_mean'] = iou_config['iou_mean']
# #             config['iou_max'] = iou_config['iou_max']
# #             assert os.path.exists(surface_path)
# #             config['surface_path'] = surface_path
# #             assert os.path.exists(image_path)
# #             config['image_path'] = image_path
# #             config['valid'] = True
# #             configs.append(config)
# #         except:
# #             continue
    
# #     configs_path = os.path.join(output_path, 'object_part_configs.json')
# #     json.dump(configs, open(configs_path, 'w'), indent=4)

# import os
# os.environ['PYTHONPATH'] = '/scratch3/qin017/codebase/2025/PartCrafter'
# # os.environ["TRIMESH_NO_BLENDER"] = "1"
# os.environ["PYOPENGL_PLATFORM"] = "osmesa"

# import json
# import argparse
# import time
# from tqdm import tqdm

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--input', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet')
#     parser.add_argument('--output', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet')
#     parser.add_argument('--dataset', type=str, default='shapenet', choices=['abo', 'shapenet', 'objaverse', '3D-Front'])
#     args = parser.parse_args()

#     input_path = args.input
#     output_path = args.output
#     dataset = args.dataset

#     assert os.path.exists(input_path), f'{input_path} does not exist'

#     if not os.path.exists(output_path):
#         os.makedirs(output_path)

#     glb_files = []
#     for root, _, files in os.walk(input_path):
#         for f in files:
#             if f.endswith(".glb"):
#                 mesh_name_parts = root[-1].replace('.glb', '')
#                 if os.path.exists(os.path.join(root, f"rendering.png")):
#                     continue
#                 glb_files.append(os.path.join(root, f))

#     print(f"Found {len(glb_files)} GLB files in {input_path}")

#     for mesh_name in tqdm(glb_files, desc="Processing .glb files"):
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
#         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
#         mesh_path = os.path.join(input_path, mesh_name)
#         # Skip if rendering already exists
#         if os.path.exists(export_rendering_path):
#             continue
#         # 1. Sample points from mesh surface
#         try:
#             os.system(f"python datasets/preprocess/mesh_to_point.py --input {mesh_path} --output {output_path}")
#             # 2. Render images
#             os.system(f"python datasets/preprocess/render.py --input {mesh_path} --output {output_path}")
#             exit()
#         except Exception as e:
#             print(f"Failed to process {mesh_name}: {e}")
#             print(e)
#             # exit()
#     # exit()
#     time.sleep(1)
#     for mesh_name in tqdm(glb_files, desc="Processing .glb files"):    
#         # 3. Remove background for rendered images and resize to 90%
#         # export_mesh_folder = os.path.join(output_path, mesh_name.replace('.glb', ''))
#         # export_rendering_path = os.path.join(export_mesh_folder, 'rendering.png')
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
#         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
#         iou_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/iou.json"
#         if os.path.exists(iou_path):
#             continue
#         os.system(f"python datasets/preprocess/rmbg.py --input {export_rendering_path} --output {output_path}")
#         # # 4. (Optional) Calculate IoU
#         os.system(f"python datasets/preprocess/calculate_iou.py --input {mesh_path} --output {output_path}")

#     # generate configs
#     configs = []
#     for mesh_name in tqdm(glb_files, desc="Generating configs..."):
#         mesh_path = os.path.join(output_path, mesh_name.replace('.glb', ''))
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
#         export_rendering_folder = f"preprocessed_data/{dataset}/{mesh_name_parts}"
#         num_parts_path = os.path.join(export_rendering_folder, 'num_parts.json')
#         surface_path = os.path.join(export_rendering_folder, 'points.npy')
#         image_path = os.path.join(export_rendering_folder, 'rendering_rmbg.png')
#         iou_path = os.path.join(export_rendering_folder, 'iou.json')
#         config = {
#             "file": mesh_name,
#             "num_parts": 0,
#             "valid": False,
#             "mesh_path": os.path.join(input_path, mesh_name),
#             "surface_path": None,
#             "image_path": None,
#             "iou_mean": 0.0,
#             "iou_max": 0.0
#         }
#         try:
#             config["num_parts"] = json.load(open(num_parts_path))['num_parts']
#             iou_config = json.load(open(iou_path))
#             config['iou_mean'] = iou_config['iou_mean']
#             config['iou_max'] = iou_config['iou_max']
#             assert os.path.exists(surface_path)
#             config['surface_path'] = surface_path
#             assert os.path.exists(image_path)
#             config['image_path'] = image_path
#             config['valid'] = True
#             configs.append(config)
#         except:
#             continue
    
#     configs_path = os.path.join(output_path, 'object_part_configs.json')
#     json.dump(configs, open(configs_path, 'w'), indent=4)



# # import os
# # import json
# # import argparse
# # import time
# # from tqdm import tqdm
# # import trimesh
# # from huggingface_hub import hf_hub_download, list_repo_files
# # from tqdm import trange

# # # -------------------------------------------------------
# # # Helper: Redownload a single GLB from HuggingFace if broken
# # # -------------------------------------------------------
# # def redownload_glb(glb_name, output_dir, token=None):
# #     repo_id = "ShapeNet/shapenetcore-glb"
# #     repo_type = "dataset"
# #     try:
# #         # Find all .glb files
# #         files = list_repo_files(repo_id, repo_type=repo_type, token=token)
# #         matches = [f for f in files if f.lower().endswith(glb_name.lower())]
# #         if not matches:
# #             print(f"[WARNING] {glb_name} not found in HuggingFace repo.")
# #             return False
# #         hf_hub_download(
# #             repo_id=repo_id,
# #             filename=matches[0],
# #             local_dir=output_dir,
# #             local_dir_use_symlinks=False,
# #             repo_type=repo_type,
# #             token=token
# #         )
# #         print(f"[INFO] Successfully re-downloaded {glb_name}")
# #         return True
# #     except Exception as e:
# #         print(f"[ERROR] Failed to re-download {glb_name}: {e}")
# #         return False

    


# # if __name__ == '__main__':
# #     os.environ["TRIMESH_NO_BLENDER"] = "1"

# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--input', type=str, default='assets/objects')
# #     parser.add_argument('--output', type=str, default='preprocessed_data')
# #     parser.add_argument('--dataset', type=str, default='shapenet', choices=['abo', 'shapenet', 'objaverse', '3D-Front'])
# #     parser.add_argument('--hf_token', type=str, default=os.environ.get('HF_TOKEN', ''), help='HuggingFace API token')
# #     args = parser.parse_args()

# #     input_path = args.input
# #     output_path = args.output
# #     dataset = args.dataset
# #     hf_token = args.hf_token

# #     assert os.path.exists(input_path), f'{input_path} does not exist'

# #     if not os.path.exists(output_path):
# #         os.makedirs(output_path)

# #     # Collect all GLB files
# #     glb_files = []
# #     for root, _, files in os.walk(input_path):
# #         for f in files:
# #             if f.endswith(".glb"):
# #                 glb_files.append(os.path.join(root, f))

# #     base_dir = "/data/qzs/code/PartCrafter/preprocessed_data/shapenet"
# #     folders_with_rendering = []

# #     for root, dirs, files in os.walk(base_dir):
# #         if "rendering.png" in files:
# #             folders_with_rendering.append(root)

# #     print(f"Total folders found: {len(folders_with_rendering)}")

# #     failed_files = []
# #     processed_files = []

# #     # -------------------- STEP 1: mesh_to_point + render --------------------
# #     for mesh_name in tqdm(glb_files, desc="Processing .glb files"):
# #         mesh_name_parts = mesh_name.split('/')
# #         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
# #         mesh_name_category = mesh_name.split('/')[-2]

# #         if mesh_name_parts in folders_with_rendering:
# #             # print(f"Skipping {mesh_name_parts} as rendering already exists.")
# #             continue
# #         print("!!!Processing:", mesh_name_parts)
# #         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
# #         mesh_folder = os.path.join(input_path, mesh_name_category)
# #         mesh_path = os.path.join(mesh_folder, mesh_name.split('/')[-1])

# #         # # Validate GLB file before processing
# #         # try:
# #         #     trimesh.load(mesh_path, process=False)
# #         # except Exception:
# #         #     glb_filename = os.path.basename(mesh_name)
# #         #     new_path = redownload_glb(glb_filename, mesh_folder, token=hf_token)
# #         #     if new_path:
# #         #         mesh_path = new_path
# #         #         try:
# #         #             trimesh.load(mesh_path, process=False)
# #         #         except Exception:
# #         #             failed_files.append(mesh_name)
# #         #             continue
# #         #     else:
# #         #         failed_files.append(mesh_name)
# #         #         continue

# #         processed_files.append(mesh_name)
# #         os.system(f"python datasets/preprocess/mesh_to_point.py --input {mesh_path} --output {output_path}")
# #         os.system(f"python datasets/preprocess/render.py --input {mesh_path} --output {output_path}")

# #         # Show failed count progress bar
# #         tqdm.write(f"Failed: {len(failed_files)}/{len(processed_files)}")

# #     # -------------------- STEP 2: rmbg + IoU --------------------
# #     time.sleep(1)
# #     for mesh_name in tqdm(glb_files, desc="Post-processing .glb files"):
# #         mesh_name_parts = mesh_name.split('/')
# #         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')

# #         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
# #         iou_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/iou.json"

# #         if os.path.exists(iou_path):
# #             continue

# #         os.system(f"python datasets/preprocess/rmbg.py --input {export_rendering_path} --output {output_path}")
# #         os.system(f"python datasets/preprocess/calculate_iou.py --input {mesh_name} --output {output_path}")

# #     # -------------------- STEP 3: generate configs --------------------
# #     configs = []
# #     for mesh_name in tqdm(glb_files, desc="Generating configs..."):
# #         mesh_path = os.path.join(output_path, mesh_name.replace('.glb', ''))
# #         mesh_name_parts = mesh_name.split('/')
# #         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')

# #         export_rendering_folder = f"preprocessed_data/{dataset}/{mesh_name_parts}"
# #         num_parts_path = os.path.join(export_rendering_folder, 'num_parts.json')
# #         surface_path = os.path.join(export_rendering_folder, 'points.npy')
# #         image_path = os.path.join(export_rendering_folder, 'rendering_rmbg.png')
# #         iou_path = os.path.join(export_rendering_folder, 'iou.json')

# #         config = {
# #             "file": mesh_name,
# #             "num_parts": 0,
# #             "valid": False,
# #             "mesh_path": os.path.join(input_path, mesh_name),
# #             "surface_path": None,
# #             "image_path": None,
# #             "iou_mean": 0.0,
# #             "iou_max": 0.0
# #         }

# #         try:
# #             config["num_parts"] = json.load(open(num_parts_path))['num_parts']
# #             iou_config = json.load(open(iou_path))
# #             config['iou_mean'] = iou_config['iou_mean']
# #             config['iou_max'] = iou_config['iou_max']
# #             assert os.path.exists(surface_path)
# #             config['surface_path'] = surface_path
# #             assert os.path.exists(image_path)
# #             config['image_path'] = image_path
# #             config['valid'] = True
# #             configs.append(config)
# #         except:
# #             continue

# #     # Show final failed count progress bar
# #     for i in trange(len(failed_files), desc="Failed mesh files", leave=True):
# #         pass

# #     configs_path = os.path.join(output_path, 'object_part_configs.json')
# #     json.dump(configs, open(configs_path, 'w'), indent=4)

# #     # -------------------- STEP 4: log failed files --------------------
# #     if failed_files:
# #         failed_log = os.path.join(output_path, "failed_files.txt")
# #         with open(failed_log, "w") as f:
# #             for item in failed_files:
# #                 f.write(item + "\n")
# #         print(f"[INFO] {len(failed_files)} files failed and logged to {failed_log}")
# #     else:
# #         print("[INFO] All .glb files processed successfully!")

import os
os.environ['PYTHONPATH'] = '/scratch3/qin017/codebase/2025/PartCrafter'
# os.environ["TRIMESH_NO_BLENDER"] = "1"
# os.environ["PYOPENGL_PLATFORM"] = "egl"

import json
import argparse
import time
from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet')
    parser.add_argument('--output', type=str, default='/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet')
    parser.add_argument('--dataset', type=str, default='shapenet', choices=['abo', 'shapenet', 'objaverse', '3D-Front'])
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output
    dataset = args.dataset

    assert os.path.exists(input_path), f'{input_path} does not exist'

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    glb_files = []
    for root, _, files in os.walk(input_path):
        for f in files:
            if f.endswith(".glb"):
                mesh_name_parts = root[-1].replace('.glb', '')
                if os.path.exists(os.path.join(root, f"rendering.png")):
                    continue
                glb_files.append(os.path.join(root, f))

    print(f"Found {len(glb_files)} GLB files in {input_path}")

    for mesh_name in tqdm(glb_files, desc="Processing .glb files"):
        mesh_name_parts = mesh_name.split('/')
        mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
        export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
        mesh_path = os.path.join(input_path, mesh_name)
        # Skip if rendering already exists
        if os.path.exists(export_rendering_path):
            continue
        # 1. Sample points from mesh surface
        try:
            os.system(f"python datasets/preprocess/mesh_to_point.py --input {mesh_path} --output {output_path}")
            # 2. Render images
            os.system(f"python datasets/preprocess/render.py --input {mesh_path} --output {output_path}")
            # exit()
        except Exception as e:
            print(f"Failed to process {mesh_name}: {e}")
            print(e)
            # exit()
    # exit()
    time.sleep(1)
    for mesh_name in tqdm(glb_files, desc="Processing .glb files"):    
        # 3. Remove background for rendered images and resize to 90%
        # export_mesh_folder = os.path.join(output_path, mesh_name.replace('.glb', ''))
        # export_rendering_path = os.path.join(export_mesh_folder, 'rendering.png')
        mesh_name_parts = mesh_name.split('/')
        mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
        export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
        iou_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/iou.json"
        if os.path.exists(iou_path):
            continue
        os.system(f"python datasets/preprocess/rmbg.py --input {export_rendering_path} --output {output_path}")
        # # 4. (Optional) Calculate IoU
        os.system(f"python datasets/preprocess/calculate_iou.py --input {mesh_path} --output {output_path}")

    # generate configs
    configs = []
    for mesh_name in tqdm(glb_files, desc="Generating configs..."):
        mesh_path = os.path.join(output_path, mesh_name.replace('.glb', ''))
        mesh_name_parts = mesh_name.split('/')
        mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
        export_rendering_folder = f"preprocessed_data/{dataset}/{mesh_name_parts}"
        num_parts_path = os.path.join(export_rendering_folder, 'num_parts.json')
        surface_path = os.path.join(export_rendering_folder, 'points.npy')
        image_path = os.path.join(export_rendering_folder, 'rendering_rmbg.png')
        iou_path = os.path.join(export_rendering_folder, 'iou.json')
        config = {
            "file": mesh_name,
            "num_parts": 0,
            "valid": False,
            "mesh_path": os.path.join(input_path, mesh_name),
            "surface_path": None,
            "image_path": None,
            "iou_mean": 0.0,
            "iou_max": 0.0
        }
        try:
            config["num_parts"] = json.load(open(num_parts_path))['num_parts']
            iou_config = json.load(open(iou_path))
            config['iou_mean'] = iou_config['iou_mean']
            config['iou_max'] = iou_config['iou_max']
            assert os.path.exists(surface_path)
            config['surface_path'] = surface_path
            assert os.path.exists(image_path)
            config['image_path'] = image_path
            config['valid'] = True
            configs.append(config)
        except:
            continue
    
    configs_path = os.path.join(output_path, 'object_part_configs.json')
    json.dump(configs, open(configs_path, 'w'), indent=4)



# import os
# import json
# import argparse
# import time
# from tqdm import tqdm
# import trimesh
# from huggingface_hub import hf_hub_download, list_repo_files
# from tqdm import trange

# # -------------------------------------------------------
# # Helper: Redownload a single GLB from HuggingFace if broken
# # -------------------------------------------------------
# def redownload_glb(glb_name, output_dir, token=None):
#     repo_id = "ShapeNet/shapenetcore-glb"
#     repo_type = "dataset"
#     try:
#         # Find all .glb files
#         files = list_repo_files(repo_id, repo_type=repo_type, token=token)
#         matches = [f for f in files if f.lower().endswith(glb_name.lower())]
#         if not matches:
#             print(f"[WARNING] {glb_name} not found in HuggingFace repo.")
#             return False
#         hf_hub_download(
#             repo_id=repo_id,
#             filename=matches[0],
#             local_dir=output_dir,
#             local_dir_use_symlinks=False,
#             repo_type=repo_type,
#             token=token
#         )
#         print(f"[INFO] Successfully re-downloaded {glb_name}")
#         return True
#     except Exception as e:
#         print(f"[ERROR] Failed to re-download {glb_name}: {e}")
#         return False

    


# if __name__ == '__main__':
#     os.environ["TRIMESH_NO_BLENDER"] = "1"

#     parser = argparse.ArgumentParser()
#     parser.add_argument('--input', type=str, default='assets/objects')
#     parser.add_argument('--output', type=str, default='preprocessed_data')
#     parser.add_argument('--dataset', type=str, default='shapenet', choices=['abo', 'shapenet', 'objaverse', '3D-Front'])
#     parser.add_argument('--hf_token', type=str, default=os.environ.get('HF_TOKEN', ''), help='HuggingFace API token')
#     args = parser.parse_args()

#     input_path = args.input
#     output_path = args.output
#     dataset = args.dataset
#     hf_token = args.hf_token

#     assert os.path.exists(input_path), f'{input_path} does not exist'

#     if not os.path.exists(output_path):
#         os.makedirs(output_path)

#     # Collect all GLB files
#     glb_files = []
#     for root, _, files in os.walk(input_path):
#         for f in files:
#             if f.endswith(".glb"):
#                 glb_files.append(os.path.join(root, f))

#     base_dir = "/data/qzs/code/PartCrafter/preprocessed_data/shapenet"
#     folders_with_rendering = []

#     for root, dirs, files in os.walk(base_dir):
#         if "rendering.png" in files:
#             folders_with_rendering.append(root)

#     print(f"Total folders found: {len(folders_with_rendering)}")

#     failed_files = []
#     processed_files = []

#     # -------------------- STEP 1: mesh_to_point + render --------------------
#     for mesh_name in tqdm(glb_files, desc="Processing .glb files"):
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')
#         mesh_name_category = mesh_name.split('/')[-2]

#         if mesh_name_parts in folders_with_rendering:
#             # print(f"Skipping {mesh_name_parts} as rendering already exists.")
#             continue
#         print("!!!Processing:", mesh_name_parts)
#         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
#         mesh_folder = os.path.join(input_path, mesh_name_category)
#         mesh_path = os.path.join(mesh_folder, mesh_name.split('/')[-1])

#         # # Validate GLB file before processing
#         # try:
#         #     trimesh.load(mesh_path, process=False)
#         # except Exception:
#         #     glb_filename = os.path.basename(mesh_name)
#         #     new_path = redownload_glb(glb_filename, mesh_folder, token=hf_token)
#         #     if new_path:
#         #         mesh_path = new_path
#         #         try:
#         #             trimesh.load(mesh_path, process=False)
#         #         except Exception:
#         #             failed_files.append(mesh_name)
#         #             continue
#         #     else:
#         #         failed_files.append(mesh_name)
#         #         continue

#         processed_files.append(mesh_name)
#         os.system(f"python datasets/preprocess/mesh_to_point.py --input {mesh_path} --output {output_path}")
#         os.system(f"python datasets/preprocess/render.py --input {mesh_path} --output {output_path}")

#         # Show failed count progress bar
#         tqdm.write(f"Failed: {len(failed_files)}/{len(processed_files)}")

#     # -------------------- STEP 2: rmbg + IoU --------------------
#     time.sleep(1)
#     for mesh_name in tqdm(glb_files, desc="Post-processing .glb files"):
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')

#         export_rendering_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/rendering.png"
#         iou_path = f"preprocessed_data/{dataset}/{mesh_name_parts}/iou.json"

#         if os.path.exists(iou_path):
#             continue

#         os.system(f"python datasets/preprocess/rmbg.py --input {export_rendering_path} --output {output_path}")
#         os.system(f"python datasets/preprocess/calculate_iou.py --input {mesh_name} --output {output_path}")

#     # -------------------- STEP 3: generate configs --------------------
#     configs = []
#     for mesh_name in tqdm(glb_files, desc="Generating configs..."):
#         mesh_path = os.path.join(output_path, mesh_name.replace('.glb', ''))
#         mesh_name_parts = mesh_name.split('/')
#         mesh_name_parts = mesh_name_parts[-1].replace('.glb', '')

#         export_rendering_folder = f"preprocessed_data/{dataset}/{mesh_name_parts}"
#         num_parts_path = os.path.join(export_rendering_folder, 'num_parts.json')
#         surface_path = os.path.join(export_rendering_folder, 'points.npy')
#         image_path = os.path.join(export_rendering_folder, 'rendering_rmbg.png')
#         iou_path = os.path.join(export_rendering_folder, 'iou.json')

#         config = {
#             "file": mesh_name,
#             "num_parts": 0,
#             "valid": False,
#             "mesh_path": os.path.join(input_path, mesh_name),
#             "surface_path": None,
#             "image_path": None,
#             "iou_mean": 0.0,
#             "iou_max": 0.0
#         }

#         try:
#             config["num_parts"] = json.load(open(num_parts_path))['num_parts']
#             iou_config = json.load(open(iou_path))
#             config['iou_mean'] = iou_config['iou_mean']
#             config['iou_max'] = iou_config['iou_max']
#             assert os.path.exists(surface_path)
#             config['surface_path'] = surface_path
#             assert os.path.exists(image_path)
#             config['image_path'] = image_path
#             config['valid'] = True
#             configs.append(config)
#         except:
#             continue

#     # Show final failed count progress bar
#     for i in trange(len(failed_files), desc="Failed mesh files", leave=True):
#         pass

#     configs_path = os.path.join(output_path, 'object_part_configs.json')
#     json.dump(configs, open(configs_path, 'w'), indent=4)

#     # -------------------- STEP 4: log failed files --------------------
#     if failed_files:
#         failed_log = os.path.join(output_path, "failed_files.txt")
#         with open(failed_log, "w") as f:
#             for item in failed_files:
#                 f.write(item + "\n")
#         print(f"[INFO] {len(failed_files)} files failed and logged to {failed_log}")
#     else:
#         print("[INFO] All .glb files processed successfully!")
