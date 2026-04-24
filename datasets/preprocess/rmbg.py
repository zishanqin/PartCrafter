import os
import trimesh
import numpy as np
import argparse
import json
import torch
from huggingface_hub import snapshot_download

# -----------------------------------------------------------
# NO GPU SELECTION HERE — IoU IS CPU ONLY
# This avoids invalid device ordinal inside CUDA_VISIBLE_DEVICES namespace.
# -----------------------------------------------------------
print("[INFO] calculate_iou.py running (CPU-only, no GPU enforced).")

from src.utils.image_utils import prepare_image
from src.models.briarmbg import BriaRMBG

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='preprocessed_data/scissors/scissors.png')
    parser.add_argument('--output', type=str, default='preprocessed_data')
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output

    assert os.path.exists(input_path), f'{input_path} does not exist'

    mesh_name = os.path.basename(os.path.dirname(input_path))
    output_path = os.path.join(output_path, mesh_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    rmbg_weights_dir = "pretrained_weights/RMBG-1.4"
    snapshot_download(repo_id="briaai/RMBG-1.4", local_dir=rmbg_weights_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rmbg_net = BriaRMBG.from_pretrained(rmbg_weights_dir).to(device)
    rendering_rmbg = prepare_image(input_path, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=rmbg_net, device=device)
    rendering_rmbg.save(os.path.join(output_path, f'rendering_rmbg.png'))

# import os
# import argparse
# import numpy as np
# import torch
# from huggingface_hub import snapshot_download
# from src.utils.image_utils import prepare_image
# from src.models.briarmbg import BriaRMBG

# # # -----------------------------------------------------------
# # # GPU SELECTION — WE MUST RESPECT CUDA_VISIBLE_DEVICES
# # # -----------------------------------------------------------
# # gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

# # # CUDA_VISIBLE_DEVICES may be "1" or "1,2" or "2,3", so take the first
# # try:
# #     gpu = int(gpu_env.split(",")[0])
# # except:
# #     gpu = 0

# # torch.cuda.set_device(gpu)
# # os.environ["EGL_DEVICE_ID"] = str(gpu)

# # print(f"[GPU SELECT] rmbg.py using GPU {gpu}")
# # # -----------------------------------------------------------

# # -----------------------------------------------------------
# # ALWAYS use GPU 0 in the current CUDA_VISIBLE_DEVICES context
# # (guarantees no invalid device ordinal)
# # -----------------------------------------------------------
# visible_gpus = torch.cuda.device_count()
# gpu = 0 if visible_gpus > 0 else None

# if gpu is not None:
#     torch.cuda.set_device(0)
#     os.environ["EGL_DEVICE_ID"] = "0"
#     print(f"[GPU SELECT] rmbg.py using logical cuda:0 (physical GPU is remapped)")
# else:
#     print("[WARNING] No GPU visible; using CPU.")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", type=str)
#     parser.add_argument("--output", type=str)
#     args = parser.parse_args()

#     input_path = args.input
#     output_root = args.output

#     assert os.path.exists(input_path), f"{input_path} does not exist"

#     mesh_id = os.path.basename(os.path.dirname(input_path))
#     save_dir = os.path.join(output_root, mesh_id)
#     os.makedirs(save_dir, exist_ok=True)

#     # -----------------------------------------------------------
#     # Load RMBG model (only downloaded ONCE—cached afterwards)
#     # -----------------------------------------------------------
#     rmbg_weights_dir = "pretrained_weights/RMBG-1.4"

#     snapshot_download(
#         repo_id="briaai/RMBG-1.4",
#         local_dir=rmbg_weights_dir,
#         local_dir_use_symlinks=False
#     )

#     device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

#     rmbg = BriaRMBG.from_pretrained(rmbg_weights_dir).to(device)

#     # -----------------------------------------------------------
#     # Run background removal
#     # -----------------------------------------------------------
#     rendering_rmbg = prepare_image(
#         input_path,
#         bg_color=np.array([1.0, 1.0, 1.0]),
#         rmbg_net=rmbg,
#         device=device
#     )

#     save_path = os.path.join(save_dir, "rendering_rmbg.png")
#     rendering_rmbg.save(save_path)

#     print(f"[INFO] Saved background-removed image → {save_path}")
