import os
import trimesh
import numpy as np
import argparse
import json
import torch
from huggingface_hub import snapshot_download

from src.utils.image_utils import prepare_image
from src.models.briarmbg import BriaRMBG

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='/scratch3/qin017/dataset/partgen/raw/3dfront/preprocessed_3d_front/0a71be67-5024-4b9c-a53f-da0aaa294963_MasterBedroom-29735/rendering_01.png')
    parser.add_argument('--output', type=str, default='/scratch3/qin017/dataset/partgen/raw/3dfront/preprocessed_3d_front/')
    parser.add_argument('--threedfront', action='store_true', help='whether to process a scene with multiple views')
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
    if args.threedfront:
        index = "_"+input_path.split('rendering_')[1].split('.png')[0] 
    rendering_rmbg.save(os.path.join(output_path, f'rendering{index}_rmbg.png'))