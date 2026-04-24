# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# """
# Evaluation using src/utils/metric_utils.py (authoritative metrics).

# Additions:
# - Incremental JSONL saving (partial results)
# - Save 10 samples for qualitative visualization (pred + GT meshes)
# """

# import argparse
# import os
# import sys
# import json
# import time
# import gc
# from glob import glob
# from typing import List

# import torch
# import trimesh
# from PIL import Image
# from tqdm import tqdm
# from accelerate.utils import set_seed

# # --------------------------------------------------
# # Project root
# # --------------------------------------------------
# PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# # --------------------------------------------------
# # Imports
# # --------------------------------------------------
# from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
# from src.utils.data_utils import get_colored_mesh_composition
# # from src.utils.metric_utils import compute_cd_and_f_score, compute_IoU

# # metric utils modified
# # def compute_cd_and_f_score(
# #     mesh1: trimesh.Trimesh,
# #     mesh2: trimesh.Trimesh,
# #     num_samples: Optional[int] = 10000,
# #     threshold: float = 0.1,
# #     metric: str = 'l2'
# # ):
# #     min_1_to_2, min_2_to_1 = compute_mutual_nearest_distance_for_meshes(mesh1, mesh2, num_samples, metric=metric)
# #     chamfer_dist = np.mean(min_2_to_1) + np.mean(min_1_to_2)
# #     precision_1 = np.mean((min_1_to_2 < threshold).astype(np.float32))
# #     precision_2 = np.mean((min_2_to_1 < threshold).astype(np.float32))
# #     fscore = 2 * precision_1 * precision_2 / (precision_1 + precision_2)
# #     return chamfer_dist, fscore



# # --------------------------------------------------
# # Dataset config
# # --------------------------------------------------
# DATASET_CONFIG = {
#     "Objaverse": dict(
#         dataset_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/preprocessed",
#         output_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics",
#         image_name="rendering.png",
#         test_id="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/test_glb.txt",
#         gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/raw",
#     ),
#     "ShapeNet": dict(
#         dataset_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/preprocessed",
#         output_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics",
#         image_name="rendering.png",
#         test_id="/scratch3/qin017/dataset/partgen/raw/shapenet/valid/test_id.txt",
#         gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/glbs",
#     ),
#     "3DFront": dict(
#         dataset_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/preprocessed",
#         output_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/eval/icp_metrics",
#         image_name="rendering_0000.png",
#         test_id=None,
#         gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/glbs",
#     ),
# }

# # --------------------------------------------------
# # Helpers
# # --------------------------------------------------
# def load_test_ids(path: str) -> set:
#     with open(path) as f:
#         return set(l.strip() for l in f if l.strip())

# def safe_compose_meshes(meshes):
#     """
#     Filter invalid meshes and safely compose.
#     Returns None if no valid mesh exists.
#     """
#     valid = [
#         m for m in meshes
#         if isinstance(m, trimesh.Trimesh)
#         and m.vertices is not None
#         and len(m.vertices) > 0
#         and m.faces is not None
#         and len(m.faces) > 0
#     ]

#     if len(valid) == 0:
#         return None

#     return get_colored_mesh_composition(valid)


# def safe_load_image(path: str) -> Image.Image:
#     return Image.open(path).convert("RGB")


# def find_samples(dataset_dir: str, image_name: str) -> List[str]:
#     paths = glob(os.path.join(dataset_dir, "**", image_name), recursive=True)
#     return [os.path.dirname(p) for p in sorted(paths)]


# def read_num_parts(sample_dir: str, max_parts: int) -> int:
#     p = os.path.join(sample_dir, "num_parts.json")
#     if not os.path.exists(p):
#         return 1
#     with open(p) as f:
#         n = int(json.load(f).get("num_parts", 1))
#     return max(1, min(max_parts, n))


# def load_gt_mesh(gt_glbs_dir: str, uid: str) -> trimesh.Trimesh:
#     gt_path = os.path.join(gt_glbs_dir, f"{uid}.glb")
#     if not os.path.exists(gt_path):
#         raise FileNotFoundError(f"GT mesh not found: {gt_path}")

#     m = trimesh.load(gt_path, force="mesh")
#     if isinstance(m, trimesh.Scene):
#         m = m.to_geometry()

#     assert isinstance(m, trimesh.Trimesh)
#     assert m.faces is not None and len(m.faces) > 0
#     return m


# # --------------------------------------------------
# # Main
# # --------------------------------------------------
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--dataset",
#         required=True,
#         choices=["Objaverse", "ShapeNet", "3DFront"],
#     )
#     parser.add_argument("--max_num_parts", type=int, default=16)
#     parser.add_argument("--surface_samples", type=int, default=65536)
#     parser.add_argument("--seed", type=int, default=0)
#     parser.add_argument("--num_vis", type=int, default=10, help="Number of samples to save for visualization")
#     args = parser.parse_args()

#     set_seed(args.seed)

#     cfg = DATASET_CONFIG[args.dataset]
#     dataset_dir = cfg["dataset_dir"]
#     output_dir = cfg["output_dir"]
#     image_name = cfg["image_name"]
#     gt_glbs_dir = cfg["gt_glbs_dir"]

#     test_ids = cfg["test_id"]
#     if test_ids is not None:
#         test_ids = load_test_ids(test_ids)
#         print(f"Loaded {len(test_ids)} test IDs")

#     sample_dirs = find_samples(dataset_dir, image_name)
#     if test_ids is not None:
#         sample_dirs = [d for d in sample_dirs if os.path.basename(d) in test_ids]

#     print(f"Evaluating {len(sample_dirs)} samples")

#     # --------------------------------------------------
#     # Device & model
#     # --------------------------------------------------
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     dtype = torch.float16 if device.type == "cuda" else torch.float32

#     pipe = PartCrafterPipeline.from_pretrained(
#         "pretrained_weights/PartCrafter"
#     ).to(device, dtype)

#     os.makedirs(output_dir, exist_ok=True)

#     # ---- outputs ----
#     jsonl_path = os.path.join(output_dir, "metrics_icp_partial.jsonl")
#     vis_root = os.path.join(output_dir, "vis_samples")
#     os.makedirs(vis_root, exist_ok=True)

#     # deterministic visualization selection
#     vis_uids = set(os.path.basename(d) for d in sample_dirs[:args.num_vis])

#     # --------------------------------------------------
#     # Eval loop
#     # --------------------------------------------------
#     with open(jsonl_path, "a") as f_out:
#         for d in tqdm(sample_dirs, desc="Evaluating"):
#             uid = os.path.basename(d)
#             t0 = time.time()

#             img = safe_load_image(os.path.join(d, image_name))
#             num_parts = read_num_parts(d, args.max_num_parts)

#             with torch.no_grad():
#                 meshes = pipe(
#                     image=[img] * num_parts,
#                     attention_kwargs={"num_parts": num_parts},
#                 ).meshes

#             # pred_mesh = get_colored_mesh_composition(meshes)
#             pred_mesh = safe_compose_meshes(meshes)
#             if pred_mesh is None:
#                 print(f"[SKIP] {uid}: no valid predicted mesh")
#                 continue

#             if isinstance(pred_mesh, trimesh.Scene):
#                 pred_mesh = pred_mesh.to_geometry()

#             gt_mesh = load_gt_mesh(gt_glbs_dir, uid)

#             icp_cd, icp_fscore = compute_cd_and_f_score(
#                 pred_mesh,
#                 gt_mesh,
#                 num_samples=args.surface_samples,
#             )
#             icp_iou = compute_IoU(pred_mesh, gt_mesh)

#             row = {
#                 "image": uid,
#                 "num_parts": num_parts,
#                 "icp_cd": float(icp_cd),
#                 "icp_fscore": float(icp_fscore),
#                 "icp_iou": float(icp_iou),
#                 "elapsed_sec": time.time() - t0,
#             }

#             # ---- write partial result immediately ----
#             f_out.write(json.dumps(row) + "\n")
#             f_out.flush()

#             # ---- save meshes for visualization ----
#             if uid in vis_uids:
#                 vis_dir = os.path.join(vis_root, uid)
#                 os.makedirs(vis_dir, exist_ok=True)
#                 pred_mesh.export(os.path.join(vis_dir, "pred.glb"))
#                 gt_mesh.export(os.path.join(vis_dir, "gt.glb"))

#             del meshes, pred_mesh, gt_mesh
#             torch.cuda.empty_cache()
#             gc.collect()

#     print(f"✅ Partial results saved to {jsonl_path}")
#     print(f"🎨 Visualization meshes saved under {vis_root}")


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import json
import copy
import time
import gc
from glob import glob

import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from pytorch3d.ops import knn_points
import pyrender
import imageio
from accelerate.utils import set_seed

# ======================================================
# Project root (REQUIRED)
# ======================================================
PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
from src.utils.data_utils import get_colored_mesh_composition

# ======================================================
# Dataset config
# ======================================================
DATASET_CONFIG = {
    "Objaverse": dict(
        dataset_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/preprocessed",
        output_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics",
        image_name="rendering.png",
        test_id="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/test_glb.txt",
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/raw",
    ),
    "ShapeNet": dict(
        dataset_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/preprocessed",
        output_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics",
        image_name="rendering.png",
        test_id="/scratch3/qin017/dataset/partgen/raw/shapenet/valid/test_id.txt",
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/shapenet/test/glbs",
    ),
    "3DFront": dict(
        dataset_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/preprocessed",
        output_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/eval/icp_metrics",
        image_name="rendering_0000.png",
        test_id=None,
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/3dfront/test/glbs",
    ),
}

# ======================================================
# Config
# ======================================================
NUM_ICP = 20480
NUM_EVAL = 65536
ICP_MAX_ITERS = 70
TRIM_RATIO = 0.7
FSCORE_THRESH_RATIO = 0.1
RENDER_SIZE = 512

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================================
# Utils
# ======================================================
def load_test_ids(path):
    with open(path) as f:
        return set(l.strip() for l in f if l.strip())


def safe_load_image(path):
    return Image.open(path).convert("RGB")


def find_samples(dataset_dir, image_name):
    paths = glob(os.path.join(dataset_dir, "**", image_name), recursive=True)
    return [os.path.dirname(p) for p in paths]


def trimesh_to_pc(mesh, n):
    pts = mesh.sample(n).astype(np.float32)
    return torch.from_numpy(pts).to(DEVICE)[None]


@torch.no_grad()
def normalize_minmax(pc):
    minv = pc.min(1, keepdim=True)[0]
    maxv = pc.max(1, keepdim=True)[0]
    scale = torch.where(maxv > minv, maxv - minv, torch.ones_like(maxv))
    return 1.9 * (pc - minv) / scale - 0.95


# ======================================================
# ICP (rigid, no scale)
# ======================================================
def compute_rigid_transform(A, B):
    cA = A.mean(1, keepdim=True)
    cB = B.mean(1, keepdim=True)
    AA = A - cA
    BB = B - cB

    H = AA.transpose(1, 2) @ BB
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-2, -1)

    R = V @ U.transpose(-2, -1)
    if torch.det(R) < 0:
        V[:, :, -1] *= -1
        R = V @ U.transpose(-2, -1)

    t = cB.transpose(1, 2) - R @ cA.transpose(1, 2)
    return R, t


@torch.no_grad()
def icp_rigid(src, dst):
    src_t = src.clone()
    R_acc = torch.eye(3, device=DEVICE)[None]
    t_acc = torch.zeros((1, 3, 1), device=DEVICE)

    for _ in range(ICP_MAX_ITERS):
        knn = knn_points(src_t, dst, K=1)
        nn = dst.gather(1, knn.idx.expand(-1, -1, 3))
        d = torch.sqrt(knn.dists.squeeze(-1))

        k = int(TRIM_RATIO * d.shape[1])
        thresh = torch.topk(d, k, largest=False).values[:, -1]
        mask = d <= thresh.unsqueeze(-1)

        src_in = src_t[mask].view(1, -1, 3)
        nn_in = nn[mask].view(1, -1, 3)

        R, t = compute_rigid_transform(src_in, nn_in)
        src_t = src_t @ R.mT + t.squeeze(-1).unsqueeze(1)

        R_acc = R @ R_acc
        t_acc = R @ t_acc + t

    return R_acc, t_acc


# ======================================================
# Metrics
# ======================================================
@torch.no_grad()
def chamfer_fscore(p1, p2):
    d12 = torch.sqrt(knn_points(p1, p2, K=1).dists.squeeze(-1))
    d21 = torch.sqrt(knn_points(p2, p1, K=1).dists.squeeze(-1))

    cd = d12.mean() + d21.mean()
    bbox = torch.norm(p2.max(1).values - p2.min(1).values, dim=1)
    thresh = FSCORE_THRESH_RATIO * bbox

    p = (d12 < thresh.unsqueeze(-1)).float().mean()
    r = (d21 < thresh.unsqueeze(-1)).float().mean()
    f1 = 2 * p * r / (p + r + 1e-8)
    return float(cd), float(f1)


# ======================================================
# Rendering (headless-safe)
# ======================================================
def render_mesh(mesh, out_path):
    scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.6]*3)
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))

    cam_pose = np.eye(4)
    cam_pose[2, 3] = 3.0
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 3)
    scene.add(cam, pose=cam_pose)
    scene.add(pyrender.DirectionalLight(color=[1,1,1], intensity=5.0), pose=cam_pose)

    r = pyrender.OffscreenRenderer(RENDER_SIZE, RENDER_SIZE)
    img, _ = r.render(scene)
    imageio.imwrite(out_path, img)
    r.delete()


def render_side_by_side(gt, pred, out_path):
    def one(m):
        scene = pyrender.Scene(bg_color=[1,1,1,1], ambient_light=[0.6]*3)
        scene.add(pyrender.Mesh.from_trimesh(m, smooth=False))
        cam_pose = np.eye(4); cam_pose[2,3]=3
        cam = pyrender.PerspectiveCamera(yfov=np.pi/3)
        scene.add(cam, pose=cam_pose)
        scene.add(pyrender.DirectionalLight(color=[1,1,1], intensity=5.0), pose=cam_pose)
        r = pyrender.OffscreenRenderer(RENDER_SIZE, RENDER_SIZE)
        img,_ = r.render(scene); r.delete()
        return img

    imageio.imwrite(out_path, np.concatenate([one(gt), one(pred)], axis=1))


# ======================================================
# Main
# ======================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASET_CONFIG.keys())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)

    cfg = DATASET_CONFIG[args.dataset]
    dataset_dir = cfg["dataset_dir"]
    gt_dir = cfg["gt_glbs_dir"]
    image_name = cfg["image_name"]
    out_root = os.path.join(cfg["output_dir"], "vis_samples")
    os.makedirs(out_root, exist_ok=True)

    sample_dirs = find_samples(dataset_dir, image_name)
    if cfg["test_id"]:
        ids = load_test_ids(cfg["test_id"])
        sample_dirs = [d for d in sample_dirs if os.path.basename(d) in ids]
    print(f"Evaluating {len(sample_dirs)} samples for dataset {args.dataset}")
    print(f"sample_dirs[0]: {sample_dirs[0]}")
    exit()
    pipe = PartCrafterPipeline.from_pretrained(
        "pretrained_weights/PartCrafter"
    ).to(DEVICE)

    for d in tqdm(sample_dirs):
        uid = os.path.basename(d)
        out_dir = os.path.join(out_root, uid)
        os.makedirs(out_dir, exist_ok=True)

        try:
            img = safe_load_image(os.path.join(d, image_name))
            with torch.no_grad():
                meshes = pipe(image=[img]).meshes
            pred = get_colored_mesh_composition(meshes)
            gt = trimesh.load(os.path.join(gt_dir, f"{uid}.glb"), force="mesh")

            pred_pc = normalize_minmax(trimesh_to_pc(pred, NUM_ICP))
            gt_pc = normalize_minmax(trimesh_to_pc(gt, NUM_ICP))
            R,t = icp_rigid(pred_pc, gt_pc)

            pred_eval = normalize_minmax(trimesh_to_pc(pred, NUM_EVAL))
            gt_eval = normalize_minmax(trimesh_to_pc(gt, NUM_EVAL))
            pred_eval = pred_eval @ R.mT + t.squeeze(-1).unsqueeze(1)

            cd,f1 = chamfer_fscore(pred_eval, gt_eval)

            json.dump({
                "chamfer_distance": cd,
                "fscore": f1,
                "num_icp_points": NUM_ICP,
                "num_eval_points": NUM_EVAL,
                "icp_iters": ICP_MAX_ITERS,
                "trim_ratio": TRIM_RATIO,
                "fscore_thresh_ratio": FSCORE_THRESH_RATIO,
            }, open(os.path.join(out_dir,"metrics_20260204.json"),"w"), indent=2)

            pred_vis = copy.deepcopy(pred)
            V = torch.tensor(pred_vis.vertices,device=DEVICE)[None]
            V = normalize_minmax(V) @ R.mT + t.squeeze(-1).unsqueeze(1)
            pred_vis.vertices = V.squeeze(0).cpu().numpy()

            gt_vis = copy.deepcopy(gt)
            Vg = torch.tensor(gt_vis.vertices,device=DEVICE)[None]
            gt_vis.vertices = normalize_minmax(Vg).squeeze(0).cpu().numpy()

            pred_vis.export(os.path.join(out_dir,"pred_aligned.glb"))
            render_mesh(gt_vis, os.path.join(out_dir,"gt.png"))
            render_mesh(pred_vis, os.path.join(out_dir,"pred_aligned.png"))
            render_side_by_side(gt_vis,pred_vis,os.path.join(out_dir,"gt_vs_pred.png"))

        except Exception as e:
            print(f"[FAIL] {uid}: {e}")

        torch.cuda.empty_cache(); gc.collect()

if __name__ == "__main__":
    main()
