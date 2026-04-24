# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# """
# Inference-first ICP evaluation for PartCrafter.

# Pipeline:
# image -> PartCrafter inference -> mesh composition
# -> min-max normalization -> rigid ICP (R,t)
# -> Chamfer + F-score -> visualization (same transform)

# ✔ No pred.glb assumptions
# ✔ Dataset-config driven
# ✔ Test-ID filtered
# ✔ Reads num_parts.json (fallback 1)
# ✔ Headless-safe rendering (pyrender)
# """

# import argparse
# import os
# import sys
# import json
# import copy
# import gc
# from glob import glob

# import numpy as np
# import torch
# import trimesh
# from PIL import Image
# from tqdm import tqdm
# from pytorch3d.ops import knn_points
# import pyrender
# import imageio
# from accelerate.utils import set_seed

# # ======================================================
# # Project root
# # ======================================================
# PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
# from src.utils.data_utils import get_colored_mesh_composition

# # ======================================================
# # Dataset config
# # ======================================================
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

# # ======================================================
# # Config
# # ======================================================
# NUM_ICP = 20480
# NUM_EVAL = 65536
# ICP_MAX_ITERS = 70
# TRIM_RATIO = 0.7
# FSCORE_THRESH_RATIO = 0.1
# RENDER_SIZE = 512

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # ======================================================
# # Utils
# # ======================================================
# def load_test_ids(path: str):
#     with open(path) as f:
#         return set(l.strip() for l in f if l.strip())


# def safe_load_image(path: str):
#     return Image.open(path).convert("RGB")


# def find_samples(dataset_dir: str, image_name: str):
#     paths = glob(os.path.join(dataset_dir, "**", image_name), recursive=True)
#     return [os.path.dirname(p) for p in sorted(paths)]


# def read_num_parts(sample_dir: str, max_num_parts: int = 16) -> int:
#     """
#     Match your earlier evaluation script behavior:
#     - read sample_dir/num_parts.json if exists
#     - clamp to [1, max_num_parts]
#     """
#     p = os.path.join(sample_dir, "num_parts.json")
#     print(f"Reading num_parts from: {p}")
#     if not os.path.exists(p):
#         return 1
#     try:
#         with open(p) as f:
#             obj = json.load(f)
#         n = int(obj.get("num_parts", 1))
#         n = max(1, min(max_num_parts, n))
#         return n
#     except Exception:
#         return 1


# def load_gt_mesh(gt_dir: str, uid: str) -> trimesh.Trimesh:
#     gt_path = os.path.join(gt_dir, f"{uid}.glb")
#     if not os.path.exists(gt_path):
#         raise FileNotFoundError(f"GT mesh not found: {gt_path}")

#     m = trimesh.load(gt_path, force="mesh")
#     if isinstance(m, trimesh.Scene):
#         m = m.to_geometry()
#     if not isinstance(m, trimesh.Trimesh):
#         raise ValueError(f"GT is not a Trimesh: {gt_path}")
#     if m.faces is None or len(m.faces) == 0:
#         raise ValueError(f"GT has no faces: {gt_path}")
#     return m


# def safe_compose_meshes(meshes):
#     """
#     Accepts Trimesh OR Scene.
#     Converts Scene -> Trimesh safely.
#     Returns None only if truly empty.
#     """
#     valid = []

#     print(f"len(meshes): {len(meshes)}")

#     for m in meshes:
#         if m is None:
#             print("Mesh is None")
#             continue

#         # Scene → merge geometry
#         if isinstance(m, trimesh.Scene):
#             if len(m.geometry) == 0:
#                 continue
#             m = trimesh.util.concatenate(
#                 [g for g in m.geometry.values()
#                  if isinstance(g, trimesh.Trimesh)
#                  and g.vertices is not None
#                  and len(g.vertices) > 0
#                  and g.faces is not None
#                  and len(g.faces) > 0]
#             )
#         else:
#             print(type(m))

#         if not isinstance(m, trimesh.Trimesh):
#             print("Not a Trimesh after Scene conversion")
#             continue

#         if m.vertices is None or len(m.vertices) == 0:
#             print("No vertices")
#             continue
#         if m.faces is None or len(m.faces) == 0:
#             print("No faces")
#             continue

#         valid.append(m)
#     print(f"len(valid): {len(valid)}")
#     exit()
    

#     if len(valid) == 0:
#         return None
    

#     # This matches PartCrafter’s original behavior
#     return get_colored_mesh_composition(valid)



# def trimesh_to_pc(mesh: trimesh.Trimesh, n: int):
#     pts = trimesh.sample.sample_surface(mesh, n)[0].astype(np.float32)
#     return torch.from_numpy(pts).to(DEVICE)[None]  # (1, N, 3)


# @torch.no_grad()
# def normalize_minmax(pc):
#     minv = pc.min(1, keepdim=True)[0]
#     maxv = pc.max(1, keepdim=True)[0]
#     scale = torch.where(maxv > minv, maxv - minv, torch.ones_like(maxv))
#     return 1.9 * (pc - minv) / scale - 0.95


# # ======================================================
# # ICP (rigid only)
# # ======================================================
# def compute_rigid_transform(A, B):
#     cA = A.mean(1, keepdim=True)
#     cB = B.mean(1, keepdim=True)
#     AA = A - cA
#     BB = B - cB

#     H = AA.transpose(1, 2) @ BB
#     U, _, Vh = torch.linalg.svd(H)
#     V = Vh.transpose(-2, -1)

#     R = V @ U.transpose(-2, -1)
#     if torch.det(R) < 0:
#         V[:, :, -1] *= -1
#         R = V @ U.transpose(-2, -1)

#     t = cB.transpose(1, 2) - R @ cA.transpose(1, 2)
#     return R, t


# @torch.no_grad()
# def icp_rigid(src, dst):
#     src_t = src.clone()
#     R_acc = torch.eye(3, device=DEVICE)[None]
#     t_acc = torch.zeros((1, 3, 1), device=DEVICE)

#     for _ in range(ICP_MAX_ITERS):
#         knn = knn_points(src_t, dst, K=1)
#         nn = dst.gather(1, knn.idx.expand(-1, -1, 3))
#         d = torch.sqrt(knn.dists.squeeze(-1))

#         k = max(1, int(TRIM_RATIO * d.shape[1]))
#         thresh = torch.topk(d, k, largest=False).values[:, -1]
#         mask = d <= thresh.unsqueeze(-1)

#         src_in = src_t[mask].view(1, -1, 3)
#         nn_in = nn[mask].view(1, -1, 3)

#         R, t = compute_rigid_transform(src_in, nn_in)
#         src_t = src_t @ R.mT + t.squeeze(-1).unsqueeze(1)

#         R_acc = R @ R_acc
#         t_acc = R @ t_acc + t

#     return R_acc, t_acc


# # ======================================================
# # Metrics
# # ======================================================
# @torch.no_grad()
# def chamfer_fscore(p1, p2):
#     d12 = torch.sqrt(knn_points(p1, p2, K=1).dists.squeeze(-1))
#     d21 = torch.sqrt(knn_points(p2, p1, K=1).dists.squeeze(-1))

#     cd = d12.mean() + d21.mean()
#     bbox = torch.norm(p2.max(1).values - p2.min(1).values, dim=1)
#     thresh = FSCORE_THRESH_RATIO * bbox

#     p = (d12 < thresh.unsqueeze(-1)).float().mean()
#     r = (d21 < thresh.unsqueeze(-1)).float().mean()
#     f1 = 2 * p * r / (p + r + 1e-8)
#     return float(cd), float(f1)


# # ======================================================
# # Rendering (headless-safe)
# # ======================================================
# def _render_one(mesh: trimesh.Trimesh):
#     scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.6, 0.6, 0.6])
#     scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))

#     cam_pose = np.eye(4)
#     cam_pose[2, 3] = 3.0
#     cam = pyrender.PerspectiveCamera(yfov=np.pi / 3)
#     scene.add(cam, pose=cam_pose)
#     scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=5.0), pose=cam_pose)

#     r = pyrender.OffscreenRenderer(RENDER_SIZE, RENDER_SIZE)
#     img, _ = r.render(scene)
#     r.delete()
#     return img


# def render_mesh(mesh: trimesh.Trimesh, out_path: str):
#     img = _render_one(mesh)
#     imageio.imwrite(out_path, img)


# def render_side_by_side(gt: trimesh.Trimesh, pred: trimesh.Trimesh, out_path: str):
#     img = np.concatenate([_render_one(gt), _render_one(pred)], axis=1)
#     imageio.imwrite(out_path, img)


# # ======================================================
# # Evaluation of one sample
# # ======================================================
# @torch.no_grad()
# def eval_one(pipe, sample_dir: str, uid: str, image_name: str, gt_dir: str, out_dir: str, max_num_parts: int):
#     os.makedirs(out_dir, exist_ok=True)

#     # -------- num_parts (THIS is what you complained about) --------
#     num_parts = read_num_parts(sample_dir, max_num_parts=max_num_parts)

#     # -------- load conditioning image --------
#     img = safe_load_image(os.path.join(sample_dir, image_name))

#     # -------- inference (match your working code) --------
#     out = pipe(
#         image=[img] * num_parts,
#         attention_kwargs={"num_parts": num_parts},
#     )
#     meshes = out.meshes

#     pred = safe_compose_meshes(meshes)
#     if pred is None:
#         return {"status": "skip", "reason": "no valid predicted mesh", "uid": uid, "num_parts": num_parts}

#     if isinstance(pred, trimesh.Scene):
#         pred = pred.to_geometry()

#     gt = load_gt_mesh(gt_dir, uid)

#     # -------- metrics space (normalized) --------
#     pred_pc = normalize_minmax(trimesh_to_pc(pred, NUM_ICP))
#     gt_pc   = normalize_minmax(trimesh_to_pc(gt,   NUM_ICP))
#     R, t = icp_rigid(pred_pc, gt_pc)

#     pred_eval = normalize_minmax(trimesh_to_pc(pred, NUM_EVAL))
#     gt_eval   = normalize_minmax(trimesh_to_pc(gt,   NUM_EVAL))
#     pred_eval = pred_eval @ R.mT + t.squeeze(-1).unsqueeze(1)

#     cd, f1 = chamfer_fscore(pred_eval, gt_eval)

#     metrics = {
#         "uid": uid,
#         "num_parts": int(num_parts),
#         "chamfer_distance": float(cd),
#         "fscore": float(f1),
#         "num_icp_points": int(NUM_ICP),
#         "num_eval_points": int(NUM_EVAL),
#         "icp_iters": int(ICP_MAX_ITERS),
#         "trim_ratio": float(TRIM_RATIO),
#         "fscore_thresh_ratio": float(FSCORE_THRESH_RATIO),
#     }

#     # -------- save metrics --------
#     with open(os.path.join(out_dir, "metrics_20260204.json"), "w") as f:
#         json.dump(metrics, f, indent=2)

#     # -------- visualization (apply SAME transform in normalized space) --------
#     pred_vis = copy.deepcopy(pred)
#     V = torch.as_tensor(pred_vis.vertices, dtype=torch.float32, device=DEVICE)[None]
#     V = normalize_minmax(V) @ R.mT + t.squeeze(-1).unsqueeze(1)
#     pred_vis.vertices = V.squeeze(0).cpu().numpy()

#     gt_vis = copy.deepcopy(gt)
#     Vg = torch.as_tensor(gt_vis.vertices, dtype=torch.float32, device=DEVICE)[None]
#     gt_vis.vertices = normalize_minmax(Vg).squeeze(0).cpu().numpy()

#     pred_vis.export(os.path.join(out_dir, "pred_aligned.glb"))
#     gt_vis.export(os.path.join(out_dir, "gt_norm.glb"))

#     render_mesh(gt_vis, os.path.join(out_dir, "gt.png"))
#     render_mesh(pred_vis, os.path.join(out_dir, "pred_aligned.png"))
#     render_side_by_side(gt_vis, pred_vis, os.path.join(out_dir, "gt_vs_pred.png"))

#     return {"status": "ok", **metrics}


# # ======================================================
# # Main
# # ======================================================
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset", required=True, choices=DATASET_CONFIG.keys())
#     parser.add_argument("--seed", type=int, default=0)
#     parser.add_argument("--max_num_parts", type=int, default=16)
#     parser.add_argument("--limit", type=int, default=0, help="0 = no limit (run all)")
#     args = parser.parse_args()

#     set_seed(args.seed)

#     cfg = DATASET_CONFIG[args.dataset]
#     dataset_dir = cfg["dataset_dir"]
#     gt_dir = cfg["gt_glbs_dir"]
#     image_name = cfg["image_name"]

#     out_root = os.path.join(cfg["output_dir"], "vis_samples")
#     os.makedirs(out_root, exist_ok=True)

#     sample_dirs = find_samples(dataset_dir, image_name)
#     if cfg["test_id"] is not None:
#         ids = load_test_ids(cfg["test_id"])
#         sample_dirs = [d for d in sample_dirs if os.path.basename(d) in ids]

#     if args.limit and args.limit > 0:
#         sample_dirs = sample_dirs[: args.limit]

#     print(f"Evaluating {len(sample_dirs)} samples ({args.dataset})")
#     print(f"Saving per-sample outputs to: {out_root}")

#     # Load pipeline
#     pipe = PartCrafterPipeline.from_pretrained("pretrained_weights/PartCrafter").to(DEVICE)

#     # Run
#     ok, skip, fail = 0, 0, 0
#     for d in tqdm(sample_dirs, desc="Eval"):
#         uid = os.path.basename(d)
#         out_dir = os.path.join(out_root, uid)

#         try:
#             res = eval_one(
#                 pipe=pipe,
#                 sample_dir=d,
#                 uid=uid,
#                 image_name=image_name,
#                 gt_dir=gt_dir,
#                 out_dir=out_dir,
#                 max_num_parts=args.max_num_parts,
#             )
#             if res["status"] == "ok":
#                 ok += 1
#             elif res["status"] == "skip":
#                 skip += 1
#                 print(f"[SKIP] {uid}: {res.get('reason','')}")
#         except Exception as e:
#             fail += 1
#             print(f"[FAIL] {uid}: {e}")

#         torch.cuda.empty_cache()
#         gc.collect()

#     print(f"Done. ok={ok}, skip={skip}, fail={fail}")


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Inference-first ICP evaluation for PartCrafter (learned from the official working example).

Pipeline:
sample_dir -> load image + num_parts -> PartCrafter inference -> compose mesh
-> save pred.glb & gt.glb
-> min-max normalize points -> rigid ICP (R,t)
-> Chamfer + F-score
-> headless rendering (pyrender) for gt/pred and side-by-side
-> save per-sample metrics_20260204.json
-> save dataset avg metrics_avg_20260204.json

Notes:
- No pred.glb assumptions (pred is inferred)
- Dataset-config driven + test-id filtered
- Reads num_parts.json
- Handles Trimesh/Scene outputs robustly
"""

import argparse
import os
import sys
import json
import copy
import time
import gc
from glob import glob
from typing import List, Optional, Tuple

import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from pytorch3d.ops import knn_points
import pyrender
import imageio
from accelerate.utils import set_seed
from huggingface_hub import snapshot_download
from src.utils.metric_utils import compute_IoU_for_scene

from datetime import datetime

DATE_STR = datetime.now().strftime("%Y%m%d")

# JSONL_PATH = (
#     f"/scratch3/qin017/dataset/partgen/raw/shapenet/test/"
#     f"eval/icp_metrics/metrics_icp_partial_{DATE_STR}.jsonl"
# )

# os.makedirs(os.path.dirname(JSONL_PATH), exist_ok=True)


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
    
    "ABO": dict(
        dataset_dir="/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo",
        output_dir="/scratch3/qin017/dataset/partgen/raw/abo/eval_outputs",
        image_name="rendering.png",
        test_id="/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo/test_ids.txt",
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/abo/3dmodels/combined",
    ),
    "Partverse": dict(
        dataset_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/preprocessed",
        output_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics",
        image_name="rendering.png",
        test_id="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/test_glb.txt",
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/raw",
    ),
    "Objaverse-LGM": dict(
        dataset_dir="/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/preprocessed",
        output_dir="/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/eval",
        image_name="rendering.png",
        test_id= None, #"/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/test_glb.txt",
        gt_glbs_dir="/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/80K_glbs",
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
# Defaults (match your working setup)
# ======================================================
MAX_NUM_PARTS_DEFAULT = 16

NUM_ICP_DEFAULT = 20480
NUM_EVAL_DEFAULT = 65536
ICP_ITERS = 70
TRIM_RATIO = 0.7
FSCORE_THRESH = 0.1

RENDER_SIZE_DEFAULT = 512

SAVE_EVERY = 20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================
# Basic utils
# ======================================================
def load_test_ids(path: str) -> set:
    with open(path) as f:
        return set(l.strip() for l in f if l.strip())

def append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "a" if os.path.exists(path) else "a"
    with open(path, mode) as f:
        json.dump(record, f)
        f.write("\n")



def safe_load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def find_samples(dataset_dir: str, image_name: str) -> List[str]:
    paths = glob(os.path.join(dataset_dir, "**", image_name), recursive=True)
    return [os.path.dirname(p) for p in sorted(paths)]


def read_num_parts(sample_dir: str, max_parts: int) -> int:
    p = os.path.join(sample_dir, "num_parts.json")
    if not os.path.exists(p):
        return 1
    try:
        with open(p) as f:
            n = int(json.load(f).get("num_parts", 1))
    except Exception:
        n = 1
    return max(1, min(max_parts, n))


def load_gt_mesh(gt_glbs_dir: str, uid: str) -> trimesh.Trimesh:
    gt_path = os.path.join(gt_glbs_dir, f"{uid}.glb")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT mesh not found: {gt_path}")

    m = trimesh.load(gt_path, force="mesh")
    if isinstance(m, trimesh.Scene):
        m = m.to_geometry()
    if not isinstance(m, trimesh.Trimesh):
        raise TypeError(f"GT is not a Trimesh after conversion: {type(m)}")
    if m.faces is None or len(m.faces) == 0 or m.vertices is None or len(m.vertices) == 0:
        raise ValueError("GT mesh is empty/invalid")
    return m


def as_trimesh(m):
    """Convert Scene -> Trimesh if needed."""
    if isinstance(m, trimesh.Scene):
        m = m.to_geometry()
    return m


def safe_compose_meshes(meshes: List[Optional[trimesh.Trimesh]]) -> Optional[trimesh.Trimesh]:
    """
    Your example uses dummy meshes for None.
    For evaluation, dummy meshes can bias the composition. Better:
    - drop invalid meshes
    - if none valid, return None
    """
    valid = []
    for m in meshes:
        if m is None:
            continue
        m = as_trimesh(m)
        if not isinstance(m, trimesh.Trimesh):
            continue
        if m.vertices is None or len(m.vertices) == 0:
            continue
        if m.faces is None or len(m.faces) == 0:
            continue
        valid.append(m)

    if len(valid) == 0:
        return None

    composed = get_colored_mesh_composition(valid)
    composed = as_trimesh(composed)
    if composed is None or not isinstance(composed, trimesh.Trimesh):
        return None
    if composed.vertices is None or len(composed.vertices) == 0:
        return None
    if composed.faces is None or len(composed.faces) == 0:
        return None
    return composed


# ======================================================
# Point sampling + normalization
# ======================================================
def trimesh_to_pc(mesh: trimesh.Trimesh, n: int) -> torch.Tensor:
    pts = mesh.sample(n).astype(np.float32)
    return torch.from_numpy(pts).to(DEVICE).unsqueeze(0)  # (1,N,3)


# @torch.no_grad()
# # fix: normalize to [-0.5, 0.5]
# def normalize_minmax(pc: torch.Tensor) -> torch.Tensor:
#     # identical to your earlier normalize_
#     min_vals = pc.min(dim=1, keepdim=True)[0]
#     max_vals = pc.max(dim=1, keepdim=True)[0]
#     ranges = max_vals - min_vals
#     ranges = torch.where(ranges == 0, torch.ones_like(ranges), ranges)
#     return 1.9 * (pc - min_vals) / ranges - 0.95

# @torch.no_grad()
# def normalize_minmax(pc: torch.Tensor) -> torch.Tensor:
#     min_vals = pc.min(dim=1, keepdim=True)[0]
#     max_vals = pc.max(dim=1, keepdim=True)[0]

#     ranges = max_vals - min_vals
#     ranges = torch.where(ranges == 0, torch.ones_like(ranges), ranges)

#     pc_norm = (pc - min_vals) / ranges   # [0,1]
#     pc_norm = pc_norm - 0.5              # [-0.5,0.5]

#     return pc_norm

@torch.no_grad()
def normalize_bbox(pc):
    minv = pc.min(1, keepdim=True)[0]
    maxv = pc.max(1, keepdim=True)[0]
    scale = torch.where(maxv > minv, maxv - minv, torch.ones_like(maxv))
    return (pc - minv) / scale - 0.5

@torch.no_grad()
def normalize_minmax(pc: torch.Tensor) -> torch.Tensor:
    return normalize_bbox(pc)
# ======================================================
# ICP (rigid)
# ======================================================
def compute_rigid_transform(A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
def icp(src, dst):
    src_t = src.clone()

    R_acc = torch.eye(3, device=DEVICE)[None]
    t_acc = torch.zeros((1,3,1), device=DEVICE)

    for _ in range(ICP_ITERS):
        knn = knn_points(src_t, dst, K=1)
        nn = dst.gather(1, knn.idx.expand(-1,-1,3))
        d = torch.sqrt(knn.dists.squeeze(-1))

        k = max(1, int(TRIM_RATIO * d.shape[1]))
        thr = torch.topk(d, k, largest=False).values[:,-1]
        mask = d <= thr.unsqueeze(-1)

        src_in = src_t[mask].view(1,-1,3)
        nn_in  = nn[mask].view(1,-1,3)

        if src_in.shape[1] < 10:
            break

        # R, t = rigid_transform(src_in, nn_in)
        R, t = compute_rigid_transform(src_in, nn_in)


        src_t = src_t @ R.mT + t.squeeze(-1).unsqueeze(1)

        R_acc = R @ R_acc
        t_acc = R @ t_acc + t

    return R_acc, t_acc

@torch.no_grad()
def icp_rigid_multi_angle(pred_pc, gt_pc): #, max_iters, trim_ratio):
    """
    Try 4 fixed Z rotations before ICP.
    Return best transform (lowest CD after ICP).
    """

    R_candidates = build_fixed_z_rotations(pred_pc.device)

    best = None
    best_cd = 1e9

    for R0 in R_candidates:
        R0 = R0.unsqueeze(0)

        pred_rot = pred_pc @ R0.mT

        # R_icp, t_icp = icp_rigid(
        #     pred_rot,
        #     gt_pc,
        #     max_iters=max_iters,
        #     trim_ratio=trim_ratio
        # )
        R_icp, t_icp = icp(pred_rot, gt_pc)

        pred_aligned = pred_rot @ R_icp.mT + t_icp.squeeze(-1).unsqueeze(1)

        cd_tmp, _ = chamfer_fscore(pred_aligned, gt_pc)

        if cd_tmp < best_cd:
            best_cd = cd_tmp
            best = (R_icp @ R0, t_icp)

    return best

def apply_icp_to_mesh(mesh, R, t, device):
    """
    Apply ICP transform (computed in normalized space)
    to mesh vertices and return transformed mesh.
    """
    mesh_out = copy.deepcopy(mesh)

    V = torch.from_numpy(mesh_out.vertices.astype(np.float32)).to(device)[None]
    V = normalize_minmax(V) @ R.mT + t.squeeze(-1).unsqueeze(1)

    mesh_out.vertices = V.squeeze(0).cpu().numpy()
    return mesh_out


# @torch.no_grad()
# def icp_rigid(src: torch.Tensor, dst: torch.Tensor, max_iters: int, trim_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
#     src_t = src.clone()
#     R_acc = torch.eye(3, device=DEVICE)[None]
#     t_acc = torch.zeros((1, 3, 1), device=DEVICE)

#     for _ in range(max_iters):
#         knn = knn_points(src_t, dst, K=1)
#         nn = dst.gather(1, knn.idx.expand(-1, -1, 3))
#         d = torch.sqrt(knn.dists.squeeze(-1))

#         k = max(1, int(trim_ratio * d.shape[1]))
#         thresh = torch.topk(d, k, largest=False).values[:, -1]
#         mask = d <= thresh.unsqueeze(-1)

#         src_in = src_t[mask].view(1, -1, 3)
#         nn_in = nn[mask].view(1, -1, 3)

#         # if trimming leaves too few points, bail
#         if src_in.shape[1] < 10:
#             break

#         R, t = compute_rigid_transform(src_in, nn_in)
#         src_t = src_t @ R.mT + t.squeeze(-1).unsqueeze(1)

#         R_acc = R @ R_acc
#         t_acc = R @ t_acc + t

#     return R_acc, t_acc

# @torch.no_grad()
# def icp_rigid_multi_angle(pred_pc, gt_pc, max_iters, trim_ratio):
#     """
#     Try 4 fixed Z rotations before ICP.
#     Return best transform (lowest CD after ICP).
#     """

#     R_candidates = build_fixed_z_rotations(pred_pc.device)

#     best = None
#     best_cd = 1e9

#     for R0 in R_candidates:
#         R0 = R0.unsqueeze(0)

#         pred_rot = pred_pc @ R0.mT

#         R_icp, t_icp = icp_rigid(
#             pred_rot,
#             gt_pc,
#             max_iters=max_iters,
#             trim_ratio=trim_ratio
#         )

#         pred_aligned = pred_rot @ R_icp.mT + t_icp.squeeze(-1).unsqueeze(1)

#         cd_tmp, _ = chamfer_fscore(pred_aligned, gt_pc)

#         if cd_tmp < best_cd:
#             best_cd = cd_tmp
#             best = (R_icp @ R0, t_icp)

#     return best


# ======================================================
# Metrics
# ======================================================
# @torch.no_grad()
# def chamfer_fscore(p1: torch.Tensor, p2: torch.Tensor, fscore_thresh_ratio: float) -> Tuple[float, float]:
#     d12 = torch.sqrt(knn_points(p1, p2, K=1).dists.squeeze(-1))
#     d21 = torch.sqrt(knn_points(p2, p1, K=1).dists.squeeze(-1))

#     cd = d12.mean() + d21.mean()

#     bbox = torch.norm(p2.max(1).values - p2.min(1).values, dim=1)  # (1,)
#     thresh = fscore_thresh_ratio * bbox  # (1,)

#     p = (d12 < thresh.unsqueeze(-1)).float().mean()
#     r = (d21 < thresh.unsqueeze(-1)).float().mean()
#     f1 = 2 * p * r / (p + r + 1e-8)

#     return float(cd), float(f1)


@torch.no_grad()
def chamfer_fscore(p1, p2, thresh_abs=0.1):
    d12 = torch.sqrt(knn_points(p1, p2, K=1).dists.squeeze(-1))
    d21 = torch.sqrt(knn_points(p2, p1, K=1).dists.squeeze(-1))

    cd = d12.mean() + d21.mean()

    thresh = torch.tensor([thresh_abs], device=p1.device)

    p = (d12 < thresh.unsqueeze(-1)).float().mean()
    r = (d21 < thresh.unsqueeze(-1)).float().mean()

    f1 = 2 * p * r / (p + r + 1e-8)

    return float(cd), float(f1)

def build_fixed_z_rotations(device):
    """
    Returns 4 rotation matrices:
    0°, 90°, 180°, 270° around Z axis
    """
    angles = torch.tensor([0, 90, 180, 270], device=device, dtype=torch.float32)
    angles = torch.deg2rad(angles)

    R_all = []
    for a in angles:
        c = torch.cos(a)
        s = torch.sin(a)

        R = torch.tensor([
            [ c, -s, 0],
            [ s,  c, 0],
            [ 0,  0, 1],
        ], device=device, dtype=torch.float32)

        R_all.append(R)

    return torch.stack(R_all, dim=0)  # (4,3,3)



# ======================================================
# Rendering (headless-safe via pyrender)
# ======================================================
def render_mesh(mesh: trimesh.Trimesh, out_path: str, render_size: int):
    scene = pyrender.Scene(
        bg_color=[1, 1, 1, 1],
        ambient_light=[0.7, 0.7, 0.7],
    )
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))

    cam_pose = np.eye(4)
    cam_pose[2, 3] = 3.0
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
    scene.add(camera, pose=cam_pose)

    # slightly brighter + extra light to avoid “dark” complaint
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=6.0), pose=cam_pose)
    cam_pose2 = cam_pose.copy()
    cam_pose2[0, 3] = 1.0
    cam_pose2[1, 3] = 1.0
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=cam_pose2)

    r = pyrender.OffscreenRenderer(render_size, render_size)
    color, _ = r.render(scene)
    imageio.imwrite(out_path, color)
    r.delete()

def render_compare_with_input(
    input_img_pil,
    mesh_gt,
    mesh_pred,
    out_path,
    render_size
):
    """
    Output image layout:
    [ Input Image | GT Render | Pred Render ]
    """

    # ---------- Render GT ----------
    tmp_gt = "/tmp/_tmp_gt.png"
    render_mesh(mesh_gt, tmp_gt, render_size)
    img_gt = imageio.imread(tmp_gt)

    # ---------- Render Pred ----------
    tmp_pr = "/tmp/_tmp_pr.png"
    render_mesh(mesh_pred, tmp_pr, render_size)
    img_pr = imageio.imread(tmp_pr)

    # ---------- Prepare Input ----------
    input_img = np.array(input_img_pil)

    # Resize input to match render size
    input_img = np.array(
        Image.fromarray(input_img).resize(
            (render_size, render_size),
            Image.BILINEAR
        )
    )

    # Ensure 3 channel
    if input_img.ndim == 2:
        input_img = np.stack([input_img]*3, axis=-1)

    if input_img.shape[-1] == 4:
        input_img = input_img[..., :3]

    # ---------- Concat ----------
    final = np.concatenate(
        [input_img, img_gt, img_pr],
        axis=1
    )

    imageio.imwrite(out_path, final)


def render_side_by_side(mesh_gt: trimesh.Trimesh, mesh_pred: trimesh.Trimesh, out_path: str, render_size: int):
    def render_one(m: trimesh.Trimesh):
        tmp = "/tmp/_tmp_render.png"
        render_mesh(m, tmp, render_size)
        return imageio.imread(tmp)

    img_gt = render_one(mesh_gt)
    img_pr = render_one(mesh_pred)
    imageio.imwrite(out_path, np.concatenate([img_gt, img_pr], axis=1))


# ======================================================
# Inference (matches your working run_triposg)
# ======================================================
@torch.no_grad()
def infer_parts(
    pipe: PartCrafterPipeline,
    img_pil: Image.Image,
    num_parts: int,
    seed: int,
    num_tokens: int,
    num_inference_steps: int,
    guidance_scale: float,
    max_num_expanded_coords: int,
    use_flash_decoder: bool,
) -> List[Optional[trimesh.Trimesh]]:
    out = pipe(
        image=[img_pil] * num_parts,
        attention_kwargs={"num_parts": num_parts},
        num_tokens=num_tokens,
        generator=torch.Generator(device=pipe.device).manual_seed(seed),
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        max_num_expanded_coords=max_num_expanded_coords,
        use_flash_decoder=use_flash_decoder,
    ).meshes
    return out


# ======================================================
# Per-sample eval
# ======================================================
# def eval_one_uid(
#     uid: str,
#     sample_dir: str,
#     image_name: str,
#     gt_glbs_dir: str,
#     out_dir: str,
#     pipe: PartCrafterPipeline,
#     max_num_parts: int,
#     seed: int,
#     num_tokens: int,
#     num_inference_steps: int,
#     guidance_scale: float,
#     max_num_expanded_coords: int,
#     use_flash_decoder: bool,
#     num_icp: int,
#     num_eval: int,
#     icp_max_iters: int,
#     trim_ratio: float,
#     fscore_thresh_ratio: float,
#     render_size: int,
#     rotation: bool,
# ):
#     os.makedirs(out_dir, exist_ok=True)

#     # 1) load image + num_parts
#     img_path = os.path.join(sample_dir, image_name)
#     img_pil = safe_load_image(img_path)
#     num_parts = read_num_parts(sample_dir, max_num_parts)

#     # 2) inference
#     t0 = time.time()
#     part_meshes = infer_parts(
#         pipe=pipe,
#         img_pil=img_pil,
#         num_parts=num_parts,
#         seed=seed,
#         num_tokens=num_tokens,
#         num_inference_steps=num_inference_steps,
#         guidance_scale=guidance_scale,
#         max_num_expanded_coords=max_num_expanded_coords,
#         use_flash_decoder=use_flash_decoder,
#     )
#     infer_sec = time.time() - t0

#     # 3) compose pred
#     pred = safe_compose_meshes(part_meshes)
#     if pred is None:
#         raise RuntimeError("no valid predicted mesh")

#     # 4) gt
#     gt = load_gt_mesh(gt_glbs_dir, uid)

#     # 5) save raw meshes (for debugging / later inspection)
#     pred.export(os.path.join(out_dir, "pred.glb"))
#     gt.export(os.path.join(out_dir, "gt.glb"))

#     # 6) metrics (min-max normalized + rigid ICP)
#     pred_pc = normalize_minmax(trimesh_to_pc(pred, num_icp))
#     gt_pc   = normalize_minmax(trimesh_to_pc(gt,   num_icp))

#     # if args.rotations:
#     #     R, t = icp_rigid_multi_angle(
#     #         pred_pc,
#     #         gt_pc,
#     #         max_iters=icp_max_iters,
#     #         trim_ratio=trim_ratio
#     #     )
#     # else:
#     #     R, t = icp_rigid(pred_pc, gt_pc, max_iters=icp_max_iters, trim_ratio=trim_ratio)

#     if not rotation:
#         R,t = icp(pred_pc, gt_pc)
#     else:
#         R, t = icp_rigid_multi_angle(
#             pred_pc,
#             gt_pc,
#             # max_iters=ICP,
#             # trim_ratio=trim_ratio
#         )


#     pred_eval = normalize_minmax(trimesh_to_pc(pred, num_eval))
#     gt_eval   = normalize_minmax(trimesh_to_pc(gt,   num_eval))
#     pred_eval = pred_eval @ R.mT + t.squeeze(-1).unsqueeze(1)

#     pred_eval.export(os.path.join(out_dir, "pred_icp.glb"))
#     gt_eval.export(os.path.join(out_dir, "gt_icp.glb"))

#     cd, f1 = chamfer_fscore(pred_eval, gt_eval, thresh_abs=FSCORE_THRESH)
#     if len(part_meshes) == 1:
#         ious = [0.0]
#     else:
#         ious = compute_IoU_for_scene(part_meshes, return_type='iou_list')
#     metrics = {
#         "uid": uid,
#         "num_parts": int(num_parts),
#         "chamfer_distance": float(cd),
#         "fscore": float(f1),
#         "iou_list": ious,
#         "iou_mean": np.mean(ious),
#         "infer_sec": float(infer_sec),
#         "num_icp_points": int(num_icp),
#         "num_eval_points": int(num_eval),
#         "icp_iters": int(ICP_ITERS),
#         "trim_ratio": float(trim_ratio),
#         "fscore_thresh_ratio": float(FSCORE_THRESH),
#         "seed": int(seed),
#         "num_tokens": int(num_tokens),
#         "num_inference_steps": int(num_inference_steps),
#         "guidance_scale": float(guidance_scale),
#         "max_num_expanded_coords": int(max_num_expanded_coords),
#         "use_flash_decoder": bool(use_flash_decoder),
#     }

#     with open(os.path.join(out_dir, f"metrics_{DATE_STR}.json"), "w") as f:
#         json.dump(metrics, f, indent=2)

#     # 7) visualization in the SAME normalized+aligned space (so it matches metrics)
#     pred_vis = copy.deepcopy(pred_eval)
#     Vp = torch.from_numpy(pred_vis.vertices.astype(np.float32)).to(DEVICE)[None]
#     Vp = normalize_minmax(Vp) @ R.mT + t.squeeze(-1).unsqueeze(1)
#     pred_vis.vertices = Vp.squeeze(0).cpu().numpy()

#     gt_vis = copy.deepcopy(gt_eval)
#     Vg = torch.from_numpy(gt_vis.vertices.astype(np.float32)).to(DEVICE)[None]
#     Vg = normalize_minmax(Vg)
#     gt_vis.vertices = Vg.squeeze(0).cpu().numpy()

#     pred_vis.export(os.path.join(out_dir, "pred_aligned_norm.glb"))

#     render_mesh(gt_vis, os.path.join(out_dir, "gt.png"), render_size=render_size)
#     render_mesh(pred_vis, os.path.join(out_dir, "pred.png"), render_size=render_size)
#     render_side_by_side(gt_vis, pred_vis, os.path.join(out_dir, "gt_vs_pred.png"), render_size=render_size)

#     return metrics

def eval_one_uid(
    uid,
    sample_dir,
    image_name,
    gt_glbs_dir,
    out_dir,
    pipe,
    max_num_parts,
    seed,
    num_tokens,
    num_inference_steps,
    guidance_scale,
    max_num_expanded_coords,
    use_flash_decoder,
    num_icp,
    num_eval,
    icp_max_iters,
    trim_ratio,
    fscore_thresh_ratio,
    render_size,
    rotation,
):
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------
    # Load conditioning image
    # ---------------------------
    img_path = os.path.join(sample_dir, image_name)
    img_pil = safe_load_image(img_path)

    num_parts = read_num_parts(sample_dir, max_num_parts)

    # ---------------------------
    # Inference
    # ---------------------------
    t0 = time.time()
    part_meshes = infer_parts(
        pipe=pipe,
        img_pil=img_pil,
        num_parts=num_parts,
        seed=seed,
        num_tokens=num_tokens,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        max_num_expanded_coords=max_num_expanded_coords,
        use_flash_decoder=use_flash_decoder,
    )
    infer_sec = time.time() - t0

    pred = safe_compose_meshes(part_meshes)
    if pred is None:
        raise RuntimeError("No valid predicted mesh")

    gt = load_gt_mesh(gt_glbs_dir, uid)

    # ---------------------------
    # Save RAW meshes
    # ---------------------------
    pred.export(os.path.join(out_dir, "pred.glb"))
    gt.export(os.path.join(out_dir, "gt.glb"))

    # ---------------------------
    # ICP METRIC SPACE
    # ---------------------------
    pred_pc = normalize_minmax(trimesh_to_pc(pred, num_icp))
    gt_pc   = normalize_minmax(trimesh_to_pc(gt,   num_icp))

    if rotation:
        R, t = icp_rigid_multi_angle(pred_pc, gt_pc)
    else:
        R, t = icp(pred_pc, gt_pc)

    # ---------------------------
    # Metric evaluation
    # ---------------------------
    pred_eval = normalize_minmax(trimesh_to_pc(pred, num_eval))
    gt_eval   = normalize_minmax(trimesh_to_pc(gt,   num_eval))

    pred_eval = pred_eval @ R.mT + t.squeeze(-1).unsqueeze(1)

    cd, f1 = chamfer_fscore(pred_eval, gt_eval)

    # ---------------------------
    # IoU
    # ---------------------------
    if len(part_meshes) == 1:
        ious = [0.0]
    else:
        ious = compute_IoU_for_scene(part_meshes, return_type="iou_list")

    # ---------------------------
    # ROI-ICP MESH EXPORT
    # ---------------------------
    pred_roicp = apply_icp_to_mesh(pred, R, t, DEVICE)
    gt_norm = apply_icp_to_mesh(gt, torch.eye(3, device=DEVICE)[None],
                                torch.zeros((1,3,1), device=DEVICE), DEVICE)

    pred_roicp.export(os.path.join(out_dir, f"{uid}_roicp.glb"))
    gt_norm.export(os.path.join(out_dir, f"{uid}_gt_norm.glb"))

    # ---------------------------
    # Rendering
    # ---------------------------
    render_mesh(gt_norm,
                os.path.join(out_dir, "gt.png"),
                render_size)

    render_mesh(pred_roicp,
                os.path.join(out_dir, "pred_roicp.png"),
                render_size)

    # render_side_by_side(
    #     gt_norm,
    #     pred_roicp,
    #     os.path.join(out_dir, "gt_vs_pred_roicp.png"),
    #     render_size
    # )
    render_compare_with_input(
        img_pil,
        gt_norm,
        pred_roicp,
        os.path.join(out_dir, "input_gt_pred.png"),
        render_size
    )


    # ---------------------------
    # Metrics save
    # ---------------------------
    metrics = {
        "uid": uid,
        "num_parts": int(num_parts),
        "chamfer_distance": float(cd),
        "fscore": float(f1),
        "iou_mean": float(np.mean(ious)),
        "iou_list": ious,
        "infer_sec": float(infer_sec),
    }

    with open(os.path.join(out_dir, f"metrics_{DATE_STR}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics



# ======================================================
# Main
# ======================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CONFIG.keys()))
    parser.add_argument("--seed", type=int, default=0)

    # inference args (match your working example defaults)
    parser.add_argument("--num_tokens", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--max_num_expanded_coords", type=int, default=int(1e9))
    parser.add_argument("--use_flash_decoder", action="store_true")
    parser.add_argument("--rotations", action="store_true")

    # dataset/parts
    parser.add_argument("--max_num_parts", type=int, default=MAX_NUM_PARTS_DEFAULT)

    # metrics
    parser.add_argument("--num_icp", type=int, default=NUM_ICP_DEFAULT)
    parser.add_argument("--num_eval", type=int, default=NUM_EVAL_DEFAULT)
    parser.add_argument("--icp_max_iters", type=int, default=ICP_ITERS)
    parser.add_argument("--trim_ratio", type=float, default=TRIM_RATIO)
    parser.add_argument("--fscore_thresh_ratio", type=float, default=FSCORE_THRESH)


    # rendering
    parser.add_argument("--render_size", type=int, default=RENDER_SIZE_DEFAULT)

    # control
    parser.add_argument("--limit", type=int, default=-1, help="For quick test. -1 = all.")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    cfg = DATASET_CONFIG[args.dataset]
    dataset_dir = cfg["dataset_dir"]
    output_dir = cfg["output_dir"]
    image_name = cfg["image_name"]
    gt_glbs_dir = cfg["gt_glbs_dir"]

    # outputs
    vis_root = os.path.join(output_dir, f"vis_samples_{DATE_STR}")
    os.makedirs(vis_root, exist_ok=True)
    avg_path = os.path.join(output_dir, f"metrics_avg_{DATE_STR}.json")
    partial_jsonl_path = os.path.join(output_dir, f"partial_metrics_{DATE_STR}.json")


    # # best_10
    # best_10 = []
    # best_cd_highest = None
    # # worst_10
    # worst_10 = []
    # worst_cd_lowest = None


    # samples (filter by test_id if provided)
    sample_dirs = find_samples(dataset_dir, image_name)
    # filter extra preprocessed
    if args.dataset == "Objaverse-LGM":
        ids = {
            os.path.splitext(os.path.basename(p))[0]
            for p in glob(os.path.join(gt_glbs_dir, "**", "*.glb"), recursive=True)
        }
        sample_dirs = [d for d in sample_dirs if os.path.basename(d) in ids]

    if args.test:
        if cfg["test_id"] is not None:
            ids = load_test_ids(cfg["test_id"])
            sample_dirs = [d for d in sample_dirs if os.path.basename(d) in ids]
    
    # skip existing
    print("Before skipping: ", len(sample_dirs))
    sample_dirs = [
        d for d in sample_dirs
        if not os.path.exists(os.path.join(vis_root, os.path.basename(d)))
    ]
    print("After skipping: ", len(sample_dirs))


    if args.limit > 0:
        sample_dirs = sample_dirs[: args.limit]

    print(f"Evaluating {len(sample_dirs)} samples ({args.dataset})")
    print(f"Output vis_root: {vis_root}")

    # ensure weights exist (same as official script)
    partcrafter_weights_dir = "pretrained_weights/PartCrafter"
    snapshot_download(repo_id="wgsxm/PartCrafter", local_dir=partcrafter_weights_dir)

    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    pipe: PartCrafterPipeline = PartCrafterPipeline.from_pretrained(partcrafter_weights_dir).to(DEVICE, dtype)

    all_metrics = []
    n_ok = 0
    n_fail = 0
    t_start = time.time()
    partial_results = []
    counter = 0
    valid_ious = []

    for d in tqdm(sample_dirs, desc="Eval"):
        uid = os.path.basename(d)
        out_dir = os.path.join(vis_root, uid)
        print(out_dir)
        try:
            m = eval_one_uid(
                uid=uid,
                sample_dir=d,
                image_name=image_name,
                gt_glbs_dir=gt_glbs_dir,
                out_dir=out_dir,
                pipe=pipe,
                max_num_parts=args.max_num_parts,
                seed=args.seed,
                num_tokens=args.num_tokens,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                max_num_expanded_coords=args.max_num_expanded_coords,
                use_flash_decoder=args.use_flash_decoder,
                num_icp=args.num_icp,
                num_eval=args.num_eval,
                icp_max_iters=args.icp_max_iters,
                trim_ratio=args.trim_ratio,
                fscore_thresh_ratio=args.fscore_thresh_ratio,
                render_size=args.render_size,
                rotation=args.rotations,
            )
            all_metrics.append(m)
            partial_results.append(m)
            if m["num_parts"] > 1:
                valid_ious.append(m["iou_mean"])
            n_ok += 1
            counter += 1

        except Exception as e:
            n_fail += 1
            # Keep failure visible but continue
            print(f"[FAIL] {uid}: {e}")

        # torch.cuda.empty_cache()
        # gc.collect()
        

        # 🔥 SAVE EVERY 10 SAMPLES
        if counter % SAVE_EVERY == 0:
            for r in partial_results:
                append_jsonl(partial_jsonl_path, r)
            partial_results.clear()
            


    # flush leftovers
    for r in partial_results:
        append_jsonl(partial_jsonl_path, r)

    print(f"✅ Partial results saved to:\n{partial_jsonl_path}")


    # avg metrics
    if n_ok > 0:
        cds = [m["chamfer_distance"] for m in all_metrics]
        fs  = [m["fscore"] for m in all_metrics]
        # ious = m["iou_list"]
        mean_cd = float(np.mean(cds))


        # if len(best_10) < 10:
        #     best_10.append(dict(uid: {
        #         "cds": cds,
        #         "avg_cd": mean_cd,
        #         "fscore": fs,
        #         "avg_cd": float(np.mean(fs))
        #     })) 
        #     if best_cd_highest is None:
        #         best_cd_highest = (mean_cd, uid)
        #     elif mean_cd > best_cd_highest[0]:
        #         best_cd_highest = (mean_cd, uid)
        # elif mean_cd < best_cd_highest[0]:
            


        
        # if len(worst_10) < 10:
        #     worst_10.append(dict(uid: {
        #         "cds": cds,
        #         "avg_cd": float(np.mean(cds)),
        #         "fscore": fs,
        #         "avg_cd": float(np.mean(fs))
        #     })) 
        # else:

        avg = {
            "dataset": args.dataset,
            "n_total": len(sample_dirs),
            "n_ok": n_ok,
            "n_fail": n_fail,
            "avg_chamfer_distance": float(np.mean(cds)),
            "avg_fscore": float(np.mean(fs)),
            # "avg_iou": float(np.mean(ious)), 
            "avg_iou": float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0,
            "median_chamfer_distance": float(np.median(cds)),
            "median_fscore": float(np.median(fs)),
            "settings": {
                "num_icp": args.num_icp,
                "num_eval": args.num_eval,
                "icp_max_iters": args.icp_max_iters,
                "trim_ratio": args.trim_ratio,
                "fscore_thresh_ratio": args.fscore_thresh_ratio,
                "max_num_parts": args.max_num_parts,
                "num_tokens": args.num_tokens,
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale,
                "use_flash_decoder": bool(args.use_flash_decoder),
            },
            "elapsed_min": float((time.time() - t_start) / 60.0),
        }
        with open(avg_path, "w") as f:
            json.dump(avg, f, indent=2)
        print(f"✅ Saved avg metrics: {avg_path}")
    else:
        print("❌ No successful samples; avg metrics not written.")


if __name__ == "__main__":
    main()
