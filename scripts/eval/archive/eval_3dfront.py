# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# """
# MIDI-safe evaluation for 3D-FRONT (scene-level).

# - Uses explicit test split (test_scene.txt)
# - Dense surface sampling (204,800)
# - Scene + object-normalized metrics
# - CPU-only metrics (no cuSOLVER crashes)
# - FAISS / sklearn KNN
# - torchrun sharding support
# - Resume-safe JSONL output
# """

# import argparse
# import os
# import sys
# import json
# import time
# import gc
# from glob import glob
# from typing import Dict, Any, Tuple

# import numpy as np
# import torch
# import trimesh
# from PIL import Image
# from tqdm import tqdm
# from accelerate.utils import set_seed

# # ------------------------------------------------------------------
# # Project imports
# # ------------------------------------------------------------------
# PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from src.utils.data_utils import get_colored_mesh_composition
# from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

# # RMBG optional
# from src.utils.image_utils import prepare_image
# from src.models.briarmbg import BriaRMBG


# # ------------------------------------------------------------------
# # Paths
# # ------------------------------------------------------------------
# # TEST_ID_PATH = "/scratch3/qin017/dataset/partgen/raw/3dfront/test_scene.txt"


# # ================================================================
# # Utilities
# # ================================================================
# def load_test_ids(path: str) -> set:
#     with open(path, "r") as f:
#         return set(l.strip() for l in f if l.strip())


# def safe_load_image(path: str) -> Image.Image:
#     return Image.open(path).convert("RGB")


# # def safe_sample_surface(mesh_scene, n: int) -> np.ndarray:
# #     if isinstance(mesh_scene, trimesh.Scene):
# #         try:
# #             mesh_scene = mesh_scene.dump(concatenate=True)
# #         except Exception:
# #             geoms = [g for g in mesh_scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
# #             mesh_scene = trimesh.util.concatenate(geoms)

# #     try:
# #         pts, _ = trimesh.sample.sample_surface(mesh_scene, n)
# #         return pts.astype(np.float32)
# #     except Exception:
# #         v = np.asarray(mesh_scene.vertices, dtype=np.float32)
# #         if v.shape[0] >= n:
# #             return v[:n]
# #         reps = int(np.ceil(n / v.shape[0]))
# #         return np.tile(v, (reps, 1))[:n]


# # def safe_sample_surface(mesh_scene, n: int, chunk: int = 8192) -> np.ndarray:
# #     # ---- FIX 1: replace deprecated + OOM-prone dump() ----
# #     if isinstance(mesh_scene, trimesh.Scene):
# #         try:
# #             mesh_scene = mesh_scene.to_geometry()
# #         except Exception:
# #             geoms = [
# #                 g for g in mesh_scene.geometry.values()
# #                 if isinstance(g, trimesh.Trimesh)
# #             ]
# #             mesh_scene = trimesh.util.concatenate(geoms)

# #     # ---- FIX 2: chunked sampling to avoid large allocations ----
# #     try:
# #         pts_all = []
# #         remaining = n
# #         while remaining > 0:
# #             k = min(chunk, remaining)
# #             pts, _ = trimesh.sample.sample_surface(mesh_scene, k)
# #             pts_all.append(pts)
# #             remaining -= k
# #         return np.concatenate(pts_all, axis=0).astype(np.float32)

# #     except Exception:
# #         # fallback: repeat vertices
# #         v = np.asarray(mesh_scene.vertices, dtype=np.float32)
# #         if v.shape[0] >= n:
# #             return v[:n]
# #         reps = int(np.ceil(n / v.shape[0]))
# #         return np.tile(v, (reps, 1))[:n]

# def safe_sample_surface(mesh_scene, n: int) -> np.ndarray:
#     m = mesh_scene
#     if isinstance(m, trimesh.Scene):
#         # ✅ exact same logic as your working PartVerse eval
#         m = m.to_geometry()

#     try:
#         pts, _ = trimesh.sample.sample_surface(m, n)
#         return pts.astype(np.float32)
#     except Exception:
#         v = np.asarray(getattr(m, "vertices", None))
#         if v is None or v.size == 0:
#             return np.zeros((n, 3), dtype=np.float32)
#         v = v.astype(np.float32)
#         if v.shape[0] >= n:
#             return v[:n]
#         reps = int(np.ceil(n / v.shape[0]))
#         return np.tile(v, (reps, 1))[:n]


# # ================================================================
# # FAISS / sklearn KNN
# # ================================================================
# def _try_import_faiss():
#     try:
#         import faiss
#         return faiss
#     except Exception:
#         return None


# def knn_1nn_dist2(src: np.ndarray, dst: np.ndarray, use_faiss: bool) -> np.ndarray:
#     if use_faiss:
#         faiss = _try_import_faiss()
#         if faiss is not None:
#             index = faiss.IndexFlatL2(3)
#             index.add(dst)
#             D, _ = index.search(src, 1)
#             return D[:, 0].astype(np.float32)

#     from sklearn.neighbors import NearestNeighbors
#     nn = NearestNeighbors(n_neighbors=1).fit(dst)
#     D, _ = nn.kneighbors(src)
#     return (D[:, 0] ** 2).astype(np.float32)


# # ================================================================
# # ICP (CPU)
# # ================================================================
# def compute_rigid_transform(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
#     At = torch.from_numpy(A).double()
#     Bt = torch.from_numpy(B).double()

#     cA = At.mean(0, keepdim=True)
#     cB = Bt.mean(0, keepdim=True)

#     AA = At - cA
#     BB = Bt - cB

#     H = AA.t() @ BB
#     U, _, Vt = torch.linalg.svd(H, full_matrices=False)
#     R = Vt.t() @ U.t()

#     if torch.det(R) < 0:
#         Vt[-1, :] *= -1
#         R = Vt.t() @ U.t()

#     t = cB - cA @ R.t()
#     return R.float().numpy(), t.float().numpy()


# def icp_cpu(src_full, dst_full, iters, subsample, use_faiss):
#     if src_full.shape[0] > subsample:
#         idx = np.random.choice(src_full.shape[0], subsample, replace=False)
#         src = src_full[idx]
#     else:
#         src = src_full.copy()

#     R_tot = np.eye(3, dtype=np.float32)
#     t_tot = np.zeros((1, 3), dtype=np.float32)
#     src_curr = src.copy()

#     prev_err = 1e9
#     for _ in range(iters):
#         d2 = knn_1nn_dist2(src_curr, dst_full, use_faiss)
#         nn = dst_full[np.argmin(
#             np.linalg.norm(src_curr[:, None] - dst_full[None], axis=2), axis=1
#         )]
#         R, t = compute_rigid_transform(src_curr, nn)
#         src_curr = src_curr @ R.T + t
#         R_tot = R @ R_tot
#         t_tot = t @ R_tot.T + t_tot
#         err = np.mean(np.linalg.norm(src_curr - nn, axis=1))
#         if abs(prev_err - err) < 1e-5:
#             break
#         prev_err = err

#     return src_full @ R_tot.T + t_tot


# # ================================================================
# # Metrics
# # ================================================================
# def normalize_points(x):
#     mn = x.min(0, keepdims=True)
#     mx = x.max(0, keepdims=True)
#     scale = np.maximum(mx - mn, 1e-8)
#     return 1.9 * (x - mn) / scale - 0.95


# def chamfer_fscore(pred, gt, thresh, use_faiss):
#     d2_p2g = knn_1nn_dist2(pred, gt, use_faiss)
#     d2_g2p = knn_1nn_dist2(gt, pred, use_faiss)
#     cd = float(d2_p2g.mean() + d2_g2p.mean())

#     t2 = thresh ** 2
#     p = float((d2_p2g < t2).mean())
#     r = float((d2_g2p < t2).mean())
#     f = 0.0 if p + r < 1e-8 else 2 * p * r / (p + r)
#     return cd, f


# def bbox_iou(pred, gt):
#     pmin, pmax = pred.min(0), pred.max(0)
#     gmin, gmax = gt.min(0), gt.max(0)
#     inter = np.maximum(0, np.minimum(pmax, gmax) - np.maximum(pmin, gmin))
#     iv = np.prod(inter)
#     pv = np.prod(pmax - pmin)
#     gv = np.prod(gmax - gmin)
#     return float(iv / max(pv + gv - iv, 1e-8))


# # ================================================================
# # IO helpers
# # ================================================================
# def append_jsonl(path, obj):
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     with open(path, "a") as f:
#         f.write(json.dumps(obj) + "\n")


# def load_done(path):
#     if not os.path.exists(path):
#         return set()
#     with open(path) as f:
#         return {json.loads(l)["image"] for l in f if "image" in l}


# # ================================================================
# # Main
# # ================================================================
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset_dir", required=True)
#     parser.add_argument("--output_dir", required=True)
#     parser.add_argument("--tag", default=None)
#     parser.add_argument("--image_name", default="rendering_0000.png")
#     parser.add_argument("--max_num_parts", type=int, default=8)
#     parser.add_argument("--surface_samples", type=int, default=204800)
#     parser.add_argument("--icp_iters", type=int, default=30)
#     parser.add_argument("--icp_subsample", type=int, default=4096)
#     parser.add_argument("--fscore_thresh", type=float, default=0.01)
#     parser.add_argument("--use_faiss", action="store_true")
#     parser.add_argument("--use_rmbg", action="store_true")
#     parser.add_argument("--shard", action="store_true")
#     parser.add_argument("--seed", type=int, default=0)
#     args = parser.parse_args()

#     set_seed(args.seed)

#     rank = int(os.environ.get("RANK", 0))
#     world = int(os.environ.get("WORLD_SIZE", 1))
#     local_rank = int(os.environ.get("LOCAL_RANK", 0))

#     if torch.cuda.is_available():
#         torch.cuda.set_device(local_rank)
#         device = f"cuda:{local_rank}"
#         dtype = torch.float16
#     else:
#         device = "cpu"
#         dtype = torch.float32

#     # test_ids = load_test_ids(TEST_ID_PATH)

#     sample_dirs = [
#         os.path.dirname(p)
#         for p in glob(os.path.join(args.dataset_dir, "**", args.image_name), recursive=True)
#         # if os.path.basename(os.path.dirname(p)) in test_ids
#     ]

#     if args.shard and world > 1:
#         sample_dirs = sample_dirs[rank::world]

#     tag = args.tag or time.strftime("%Y%m%d_%H_%M_%S")
#     out_dir = os.path.join(args.output_dir, tag, f"rank{rank}")
#     os.makedirs(out_dir, exist_ok=True)
#     jsonl = os.path.join(out_dir, "metrics_partial.jsonl")
#     done = load_done(jsonl)

#     pipe = PartCrafterPipeline.from_pretrained(
#         "pretrained_weights/PartCrafter"
#     ).to(device, dtype)

#     for d in tqdm(sample_dirs, desc=f"[Rank {rank}] Evaluating"):
#         uid = os.path.basename(d)
#         if uid in done:
#             continue

#         # try:
#         img = safe_load_image(os.path.join(d, args.image_name))
#         print(np.load(os.path.join(d, "points.npy"), allow_pickle=True).item().keys())
#         gt = np.load(os.path.join(d, "points.npy"), allow_pickle=True).item()["object"]["surface_points"]
#         num_parts = min(
#             args.max_num_parts,
#             json.load(open(os.path.join(d, "num_parts.json")))["num_parts"]
#         )

#         meshes = pipe(
#             image=[img] * num_parts,
#             attention_kwargs={"num_parts": num_parts},
#         ).meshes

#         merged = get_colored_mesh_composition(meshes)
#         pred = safe_sample_surface(merged, args.surface_samples)
#         del merged
#         gt = gt.astype(np.float32)

#         pred_s = icp_cpu(pred, gt, args.icp_iters, args.icp_subsample, args.use_faiss)
#         cd_s, f_s = chamfer_fscore(pred_s, gt, args.fscore_thresh, args.use_faiss)
#         iou_s = bbox_iou(pred_s, gt)

#         pred_o = normalize_points(pred)
#         gt_o = normalize_points(gt)
#         pred_o = icp_cpu(pred_o, gt_o, args.icp_iters, args.icp_subsample, args.use_faiss)
#         cd_o, f_o = chamfer_fscore(pred_o, gt_o, args.fscore_thresh, args.use_faiss)
#         iou_o = bbox_iou(pred_o, gt_o)

#         append_jsonl(jsonl, {
#             "image": uid,
#             "num_parts": int(num_parts),
#             "scene_cd": cd_s,
#             "scene_fscore": f_s,
#             "scene_iou": iou_s,
#             "object_cd": cd_o,
#             "object_fscore": f_o,
#             "object_iou": iou_o,
#         })

#         # except Exception as e:
#         #     append_jsonl(jsonl, {"image": uid, "error": str(e)})

#         # finally:
#         torch.cuda.empty_cache()
#         gc.collect()

#     print(f"[Rank {rank}] Done.")


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
STRICT evaluation for 3D-FRONT (debug mode)

- NO try/except anywhere
- Hard-forced surface_samples = 65536
- Any crash is a real crash
"""

import argparse
import os
import sys
import json
import time
import gc
from glob import glob
from typing import Tuple

import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from accelerate.utils import set_seed

# ------------------------------------------------------------------
# Project imports
# ------------------------------------------------------------------
PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.data_utils import get_colored_mesh_composition
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

# ================================================================
# Constants (FORCED)
# ================================================================
SURFACE_SAMPLES = 65536  # 🔒 hard-forced, ignore CLI

# ================================================================
# Utilities (STRICT)
# ================================================================
def safe_load_image(path: str) -> Image.Image:
    assert os.path.exists(path), path
    return Image.open(path).convert("RGB")


def safe_sample_surface(mesh_scene, n: int) -> np.ndarray:
    if isinstance(mesh_scene, trimesh.Scene):
        mesh_scene = mesh_scene.to_geometry()

    assert isinstance(mesh_scene, trimesh.Trimesh)
    assert mesh_scene.vertices is not None
    assert mesh_scene.faces is not None
    assert len(mesh_scene.vertices) > 0
    assert len(mesh_scene.faces) > 0

    pts, _ = trimesh.sample.sample_surface(mesh_scene, n)
    return pts.astype(np.float32)


# ================================================================
# FAISS / sklearn KNN (STRICT)
# ================================================================
def knn_1nn_dist2(src: np.ndarray, dst: np.ndarray, use_faiss: bool) -> np.ndarray:
    assert src.dtype == np.float32 and dst.dtype == np.float32
    assert src.ndim == 2 and dst.ndim == 2
    assert src.shape[1] == 3 and dst.shape[1] == 3

    if use_faiss:
        import faiss  # crash if broken
        index = faiss.IndexFlatL2(3)
        index.add(dst)
        D, _ = index.search(src, 1)
        return D[:, 0].astype(np.float32)

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(dst)
    D, _ = nn.kneighbors(src)
    return (D[:, 0] ** 2).astype(np.float32)


# ================================================================
# ICP (INTENTIONALLY UNCHANGED — STRICT)
# ================================================================
def compute_rigid_transform(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    At = torch.from_numpy(A).double()
    Bt = torch.from_numpy(B).double()

    cA = At.mean(0, keepdim=True)
    cB = Bt.mean(0, keepdim=True)

    AA = At - cA
    BB = Bt - cB

    H = AA.t() @ BB
    U, _, Vt = torch.linalg.svd(H, full_matrices=False)
    R = Vt.t() @ U.t()

    if torch.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.t() @ U.t()

    t = cB - cA @ R.t()
    return R.float().numpy(), t.float().numpy()


def icp_cpu(src_full, dst_full, iters, subsample, use_faiss):
    if src_full.shape[0] > subsample:
        idx = np.random.choice(src_full.shape[0], subsample, replace=False)
        src = src_full[idx]
    else:
        src = src_full.copy()

    R_tot = np.eye(3, dtype=np.float32)
    t_tot = np.zeros((1, 3), dtype=np.float32)
    src_curr = src.copy()

    prev_err = 1e9
    for _ in range(iters):
        # 🔥 THIS WILL OOM IF YOU SCREW UP AGAIN — ON PURPOSE
        nn = dst_full[np.argmin(
            np.linalg.norm(src_curr[:, None] - dst_full[None], axis=2), axis=1
        )]

        R, t = compute_rigid_transform(src_curr, nn)
        src_curr = src_curr @ R.T + t
        R_tot = R @ R_tot
        t_tot = t @ R_tot.T + t_tot

        err = np.mean(np.linalg.norm(src_curr - nn, axis=1))
        del src_curr, nn, R # free memory immediately
        
        if abs(prev_err - err) < 1e-5:
            break
        prev_err = err

    return src_full @ R_tot.T + t_tot

def ck(msg: str):
    print(f"[CK] {msg}", flush=True)


# ================================================================
# Metrics
# ================================================================
def normalize_points(x):
    mn = x.min(0, keepdims=True)
    mx = x.max(0, keepdims=True)
    scale = np.maximum(mx - mn, 1e-8)
    return 1.9 * (x - mn) / scale - 0.95


def chamfer_fscore(pred, gt, thresh, use_faiss):
    d2_p2g = knn_1nn_dist2(pred, gt, use_faiss)
    d2_g2p = knn_1nn_dist2(gt, pred, use_faiss)
    cd = float(d2_p2g.mean() + d2_g2p.mean())

    t2 = thresh ** 2
    p = float((d2_p2g < t2).mean())
    r = float((d2_g2p < t2).mean())
    f = 0.0 if p + r < 1e-8 else 2 * p * r / (p + r)
    return cd, f


def bbox_iou(pred, gt):
    pmin, pmax = pred.min(0), pred.max(0)
    gmin, gmax = gt.min(0), gt.max(0)
    inter = np.maximum(0, np.minimum(pmax, gmax) - np.maximum(pmin, gmin))
    iv = np.prod(inter)
    pv = np.prod(pmax - pmin)
    gv = np.prod(gmax - gmin)
    return float(iv / max(pv + gv - iv, 1e-8))


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--image_name", default="rendering_0000.png")
    parser.add_argument("--max_num_parts", type=int, default=8)
    parser.add_argument("--icp_iters", type=int, default=15)
    parser.add_argument("--icp_subsample", type=int, default=1024)
    parser.add_argument("--fscore_thresh", type=float, default=0.01)
    parser.add_argument("--use_faiss", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    sample_dirs = [
        os.path.dirname(p)
        for p in glob(os.path.join(args.dataset_dir, "**", args.image_name), recursive=True)
    ]

    pipe = PartCrafterPipeline.from_pretrained(
        "pretrained_weights/PartCrafter"
    ).to(device, dtype)

    for d in tqdm(sample_dirs, desc="STRICT eval"):
        ck("load image")
        img = safe_load_image(os.path.join(d, args.image_name))
        print(os.path.join(d, args.image_name))
        ck("load points")
        pts_dict = np.load(os.path.join(d, "points.npy"), allow_pickle=True).item()
        gt = pts_dict["object"]["surface_points"].astype(np.float32)

        ck("pipe start")
        num_parts = min(
            args.max_num_parts,
            json.load(open(os.path.join(d, "num_parts.json")))["num_parts"]
        )
        print(f"[INFO] num_parts: {num_parts}")
        meshes = pipe(
            image=[img] * num_parts,
            attention_kwargs={"num_parts": num_parts},
        ).meshes
        ck("pipe done")

        ck("merge start")
        merged = get_colored_mesh_composition(meshes)
        ck("merge done")

        ck("sample start")
        pred = safe_sample_surface(merged, SURFACE_SAMPLES)
        ck("sample done")

        ck("icp start")
        pred_s = icp_cpu(pred, gt, args.icp_iters, args.icp_subsample, args.use_faiss)
        ck("icp done")
        # pred_s = pred

        # img = safe_load_image(os.path.join(d, args.image_name))
        # pts_dict = np.load(os.path.join(d, "points.npy"), allow_pickle=True).item()
        # gt = pts_dict["object"]["surface_points"].astype(np.float32)

        # num_parts = min(
        #     args.max_num_parts,
        #     json.load(open(os.path.join(d, "num_parts.json")))["num_parts"]
        # )

        # meshes = pipe(
        #     image=[img] * num_parts,
        #     attention_kwargs={"num_parts": num_parts},
        # ).meshes

        # merged = get_colored_mesh_composition(meshes)
        # pred = safe_sample_surface(merged, SURFACE_SAMPLES)

        # pred_s = icp_cpu(pred, gt, args.icp_iters, args.icp_subsample, args.use_faiss)
        cd_s, f_s = chamfer_fscore(pred_s, gt, args.fscore_thresh, args.use_faiss)
        iou_s = bbox_iou(pred_s, gt)

        print(d, cd_s, f_s, iou_s)

        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
