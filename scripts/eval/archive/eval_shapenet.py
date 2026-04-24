# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# """
# PartCrafter / PartVerse evaluation (OOM-safe, paper-safe)

# - Uses explicit test split (test_glb.txt)
# - Saves output.png for each sample
# - No reduction of surface sample count
# - CPU-safe rendering
# - Resume-safe
# """

# import argparse
# import os
# import sys
# import json
# import time
# import gc
# from glob import glob
# from collections import defaultdict
# from typing import Any, Dict, List

# import numpy as np
# import torch
# import trimesh
# from PIL import Image
# from tqdm import tqdm
# from torch.utils.data import Dataset, DataLoader
# from accelerate.utils import set_seed

# # -------------------------------------------------------
# # Project imports (robust)
# # -------------------------------------------------------
# PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from src.utils.data_utils import get_colored_mesh_composition
# from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
# from src.utils.image_utils import prepare_image
# from src.models.briarmbg import BriaRMBG
# from src.utils.render_utils import render_single_view

# from metrics import (
#     compute_chamfer_distance,
#     compute_fscore,
#     compute_volume_iou,
#     icp,
# )

# # -------------------------------------------------------
# # Constants
# # -------------------------------------------------------
# MAX_NUM_PARTS = 16
# SURFACE_SAMPLES = 204800
# ICP_ITERATIONS = 30

# RADIUS = 4
# IMAGE_SIZE = (1024, 1024)
# LIGHT_INTENSITY = 2.5
# NUM_ENV_LIGHTS = 36

# # -------------------------------------------------------
# # Paths
# # -------------------------------------------------------
# PARTVERSE_ROOT = "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style"
# TEST_ID_PATH = os.path.join(PARTVERSE_ROOT, "test_glb.txt")
# EVAL_ROOT = os.path.join(PARTVERSE_ROOT, "eval")

# # -------------------------------------------------------
# # Dataset
# # -------------------------------------------------------
# class ImageDataset(Dataset):
#     def __init__(self, image_paths):
#         self.image_paths = image_paths

#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         img_path = self.image_paths[idx]
#         uid = os.path.basename(os.path.dirname(img_path))

#         image = Image.open(img_path).convert("RGB")
#         data = np.load(os.path.join(os.path.dirname(img_path), "points.npy"), allow_pickle=True).item()
#         gt_pts = data["object"]["surface_points"]

#         with open(os.path.join(os.path.dirname(img_path), "num_parts.json")) as f:
#             num_parts = int(json.load(f)["num_parts"])
#         num_parts = max(1, min(MAX_NUM_PARTS, num_parts))

#         return {
#             "uid": uid,
#             "image": image,
#             "gt_pts": gt_pts,
#             "num_parts": num_parts,
#             "path": img_path,
#         }


# def collate_fn(batch):
#     return batch  # evaluate per-sample

# # -------------------------------------------------------
# # Helpers
# # -------------------------------------------------------
# def normalize_points(x):
#     mn = x.amin(dim=1, keepdim=True)
#     mx = x.amax(dim=1, keepdim=True)
#     scale = torch.where(mx - mn == 0, torch.ones_like(mx), mx - mn)
#     return 1.9 * (x - mn) / scale - 0.95


# def safe_sample_surface(mesh, n=SURFACE_SAMPLES):
#     if isinstance(mesh, trimesh.Scene):
#         mesh = mesh.to_geometry()
#     try:
#         return trimesh.sample.sample_surface(mesh, n)[0].astype(np.float32)
#     except Exception:
#         return np.asarray(mesh.vertices, dtype=np.float32)


# def save_output_render(mesh_scene, out_dir):
#     """Save output.png for qualitative inspection (CPU-safe)."""
#     try:
#         os.makedirs(out_dir, exist_ok=True)
#         m = mesh_scene
#         if isinstance(m, trimesh.Scene):
#             m = m.to_geometry()

#         img = render_single_view(
#             m,
#             radius=RADIUS,
#             image_size=IMAGE_SIZE,
#             light_intensity=LIGHT_INTENSITY,
#             num_env_lights=NUM_ENV_LIGHTS,
#             return_type="pil",
#         )
#         img.save(os.path.join(out_dir, "output.png"))
#     except Exception as e:
#         print(f"[WARN] render failed: {e}")


# # @torch.no_grad()
# # def compute_metrics(pred_mesh, gt_pts, device):
# #     pred_pts = torch.from_numpy(safe_sample_surface(pred_mesh)).to(device)
# #     gt_pts = torch.from_numpy(gt_pts.astype(np.float32)).to(device)

# #     pred_pts = pred_pts.unsqueeze(0)
# #     gt_pts = gt_pts.unsqueeze(0)

# #     pred_pts, _, _ = icp(pred_pts, gt_pts, max_iterations=ICP_ITERATIONS)

# #     cd = compute_chamfer_distance(pred_pts, gt_pts)[0]
# #     f = compute_fscore(pred_pts, gt_pts)
# #     iou = compute_volume_iou(pred_pts, gt_pts, mode="bbox")

# #     return {
# #         "scene_cd": float(cd),
# #         "scene_fscore": float(f),
# #         "scene_iou": float(iou),
# #     }

# @torch.no_grad()
# def compute_metrics(pred_mesh, gt_pts, device):
#     # always run metrics on CPU to avoid cuSOLVER failures
#     metric_device = torch.device("cpu")

#     pred_pts = torch.from_numpy(safe_sample_surface(pred_mesh)).to(metric_device)
#     gt_pts  = torch.from_numpy(gt_pts.astype(np.float32)).to(metric_device)

#     pred_pts = pred_pts.unsqueeze(0)
#     gt_pts   = gt_pts.unsqueeze(0)

#     pred_pts, _, _ = icp(pred_pts, gt_pts, max_iterations=ICP_ITERATIONS)

#     cd  = compute_chamfer_distance(pred_pts, gt_pts)[0]
#     f   = compute_fscore(pred_pts, gt_pts)
#     iou = compute_volume_iou(pred_pts, gt_pts, mode="bbox")

#     return {
#         "scene_cd": float(cd),
#         "scene_fscore": float(f),
#         "scene_iou": float(iou),
#     }


# # -------------------------------------------------------
# # Main
# # -------------------------------------------------------
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset_dir", required=True)
#     parser.add_argument("--tag", type=str, default=None)
#     parser.add_argument("--batch_size", type=int, default=1)
#     parser.add_argument("--seed", type=int, default=0)
#     args = parser.parse_args()

#     set_seed(args.seed)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     dtype = torch.float16 if device.type == "cuda" else torch.float32

#     pipe = PartCrafterPipeline.from_pretrained(
#         "pretrained_weights/PartCrafter"
#     ).to(device, dtype)

#     rmbg = BriaRMBG.from_pretrained(
#         "pretrained_weights/RMBG-1.4"
#     ).to(device).eval()

#     with open(TEST_ID_PATH) as f:
#         test_ids = set(l.strip() for l in f if l.strip())

#     image_paths = [
#         p for p in glob(os.path.join(args.dataset_dir, "**", "rendering.png"), recursive=True)
#         if os.path.basename(os.path.dirname(p)) in test_ids
#     ]

#     export_dir = os.path.join(EVAL_ROOT, args.tag or time.strftime("%Y%m%d_%H_%M_%S"))
#     os.makedirs(export_dir, exist_ok=True)

#     dataset = ImageDataset(image_paths)
#     loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

#     results = []

#     for batch in tqdm(loader, desc="Evaluating"):
#         sample = batch[0]
#         uid = sample["uid"]
#         # print(f"[RUN] {uid}")
#         # print(type(sample), sample.keys())

#         # try:
#         img_path = os.path.join(args.dataset_dir, uid, "rendering.png")
#         # img = prepare_image(img_path,rmbg_net=rmbg)
#         img = Image.open(img_path).convert("RGB")

#         num_parts = sample["num_parts"]

#         # print("Image Loaded")

#         meshes = pipe(
#             image=[img] * num_parts,
#             attention_kwargs={"num_parts": num_parts},
#         ).meshes

#         merged = get_colored_mesh_composition(meshes)

#         save_output_render(merged, os.path.join(export_dir, uid))

#         metrics = compute_metrics(merged, sample["gt_pts"], device)

#         results.append({
#             "image": uid,
#             "num_parts": num_parts,
#             **metrics,
#         })

#         torch.cuda.empty_cache()
#         gc.collect()

#         # except RuntimeError as e:
#         #     if "out of memory" in str(e):
#         #         print(f"[OOM] Skipping {uid}")
#         #         torch.cuda.empty_cache()
#         #         continue
#         #     raise e
        
#         # else except Exception as e:
#         #     print(f"[ERROR] Failed on {uid}: {e}")
#         #     continue


#     out_path = os.path.join(export_dir, "metrics_final.json")
#     with open(out_path, "w") as f:
#         json.dump({
#             "dataset": "partverse",
#             "split": "test",
#             "num_samples": len(results),
#             "per_object": results,
#         }, f, indent=2)

#     print(f"✅ Saved metrics to {out_path}")


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MIDI-safe evaluation for PartCrafter-style datasets (Objaverse / PartVerse / 3D-FRONT).

Key properties:
- MIDI protocol: dense surface sampling (default 204800), scene + object metrics, ICP, CD/F-score/BBox-IoU
- Metric computation is CPU-only (avoids cuSOLVER / GPU SVD issues)
- Uses FAISS (preferred) or sklearn NearestNeighbors for KNN (avoids O(N^2) torch.cdist stalls)
- torchrun-friendly: automatic sharding by RANK/WORLD_SIZE
- Resume-safe: writes JSONL partial results + final aggregate JSON

Assumptions per sample dir:
- rendering.png or rendering_rmbg.png
- points.npy  (expects dict["object"]["surface_points"])
- num_parts.json (expects {"num_parts": int})
"""

import argparse
import os
import sys
import json
import time
import gc
from glob import glob
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from accelerate.utils import set_seed

# ----------------- Project imports -----------------
PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.data_utils import get_colored_mesh_composition
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

# RMBG optional: default OFF because it OOMs easily on GPU
from src.utils.image_utils import prepare_image
from src.models.briarmbg import BriaRMBG

TEST_ID_PATH = "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/test_glb.txt"

def load_test_ids(path: str) -> set:
    with open(path, "r") as f:
        return set(l.strip() for l in f if l.strip())


# ============================================================
# KNN backend (FAISS preferred; sklearn fallback)
# ============================================================
def _try_import_faiss():
    try:
        import faiss  # type: ignore
        return faiss
    except Exception:
        return None


def knn_1nn_indices(src: np.ndarray, dst: np.ndarray, use_faiss: bool = True) -> np.ndarray:
    """
    Return for each src point its nearest neighbor index in dst.
    src: (N, 3) float32
    dst: (M, 3) float32
    returns: (N,) int64 indices in [0, M)
    """
    assert src.dtype == np.float32 and dst.dtype == np.float32
    assert src.ndim == 2 and dst.ndim == 2 and src.shape[1] == 3 and dst.shape[1] == 3

    if use_faiss:
        faiss = _try_import_faiss()
        if faiss is not None:
            index = faiss.IndexFlatL2(3)
            index.add(dst)  # (M, 3)
            _, I = index.search(src, 1)  # (N, 1)
            return I[:, 0].astype(np.int64)

    # sklearn fallback
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(dst)
    _, I = nn.kneighbors(src)
    return I[:, 0].astype(np.int64)


def knn_1nn_dist2(src: np.ndarray, dst: np.ndarray, use_faiss: bool = True) -> np.ndarray:
    """
    Return for each src point its squared NN distance to dst.
    src: (N, 3) float32
    dst: (M, 3) float32
    returns: (N,) float32 squared distances
    """
    assert src.dtype == np.float32 and dst.dtype == np.float32

    if use_faiss:
        faiss = _try_import_faiss()
        if faiss is not None:
            index = faiss.IndexFlatL2(3)
            index.add(dst)
            D, _ = index.search(src, 1)
            return D[:, 0].astype(np.float32)

    # sklearn fallback
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(dst)
    D, _ = nn.kneighbors(src)
    return (D[:, 0] ** 2).astype(np.float32)


# ============================================================
# MIDI-ish geometry utilities (CPU, stable)
# ============================================================
def safe_load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def safe_sample_surface(mesh_scene, n: int) -> np.ndarray:
    """
    mesh_scene can be Trimesh or Scene. Returns (n, 3) float32.
    """
    m = mesh_scene
    if isinstance(m, trimesh.Scene):
        try:
            m = m.dump(concatenate=True)
        except Exception:
            # try concatenate geometries
            geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if len(geoms) > 0:
                m = trimesh.util.concatenate(geoms)
            else:
                raise

    try:
        pts, _ = trimesh.sample.sample_surface(m, n)
        return pts.astype(np.float32)
    except Exception:
        # fallback
        v = np.asarray(getattr(m, "vertices", None))
        if v is None or v.size == 0:
            return np.zeros((n, 3), dtype=np.float32)
        # repeat vertices to size n
        v = v.astype(np.float32)
        if v.shape[0] >= n:
            return v[:n]
        reps = int(np.ceil(n / v.shape[0]))
        vv = np.tile(v, (reps, 1))[:n]
        return vv


def normalize_points_midi(x: np.ndarray) -> np.ndarray:
    """
    MIDI-style min-max normalization to approx [-0.95, 0.95] per sample.
    x: (N, 3)
    """
    mn = x.min(axis=0, keepdims=True)
    mx = x.max(axis=0, keepdims=True)
    scale = np.maximum(mx - mn, 1e-8)
    return 1.9 * (x - mn) / scale - 0.95


def compute_rigid_transform_svd(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute rigid transform R,t such that A@R + t ~ B.
    A, B: (N, 3), float32
    Returns:
        R: (3,3) float32
        t: (1,3) float32
    """
    assert A.shape == B.shape and A.shape[1] == 3
    # use torch CPU for stable svd
    At = torch.from_numpy(A).to(torch.float64)
    Bt = torch.from_numpy(B).to(torch.float64)

    centroid_A = At.mean(dim=0, keepdim=True)
    centroid_B = Bt.mean(dim=0, keepdim=True)
    AA = At - centroid_A
    BB = Bt - centroid_B

    H = AA.t().mm(BB)  # (3,3)
    U, S, Vh = torch.linalg.svd(H, full_matrices=False)
    R = Vh.t().mm(U.t())

    # fix reflection
    if torch.det(R) < 0:
        Vh[-1, :] *= -1
        R = Vh.t().mm(U.t())

    t = centroid_B - centroid_A.mm(R.t())

    R_np = R.to(torch.float32).cpu().numpy()
    t_np = t.to(torch.float32).cpu().numpy()
    return R_np, t_np


def icp_cpu(
    src_full: np.ndarray,
    dst_full: np.ndarray,
    max_iterations: int = 30,
    tol: float = 1e-5,
    icp_subsample: int = 4096,
    use_faiss: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ICP that estimates transform using a subsample (for speed),
    then you can apply it to full points.

    Returns:
      src_aligned_full: (N,3)
      R_total: (3,3)
      t_total: (1,3)
    """
    assert src_full.dtype == np.float32 and dst_full.dtype == np.float32

    N = src_full.shape[0]
    M = dst_full.shape[0]
    if N == 0 or M == 0:
        return src_full, np.eye(3, dtype=np.float32), np.zeros((1, 3), dtype=np.float32)

    # subsample indices for ICP correspondences
    if icp_subsample > 0 and N > icp_subsample:
        idx = np.random.choice(N, size=icp_subsample, replace=False)
        src = src_full[idx].copy()
    else:
        src = src_full.copy()

    dst = dst_full  # do not subsample dst (FAISS makes it cheap)

    R_total = np.eye(3, dtype=np.float32)
    t_total = np.zeros((1, 3), dtype=np.float32)
    prev_err = 1e9

    src_curr = src.copy()

    for _ in range(max_iterations):
        nn_idx = knn_1nn_indices(src_curr, dst, use_faiss=use_faiss)
        nn = dst[nn_idx]

        R, t = compute_rigid_transform_svd(src_curr, nn)  # src_curr@R + t
        src_curr = (src_curr @ R.T) + t

        # accumulate
        R_total = (R @ R_total).astype(np.float32)
        t_total = (t @ R_total.T + t_total).astype(np.float32)  # keep consistent accumulation

        # error
        err = np.mean(np.linalg.norm(src_curr - nn, axis=1))
        if abs(prev_err - err) < tol:
            break
        prev_err = err

    # apply final transform to full cloud
    src_aligned_full = (src_full @ R_total.T) + t_total
    return src_aligned_full.astype(np.float32), R_total.astype(np.float32), t_total.astype(np.float32)


def chamfer_and_fscore(
    pred: np.ndarray,
    gt: np.ndarray,
    fscore_thresh: float = 0.01,
    use_faiss: bool = True,
) -> Tuple[float, float]:
    """
    Returns:
      CD (mean of forward and backward mean squared distances)
      F-score at threshold (Euclidean distance)
    """
    # squared distances
    d2_p2g = knn_1nn_dist2(pred, gt, use_faiss=use_faiss)
    d2_g2p = knn_1nn_dist2(gt, pred, use_faiss=use_faiss)

    cd = float(d2_p2g.mean() + d2_g2p.mean())  # MIDI-style CD typically on squared distances

    # f-score
    thr2 = float(fscore_thresh ** 2)
    precision = float((d2_p2g < thr2).mean())
    recall = float((d2_g2p < thr2).mean())
    if precision + recall < 1e-12:
        f = 0.0
    else:
        f = 2.0 * precision * recall / (precision + recall)
    return cd, f


def bbox_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Axis-aligned bounding box IoU in 3D.
    """
    pmin, pmax = pred.min(axis=0), pred.max(axis=0)
    gmin, gmax = gt.min(axis=0), gt.max(axis=0)

    inter_min = np.maximum(pmin, gmin)
    inter_max = np.minimum(pmax, gmax)
    inter = np.maximum(inter_max - inter_min, 0.0)
    inter_vol = float(inter[0] * inter[1] * inter[2])

    pvol = float(np.prod(np.maximum(pmax - pmin, 0.0)))
    gvol = float(np.prod(np.maximum(gmax - gmin, 0.0)))

    denom = pvol + gvol - inter_vol
    if denom <= 1e-12:
        return 0.0
    return float(inter_vol / denom)


# ============================================================
# Dataset scanning / resume
# ============================================================
def load_done_set(jsonl_path: str) -> set:
    done = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                done.add(obj["image"])
            except Exception:
                continue
    return done


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def find_samples(dataset_dir: str, image_name: str) -> List[str]:
    """
    Return list of sample dirs that contain image_name.
    We treat each image as .../<uid>/<image_name>.
    """
    paths = glob(os.path.join(dataset_dir, "**", image_name), recursive=True)
    # return sample dirs
    return [os.path.dirname(p) for p in sorted(paths)]


def get_uid(sample_dir: str) -> str:
    return os.path.basename(sample_dir)


def read_num_parts(sample_dir: str, max_parts: int) -> int:
    p = os.path.join(sample_dir, "num_parts.json")
    if not os.path.exists(p):
        return 1
    with open(p, "r") as f:
        d = json.load(f)
    n = int(d.get("num_parts", 1))
    return max(1, min(max_parts, n))


def read_gt_points(sample_dir: str) -> np.ndarray:
    p = os.path.join(sample_dir, "points.npy")
    d = np.load(p, allow_pickle=True).item()
    pts = d["object"]["surface_points"]
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    return pts


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--tag", type=str, default=None)

    parser.add_argument("--image_name", type=str, default="rendering_rmbg.png",
                        help="Preferred image name. If not found, falls back to rendering.png.")
    parser.add_argument("--use_rmbg", action="store_true",
                        help="If set, applies RMBG on-the-fly (NOT recommended unless you run RMBG on CPU).")
    parser.add_argument("--rmbg_device", type=str, default="cpu",
                        help="cpu recommended if you enable --use_rmbg")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--max_num_parts", type=int, default=16)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--num_tokens", type=int, default=1024)

    # MIDI sampling + ICP
    parser.add_argument("--surface_samples", type=int, default=204800)
    parser.add_argument("--icp_iters", type=int, default=30)
    parser.add_argument("--icp_subsample", type=int, default=4096,
                        help="Subsample used for ICP correspondences only. Metrics still use full surface_samples.")
    parser.add_argument("--fscore_thresh", type=float, default=0.01)

    # torchrun sharding
    parser.add_argument("--shard", action="store_true",
                        help="If set, shard work by RANK/WORLD_SIZE (for torchrun).")

    # speed/memory
    parser.add_argument("--use_faiss", action="store_true",
                        help="Use FAISS for KNN if available (recommended).")
    args = parser.parse_args()

    set_seed(args.seed)

    # -------- torchrun rank info ----------
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # generation device: per-rank GPU if available
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        gen_device = torch.device(f"cuda:{local_rank}")
        gen_dtype = torch.float16
    else:
        gen_device = torch.device("cpu")
        gen_dtype = torch.float32

    # metrics always CPU
    metric_use_faiss = bool(args.use_faiss)

    tag = args.tag or time.strftime("%Y%m%d_%H_%M_%S")
    out_dir = os.path.join(args.output_dir, tag, f"rank{rank}")
    os.makedirs(out_dir, exist_ok=True)

    jsonl_path = os.path.join(out_dir, "metrics_partial.jsonl")
    done = load_done_set(jsonl_path)
    print(f"[Rank {rank}] output_dir={out_dir}")
    print(f"[Rank {rank}] already done: {len(done)}")

    # -------- scan samples ----------
    # sample_dirs = find_samples(args.dataset_dir, args.image_name)
    # if len(sample_dirs) == 0 and args.image_name != "rendering.png":
    #     print(f"[Rank {rank}] WARN: no {args.image_name} found, falling back to rendering.png")
    #     sample_dirs = find_samples(args.dataset_dir, "rendering.png")

    # if args.shard and world > 1:
    #     sample_dirs = sample_dirs[rank::world]

    # print(f"[Rank {rank}] total samples this rank: {len(sample_dirs)}")
    
    # -------- load test IDs --------
    test_ids = load_test_ids(TEST_ID_PATH)
    print(f"[Rank {rank}] Loaded {len(test_ids)} test IDs")

    # -------- scan samples --------
    sample_dirs = find_samples(args.dataset_dir, args.image_name)
    if len(sample_dirs) == 0 and args.image_name != "rendering.png":
        print(f"[Rank {rank}] WARN: no {args.image_name}, falling back to rendering.png")
        sample_dirs = find_samples(args.dataset_dir, "rendering.png")

    # -------- filter by test_glb.txt --------
    sample_dirs = [
        d for d in sample_dirs
        if os.path.basename(d) in test_ids
    ]

    print(f"[Rank {rank}] Samples after test_glb filter: {len(sample_dirs)}")

    # -------- shard AFTER filtering --------
    if args.shard and world > 1:
        sample_dirs = sample_dirs[rank::world]

    print(f"[Rank {rank}] Samples this rank: {len(sample_dirs)}")


    # -------- load models ----------
    pipe = PartCrafterPipeline.from_pretrained("pretrained_weights/PartCrafter").to(gen_device, gen_dtype)

    rmbg_net = None
    if args.use_rmbg:
        # strongly recommend CPU to avoid OOM
        rmbg_net = BriaRMBG.from_pretrained("pretrained_weights/RMBG-1.4").to(args.rmbg_device).eval()

    # -------- eval loop ----------
    pbar = tqdm(sample_dirs, desc=f"[Rank {rank}] Evaluating", dynamic_ncols=True)
    for sample_dir in pbar:
        uid = get_uid(sample_dir)
        if uid in done:
            continue

        t0 = time.time()

        # image path
        img_path = os.path.join(sample_dir, args.image_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(sample_dir, "rendering.png")
        if not os.path.exists(img_path):
            # skip
            append_jsonl(jsonl_path, {"image": uid, "error": "missing image"})
            done.add(uid)
            continue

        # gt / num_parts
        try:
            gt_pts = read_gt_points(sample_dir)
            num_parts = read_num_parts(sample_dir, args.max_num_parts)
        except Exception as e:
            append_jsonl(jsonl_path, {"image": uid, "error": f"failed load gt/parts: {repr(e)}"})
            done.add(uid)
            continue

        try:
            # load image
            img = safe_load_image(img_path)

            # optional RMBG
            if args.use_rmbg:
                # prepare_image accepts PIL; run RMBG on specified device
                img = prepare_image(img, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=rmbg_net)

            # generation (GPU)
            with torch.no_grad():
                meshes = pipe(
                    image=[img] * num_parts,
                    attention_kwargs={"num_parts": num_parts},
                    num_tokens=args.num_tokens,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    generator=torch.Generator(device=gen_device).manual_seed(args.seed),
                ).meshes

            merged = get_colored_mesh_composition(meshes)

            # dense surface sampling (CPU)
            pred_pts = safe_sample_surface(merged, args.surface_samples)  # (N,3)
            gt_pts_use = gt_pts
            if gt_pts_use.shape[0] != args.surface_samples:
                # in case GT differs, keep its native size (KNN handles it)
                gt_pts_use = gt_pts_use.astype(np.float32)

            # -------------- MIDI: Scene metrics --------------
            pred_scene_aligned, _, _ = icp_cpu(
                src_full=pred_pts,
                dst_full=gt_pts_use,
                max_iterations=args.icp_iters,
                icp_subsample=args.icp_subsample,
                use_faiss=metric_use_faiss,
            )
            cd_scene, f_scene = chamfer_and_fscore(
                pred_scene_aligned, gt_pts_use,
                fscore_thresh=args.fscore_thresh,
                use_faiss=metric_use_faiss,
            )
            iou_scene = bbox_iou(pred_scene_aligned, gt_pts_use)

            # -------------- MIDI: Object-normalized metrics --------------
            pred_obj = normalize_points_midi(pred_pts)
            gt_obj = normalize_points_midi(gt_pts_use)

            pred_obj_aligned, _, _ = icp_cpu(
                src_full=pred_obj,
                dst_full=gt_obj,
                max_iterations=args.icp_iters,
                icp_subsample=args.icp_subsample,
                use_faiss=metric_use_faiss,
            )
            cd_obj, f_obj = chamfer_and_fscore(
                pred_obj_aligned, gt_obj,
                fscore_thresh=args.fscore_thresh,
                use_faiss=metric_use_faiss,
            )
            iou_obj = bbox_iou(pred_obj_aligned, gt_obj)

            elapsed = time.time() - t0

            row = {
                "image": uid,
                "num_parts": int(num_parts),
                "scene_cd": float(cd_scene),
                "scene_fscore": float(f_scene),
                "scene_iou": float(iou_scene),
                "object_cd": float(cd_obj),
                "object_fscore": float(f_obj),
                "object_iou": float(iou_obj),
                "elapsed_sec": float(elapsed),
            }
            append_jsonl(jsonl_path, row)
            done.add(uid)

        except RuntimeError as e:
            # OOM / etc
            msg = str(e)
            append_jsonl(jsonl_path, {"image": uid, "error": f"runtime: {msg}"})
            done.add(uid)
        except Exception as e:
            append_jsonl(jsonl_path, {"image": uid, "error": f"exception: {repr(e)}"})
            done.add(uid)
        finally:
            # aggressive cleanup
            try:
                del meshes
            except Exception:
                pass
            try:
                del merged
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            gc.collect()

    # -------- finalize aggregate JSON per rank ----------
    # read jsonl and compute means
    vals = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "scene_cd" in obj:
                vals.append(obj)

    def mean(key: str) -> float:
        xs = [v[key] for v in vals if key in v]
        return float(np.mean(xs)) if xs else 0.0

    final = {
        "dataset_dir": args.dataset_dir,
        "num_samples": len(vals),
        "rank": rank,
        "world_size": world,
        "means": {
            "scene_cd": mean("scene_cd"),
            "scene_fscore": mean("scene_fscore"),
            "scene_iou": mean("scene_iou"),
            "object_cd": mean("object_cd"),
            "object_fscore": mean("object_fscore"),
            "object_iou": mean("object_iou"),
            "elapsed_sec": mean("elapsed_sec"),
        },
        "config": vars(args),
    }
    out_json = os.path.join(out_dir, "metrics_final_rank.json")
    with open(out_json, "w") as f:
        json.dump(final, f, indent=2)
    print(f"[Rank {rank}] ✅ wrote {out_json}")


if __name__ == "__main__":
    main()
