#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ICP-based evaluation using src/utils/metric_utils.py

- Explicit ICP alignment (CPU)
- Metric names reflect alignment method
- Supports Objaverse / ShapeNet / 3D-FRONT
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

# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------
PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
from src.utils.data_utils import get_colored_mesh_composition
from src.utils.metric_utils import (
    compute_chamfer_distance,
    compute_f_score,
    compute_IoU,
)

# ---------------------------------------------------------
# Dataset test splits
# ---------------------------------------------------------
TEST_ID_PATHS = {
    "Objaverse": "/scratch3/qin017/dataset/partgen/raw/objaverse/test_glb.txt",
    "ShapeNet": "/scratch3/qin017/dataset/partgen/raw/shapenet/test_glb.txt",
    "3DFront":  "/scratch3/qin017/dataset/partgen/raw/3dfront/test_scene.txt",
}

# ---------------------------------------------------------
# Utilities
# ---------------------------------------------------------
def load_test_ids(path: str) -> set:
    with open(path, "r") as f:
        return set(l.strip() for l in f if l.strip())


def safe_load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def safe_sample_surface(mesh, n: int) -> np.ndarray:
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry()
    return mesh.sample(n).astype(np.float32)


def normalize_points_midi(x: np.ndarray) -> np.ndarray:
    mn = x.min(axis=0, keepdims=True)
    mx = x.max(axis=0, keepdims=True)
    scale = np.maximum(mx - mn, 1e-8)
    return 1.9 * (x - mn) / scale - 0.95


# ---------------------------------------------------------
# ICP (your CPU version, intentionally)
# ---------------------------------------------------------
def icp_cpu(
    src: np.ndarray,
    tgt: np.ndarray,
    iters: int = 30,
    subsample: int = 4096,
) -> np.ndarray:
    if src.shape[0] > subsample:
        idx = np.random.choice(src.shape[0], subsample, replace=False)
        src_s = src[idx]
    else:
        src_s = src.copy()

    R = np.eye(3, dtype=np.float32)
    t = np.zeros((1, 3), dtype=np.float32)

    src_curr = src_s.copy()
    prev_err = 1e9

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(tgt)

    for _ in range(iters):
        idx = nn.kneighbors(src_curr, return_distance=False)[:, 0]
        tgt_nn = tgt[idx]

        A = src_curr - src_curr.mean(0)
        B = tgt_nn - tgt_nn.mean(0)
        H = A.T @ B
        U, _, Vt = np.linalg.svd(H)
        Ri = Vt.T @ U.T
        if np.linalg.det(Ri) < 0:
            Vt[-1] *= -1
            Ri = Vt.T @ U.T

        ti = tgt_nn.mean(0, keepdims=True) - src_curr.mean(0, keepdims=True) @ Ri.T
        src_curr = src_curr @ Ri.T + ti

        R = Ri @ R
        t = ti @ R.T + t

        err = np.mean(np.linalg.norm(src_curr - tgt_nn, axis=1))
        if abs(prev_err - err) < 1e-5:
            break
        prev_err = err

    return src @ R.T + t


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["Objaverse", "ShapeNet", "3DFront"])
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--test_id", action="store_true")
    parser.add_argument("--surface_samples", type=int, default=65536)
    parser.add_argument("--max_num_parts", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    pipe = PartCrafterPipeline.from_pretrained(
        "pretrained_weights/PartCrafter"
    ).to(device, dtype)

    sample_dirs = [
        os.path.dirname(p)
        for p in glob(os.path.join(args.dataset_dir, "**", "rendering.png"), recursive=True)
    ]

    if args.test_id:
        test_ids = load_test_ids(TEST_ID_PATHS[args.dataset])
        sample_dirs = [d for d in sample_dirs if os.path.basename(d) in test_ids]

    os.makedirs(args.output_dir, exist_ok=True)
    out_jsonl = os.path.join(args.output_dir, "metrics_icp.jsonl")

    for d in tqdm(sample_dirs, desc="Evaluating"):
        uid = os.path.basename(d)

        img = safe_load_image(os.path.join(d, "rendering.png"))
        gt = np.load(os.path.join(d, "points.npy"),
                     allow_pickle=True).item()["object"]["surface_points"].astype(np.float32)

        num_parts = min(
            args.max_num_parts,
            json.load(open(os.path.join(d, "num_parts.json")))["num_parts"]
        )

        with torch.no_grad():
            meshes = pipe(
                image=[img] * num_parts,
                attention_kwargs={"num_parts": num_parts},
            ).meshes

        merged = get_colored_mesh_composition(meshes)
        pred = safe_sample_surface(merged, args.surface_samples)

        # ---------- ICP (scene space) ----------
        pred_icp = icp_cpu(pred, gt)
        icp_cd = compute_chamfer_distance(pred_icp, gt)
        icp_f = compute_f_score(pred_icp, gt)
        icp_iou = compute_IoU(
            trimesh.Trimesh(vertices=pred_icp),
            trimesh.Trimesh(vertices=gt)
        )

        # ---------- ICP (normalized) ----------
        pred_n = normalize_points_midi(pred)
        gt_n = normalize_points_midi(gt)
        pred_n = icp_cpu(pred_n, gt_n)

        icp_norm_cd = compute_chamfer_distance(pred_n, gt_n)
        icp_norm_f = compute_f_score(pred_n, gt_n)
        icp_norm_iou = compute_IoU(
            trimesh.Trimesh(vertices=pred_n),
            trimesh.Trimesh(vertices=gt_n)
        )

        with open(out_jsonl, "a") as f:
            f.write(json.dumps({
                "id": uid,
                "num_parts": num_parts,
                "icp_cd": icp_cd,
                "icp_fscore": icp_f,
                "icp_iou": icp_iou,
                "icp_norm_cd": icp_norm_cd,
                "icp_norm_fscore": icp_norm_f,
                "icp_norm_iou": icp_norm_iou,
            }) + "\n")

        torch.cuda.empty_cache()
        gc.collect()

    print("✅ ICP evaluation finished")


if __name__ == "__main__":
    main()
