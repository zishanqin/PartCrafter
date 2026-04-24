#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import math
import time
import gc
from glob import glob

import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from accelerate.utils import set_seed

# --------------------------------------------------
# Project root (same as eval)
# --------------------------------------------------
PROJECT_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --------------------------------------------------
# Imports (same as eval)
# --------------------------------------------------
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
from src.utils.data_utils import get_colored_mesh_composition

# --------------------------------------------------
# Paths (ShapeNet)
# --------------------------------------------------
DATASET_DIR = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/preprocessed"
IMAGE_NAME = "rendering.png"

GT_GLBS_DIR = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/glbs"

ICP_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics"
METRICS_JSONL = os.path.join(ICP_ROOT, "metrics_icp_partial.jsonl")

BEST_DIR = os.path.join(ICP_ROOT, "best_samples")
WORST_DIR = os.path.join(ICP_ROOT, "worst_samples")
os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(WORST_DIR, exist_ok=True)

MAX_NUM_PARTS = 16
SEED = 0

# --------------------------------------------------
# Helpers (copied verbatim)
# --------------------------------------------------
def safe_load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def safe_compose_meshes(meshes):
    valid = [
        m for m in meshes
        if isinstance(m, trimesh.Trimesh)
        and m.vertices is not None and len(m.vertices) > 0
        and m.faces is not None and len(m.faces) > 0
    ]
    if len(valid) == 0:
        return None
    return get_colored_mesh_composition(valid)

def read_num_parts(sample_dir: str, max_parts: int) -> int:
    p = os.path.join(sample_dir, "num_parts.json")
    if not os.path.exists(p):
        return 1
    with open(p) as f:
        n = int(json.load(f).get("num_parts", 1))
    return max(1, min(max_parts, n))

def load_gt_mesh(gt_glbs_dir: str, uid: str) -> trimesh.Trimesh:
    gt_path = os.path.join(gt_glbs_dir, f"{uid}.glb")
    m = trimesh.load(gt_path, force="mesh")
    if isinstance(m, trimesh.Scene):
        m = m.to_geometry()
    return m

# --------------------------------------------------
# Select best / worst by CD
# --------------------------------------------------
records = []
with open(METRICS_JSONL) as f:
    for line in f:
        if not line.strip():
            continue
        d = json.loads(line)
        uid = d["image"]
        cd = d["icp_cd"]
        if cd is None or math.isnan(cd):
            continue
        records.append((uid, cd))

records = sorted(records, key=lambda x: x[1])
best_10 = records[:10]
worst_10 = records[-10:]

# --------------------------------------------------
# Model init (same as eval)
# --------------------------------------------------
set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

pipe = PartCrafterPipeline.from_pretrained(
    "pretrained_weights/PartCrafter"
).to(device, dtype)

# pipe.eval()

# --------------------------------------------------
# Run inference + export (faithful to loop)
# --------------------------------------------------
@torch.no_grad()
def run_and_save(uid, out_root):
    sample_dir = os.path.join(DATASET_DIR, uid)
    img = safe_load_image(os.path.join(sample_dir, IMAGE_NAME))
    num_parts = read_num_parts(sample_dir, MAX_NUM_PARTS)

    meshes = pipe(
        image=[img] * num_parts,
        attention_kwargs={"num_parts": num_parts},
    ).meshes

    pred_mesh = safe_compose_meshes(meshes)
    if pred_mesh is None:
        print(f"[SKIP] {uid}: no valid predicted mesh")
        return

    if isinstance(pred_mesh, trimesh.Scene):
        pred_mesh = pred_mesh.to_geometry()

    gt_mesh = load_gt_mesh(GT_GLBS_DIR, uid)

    out_dir = os.path.join(out_root, uid)
    os.makedirs(out_dir, exist_ok=True)
    pred_mesh.export(os.path.join(out_dir, "pred.glb"))
    gt_mesh.export(os.path.join(out_dir, "gt.glb"))

    del meshes, pred_mesh, gt_mesh
    torch.cuda.empty_cache()
    gc.collect()

# --------------------------------------------------
# Execute
# --------------------------------------------------
print("Running BEST samples")
for uid, _ in tqdm(best_10):
    run_and_save(uid, BEST_DIR)

print("Running WORST samples")
for uid, _ in tqdm(worst_10):
    run_and_save(uid, WORST_DIR)

print("✅ Done")
print(f"Best  → {BEST_DIR}")
print(f"Worst → {WORST_DIR}")
