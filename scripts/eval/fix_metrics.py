#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Recompute CD + F-score from existing pred.glb / gt.glb

Uses:
- normalization to [-0.5, 0.5]
- rigid ICP
- absolute F-score threshold = 0.1
- avg IoU computed ONLY for num_parts > 1

Input folder:
vis_samples_20260205/

Output:
metrics_avg_20260209.json
"""

import os
import json
from glob import glob

import numpy as np
import torch
import trimesh
from tqdm import tqdm
from pytorch3d.ops import knn_points

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROTATION = True

# ======================================================
# PATHS (CHANGE ONLY IF NEEDED)
# ======================================================
# VIS_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/vis_samples_20260205"
# PARTIAL_JSON = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/partial_metrics_20260205.json"
# OUT_JSON = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/metrics_avg_20260209.json"

VER = "20260210"

DATASET = "Objaverse"
if DATASET == "ShapeNet":
    PARTIAL_JSON = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/partial_metrics_20260205.json"
    VIS_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/vis_samples_20260205"
    OUT_JSON = f"/scratch3/qin017/dataset/partgen/raw/shapenet/test/eval/icp_metrics/high_fscore/metrics_avg_{VER}.json"
elif DATASET == "Objaverse":
    PARTIAL_JSON = "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics/partial_metrics_20260205.json"
    VIS_ROOT = "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics/vis_samples_20260205"
    OUT_JSON = f"/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/eval/icp_metrics/high_fscore/metrics_avg_{VER}.json"
elif DATASET == "ABO":
    PARTIAL_JSON = "/scratch3/qin017/dataset/partgen/raw/abo/eval_outputs/partial_metrics_20260205.json"
    VIS_ROOT = "/scratch3/qin017/dataset/partgen/raw/abo/eval_outputs/vis_samples_20260205"
    OUT_JSON = f"/scratch3/qin017/dataset/partgen/raw/abo/eval_outputs/high_fscore/metrics_avg_{VER}.json"  

NUM_ICP = 20480
NUM_EVAL = 65536
ICP_ITERS = 70
TRIM_RATIO = 0.7
FSCORE_THRESH = 0.1

# ======================================================
# Geometry
# ======================================================
def load_mesh(path):
    m = trimesh.load(path, force="mesh")
    if isinstance(m, trimesh.Scene):
        m = m.to_geometry()
    return m


def mesh_to_pc(mesh, n):
    pts = mesh.sample(n).astype(np.float32)
    return torch.from_numpy(pts).to(DEVICE).unsqueeze(0)


@torch.no_grad()
def normalize_bbox(pc):
    minv = pc.min(1, keepdim=True)[0]
    maxv = pc.max(1, keepdim=True)[0]
    scale = torch.where(maxv > minv, maxv - minv, torch.ones_like(maxv))
    return (pc - minv) / scale - 0.5


# ======================================================
# ICP
# ======================================================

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


def rigid_transform(A, B):
    cA = A.mean(1, keepdim=True)
    cB = B.mean(1, keepdim=True)

    AA = A - cA
    BB = B - cB

    H = AA.transpose(1,2) @ BB
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-2,-1)

    R = V @ U.transpose(-2,-1)

    if torch.det(R) < 0:
        V[:,:,-1] *= -1
        R = V @ U.transpose(-2,-1)

    t = cB.transpose(1,2) - R @ cA.transpose(1,2)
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

        R, t = rigid_transform(src_in, nn_in)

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


# ======================================================
# Metrics
# ======================================================
@torch.no_grad()
def chamfer_fscore(p1, p2):
    d12 = torch.sqrt(knn_points(p1,p2,K=1).dists.squeeze(-1))
    d21 = torch.sqrt(knn_points(p2,p1,K=1).dists.squeeze(-1))

    cd = d12.mean() + d21.mean()

    p = (d12 < FSCORE_THRESH).float().mean()
    r = (d21 < FSCORE_THRESH).float().mean()

    f1 = 2*p*r/(p+r+1e-8)

    return float(cd), float(f1)


# ======================================================
# Load num_parts + IoU from partial json
# ======================================================
uid_info = {}
with open(PARTIAL_JSON) as f:
    for line in f:
        if not line.strip():
            continue
        d = json.loads(line)
        uid_info[d["uid"]] = d


# ======================================================
# Main Loop
# ======================================================
uids = sorted(os.listdir(VIS_ROOT))

all_cd = []
all_f = []
all_iou_multi = []

for uid in tqdm(uids):

    pred_path = os.path.join(VIS_ROOT, uid, "pred.glb")
    gt_path   = os.path.join(VIS_ROOT, uid, "gt.glb")

    if not os.path.exists(pred_path) or not os.path.exists(gt_path):
        continue

    pred = load_mesh(pred_path)
    gt   = load_mesh(gt_path)

    pred_pc = normalize_bbox(mesh_to_pc(pred, NUM_ICP))
    gt_pc   = normalize_bbox(mesh_to_pc(gt,   NUM_ICP))

    if not ROTATION:
        R,t = icp(pred_pc, gt_pc)
    else:
        R, t = icp_rigid_multi_angle(
            pred_pc,
            gt_pc,
            # max_iters=ICP,
            # trim_ratio=trim_ratio
        )


    pred_eval = normalize_bbox(mesh_to_pc(pred, NUM_EVAL))
    gt_eval   = normalize_bbox(mesh_to_pc(gt,   NUM_EVAL))
    pred_eval = pred_eval @ R.mT + t.squeeze(-1).unsqueeze(1)

    cd, f1 = chamfer_fscore(pred_eval, gt_eval)

    all_cd.append(cd)
    all_f.append(f1)

    info = uid_info.get(uid, None)
    if info and info["num_parts"] > 1:
        all_iou_multi.extend(info["iou_list"])


# ======================================================
# Save Avg
# ======================================================
avg = dict(
    avg_cd=float(np.mean(all_cd)),
    avg_fscore=float(np.mean(all_f)),
    avg_iou=float(np.mean(all_iou_multi)) if len(all_iou_multi)>0 else 0.0,
    n_samples=len(all_cd),
    n_multipart=len(all_iou_multi),
)

json.dump(avg, open(OUT_JSON,"w"), indent=2)

print("Saved:", OUT_JSON)
