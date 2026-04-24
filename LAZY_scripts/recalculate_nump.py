#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import traceback
import numpy as np
import trimesh
from glob import glob
from tqdm import tqdm

from src.utils.data_utils import scene_to_parts, mesh_to_surface, normalize_mesh


MERGED = "/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet"
PRE = "/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet"

OUT_CORRUPT = "corrupted_list.json"

PRINT_INTERVAL = 5000


def compute_num_parts(mesh):
    if isinstance(mesh, trimesh.Scene):
        return len(mesh.geometry)
    elif isinstance(mesh, trimesh.Trimesh):
        return 1
    return 0


def main():

    glbs = sorted(glob(os.path.join(MERGED, "*.glb")))
    total = len(glbs)

    print(f"[INFO] Found {total} GLBs")

    corrupted = []
    part_hist = {}

    processed = 0
    failed = 0

    for idx, glb in enumerate(tqdm(glbs)):

        uid = os.path.basename(glb).replace(".glb", "")
        out_dir = os.path.join(PRE, uid)
        os.makedirs(out_dir, exist_ok=True)

        try:
            # ===== LOAD =====
            mesh = trimesh.load(glb, process=False)

            if not isinstance(mesh, (trimesh.Scene, trimesh.Trimesh)):
                raise RuntimeError("Unknown mesh type")

            # ===== NUM PARTS =====
            num_parts = compute_num_parts(mesh)

            if num_parts <= 0:
                raise RuntimeError("num_parts invalid")

            part_hist[num_parts] = part_hist.get(num_parts, 0) + 1

            config = {"num_parts": int(num_parts)}

            # print(f"[INFO] {uid}: {num_parts} parts")

            # ===== NORMALIZE =====
            mesh = normalize_mesh(mesh)

            # ===== PART EXTRACTION =====
            if num_parts >= 1 and num_parts <= 16:
                parts = scene_to_parts(mesh, return_type="point", normalize=False)
            else:
                parts = []

            # ===== SURFACE =====
            mesh_geo = mesh.to_geometry() if isinstance(mesh, trimesh.Scene) else mesh
            object_dict = mesh_to_surface(mesh_geo, return_dict=True)

            datas = {
                "object": object_dict,
                "parts": parts
            }

            np.save(os.path.join(out_dir, "points.npy"), datas)

            with open(os.path.join(out_dir, "num_parts.json"), "w") as f:
                json.dump(config, f, indent=4)

            processed += 1

        except Exception as e:
            failed += 1
            corrupted.append({
                "uid": uid,
                "glb": glb,
                "error": str(e)
            })

            print(f"[FAIL] {uid}: {e}")
            continue

        # ===== PRINT DISTRIBUTION =====
        if (idx + 1) % PRINT_INTERVAL == 0:
            print("\n===== PART HISTOGRAM =====")
            total_seen = sum(part_hist.values())
            for k in sorted(part_hist):
                pct = part_hist[k] / total_seen * 100
                print(f"{k:>3} parts : {part_hist[k]:>6} ({pct:.2f}%)")
            print("==========================\n")

    # ===== FINAL SUMMARY =====
    fail_rate = failed / total * 100 if total > 0 else 0

    print("\n========== FINAL SUMMARY ==========")
    print(f"Total GLBs : {total}")
    print(f"Processed  : {processed}")
    print(f"Failed     : {failed}")
    print(f"Fail Rate  : {fail_rate:.3f}%")
    print("===================================")

    with open(OUT_CORRUPT, "w") as f:
        json.dump(corrupted, f, indent=2)

    print(f"[SAVE] Corrupted list -> {OUT_CORRUPT}")


if __name__ == "__main__":
    main()
