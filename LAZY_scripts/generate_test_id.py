#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import sys
from typing import List, Tuple

import trimesh

# ======================================================
# Config
# ======================================================
ABO_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo"
GT_DIR   = "/scratch3/qin017/dataset/partgen/raw/abo/3dmodels/combined"

OUT_PATH         = "/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo/test_ids.txt"
OUT_INVALID_PATH = "/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo/test_ids_invalid.txt"
OUT_MISSING_PATH = "/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo/test_ids_missing.txt"

NUM_TEST = 800
SEED = 42

# quick filters
MIN_BYTES = 10 * 1024  # 10KB: reject trivially empty/tiny files

# ======================================================
# GLB validity check (fast & strict)
# ======================================================
def is_valid_glb(glb_path: str) -> Tuple[bool, str]:
    """
    Returns (ok, reason). ok=True means:
      - file exists
      - file size >= MIN_BYTES
      - trimesh can load it
      - resolves to a mesh (or scene -> geometry)
      - has vertices and faces
    """
    if not os.path.isfile(glb_path):
        return False, "missing"

    try:
        if os.path.getsize(glb_path) < MIN_BYTES:
            return False, f"too_small(<{MIN_BYTES}B)"
    except Exception as e:
        return False, f"stat_failed({e})"

    try:
        m = trimesh.load(glb_path, force="mesh", process=False)
    except Exception as e:
        return False, f"load_failed({type(e).__name__})"

    # trimesh may return Scene even with force="mesh" for some assets
    if isinstance(m, trimesh.Scene):
        # collect geometries
        geos = []
        for g in m.geometry.values():
            if isinstance(g, trimesh.Trimesh):
                if g.vertices is not None and len(g.vertices) > 0 and g.faces is not None and len(g.faces) > 0:
                    geos.append(g)
        if len(geos) == 0:
            return False, "scene_no_valid_geometry"
        # merge for a consistent check
        try:
            m = trimesh.util.concatenate(geos)
        except Exception:
            # even if concat fails, presence of valid geo is enough
            return True, "ok_scene_multi_geo"

    if not isinstance(m, trimesh.Trimesh):
        return False, "not_mesh"

    if m.vertices is None or len(m.vertices) == 0:
        return False, "no_vertices"
    if m.faces is None or len(m.faces) == 0:
        return False, "no_faces"

    return True, "ok"


def main():
    assert os.path.isdir(ABO_ROOT), f"ABO root not found: {ABO_ROOT}"
    assert os.path.isdir(GT_DIR), f"GT dir not found: {GT_DIR}"
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # list all candidate IDs (directory names)
    all_ids = sorted([
        d for d in os.listdir(ABO_ROOT)
        if os.path.isdir(os.path.join(ABO_ROOT, d))
    ])
    print(f"[INFO] Found {len(all_ids)} ABO sample dirs under:\n  {ABO_ROOT}")

    rng = random.Random(SEED)
    rng.shuffle(all_ids)

    selected: List[str] = []
    invalid: List[str] = []
    missing: List[str] = []

    # Try in shuffled order; if not enough, you truly don't have enough valid GT
    for uid in all_ids:
        if len(selected) >= NUM_TEST:
            break

        glb_path = os.path.join(GT_DIR, f"{uid}.glb")
        ok, reason = is_valid_glb(glb_path)

        if ok:
            selected.append(uid)
        else:
            if reason == "missing":
                missing.append(uid)
            else:
                invalid.append(f"{uid}\t{reason}")

    print(f"[INFO] Valid selected: {len(selected)} / {NUM_TEST}")
    print(f"[INFO] Missing GT glb:  {len(missing)}")
    print(f"[INFO] Invalid GT glb:  {len(invalid)}")

    if len(selected) < NUM_TEST:
        print("\n[ERROR] Not enough valid GT glbs to form the requested test set.")
        print(f"Needed {NUM_TEST}, got {len(selected)}.")
        print("You may need to regenerate / re-export GT glbs or lower NUM_TEST.")
        # still write partial outputs for debugging
        with open(OUT_PATH, "w") as f:
            for uid in selected:
                f.write(uid + "\n")
        with open(OUT_MISSING_PATH, "w") as f:
            for uid in missing:
                f.write(uid + "\n")
        with open(OUT_INVALID_PATH, "w") as f:
            for line in invalid:
                f.write(line + "\n")
        sys.exit(2)

    # Save outputs
    selected_sorted = sorted(selected)
    with open(OUT_PATH, "w") as f:
        for uid in selected_sorted:
            f.write(uid + "\n")

    with open(OUT_MISSING_PATH, "w") as f:
        for uid in missing:
            f.write(uid + "\n")

    with open(OUT_INVALID_PATH, "w") as f:
        for line in invalid:
            f.write(line + "\n")

    # quick post-check (should be 0)
    bad_after = 0
    for uid in selected_sorted:
        ok, reason = is_valid_glb(os.path.join(GT_DIR, f"{uid}.glb"))
        if not ok:
            bad_after += 1
            print(f"[POSTCHECK FAIL] {uid}: {reason}")
    print(f"[OK] Post-check bad count: {bad_after}")

    print("\n[OK] Saved:")
    print(f"  test ids:     {OUT_PATH}")
    print(f"  missing list: {OUT_MISSING_PATH}")
    print(f"  invalid list: {OUT_INVALID_PATH}")

    print("\n[Preview] first 10:")
    for uid in selected_sorted[:10]:
        print(" ", uid)


if __name__ == "__main__":
    main()
    computer