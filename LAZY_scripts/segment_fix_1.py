#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GLB-only preprocessing pipeline for over-segmented part datasets.

Input (minimal):
  data_root/
    glbs/
      <uid>.glb
      ...

Output (auto-created):
  data_root/
    anno_infos/<uid>/
      <uid>_segmented.glb          (copied from glbs/<uid>.glb)
      <uid>_face2label.json        (auto-generated)
      <uid>_info.json              (bboxes/weights/order + levels)
    textured_part_glbs/<uid>/
      0.glb, 1.glb, ...            (auto-exported per-part meshes; optional texture preserved if possible)

And global outputs:
  --global_info_save_path          (weight boundaries + uids)
  --max_visible_info_save_path     (per-part max-visible view + 2D bbox)  [requires CUDA + flex_render + kaolin]

Key design:
- Robustly handles both trimesh.Scene and trimesh.Trimesh.
- Generates face2label by one of:
  (A) Scene geometries -> parts
  (B) Connected components on single mesh -> parts
- Exports part GLBs that match "ordered_face_label" (so render stage expects consistent count).
- If CUDA / renderer fails, visibility stage can be skipped via --skip_render.

Usage:
  python glb_only_preprocess.py \
    --data_root /path/to/data_root \
    --global_info_save_path /path/to/save/global_infos.json \
    --max_visible_info_save_path /path/to/save/max_visible_infos.json

Notes:
- This script DOES NOT guarantee semantic parts (it's geometric decomposition).
- For very large scenes, consider adding a cap with --max_parts.
"""

import os
import sys
import json
import shutil
import warnings
warnings.filterwarnings("ignore")

from tqdm import tqdm
import argparse

import numpy as np
import trimesh

import torch

# Optional deps for render stage
try:
    import flex_render
    import kaolin as kal
except Exception:
    flex_render = None
    kal = None


# =========================================================
# Utils
# =========================================================

def safe_makedirs(path: str):
    os.makedirs(path, exist_ok=True)

def uid_from_filename(path: str) -> str:
    base = os.path.basename(path)
    uid, _ = os.path.splitext(base)
    return uid

def normalize_mesh_to_05(mesh: trimesh.Trimesh):
    bbox = mesh.bounding_box.bounds
    loc = (bbox[0] + bbox[1]) / 2
    scale = (bbox[1] - bbox[0]).max()
    # NOTE: original code used "apply_scale(1/2.)" without centering;
    # we keep it as-is to match your pipeline behavior.
    mesh.apply_scale(0.5)
    return mesh, loc, scale, bbox

def export_trimesh_glb(mesh: trimesh.Trimesh, out_path: str):
    # trimesh can export glb; keep process=False to avoid changes.
    data = trimesh.exchange.gltf.export_glb(mesh)
    with open(out_path, "wb") as f:
        f.write(data)

def load_as_scene_or_mesh(glb_path: str):
    return trimesh.load(glb_path, process=False)

def scene_to_mesh_and_face_ranges(scene: trimesh.Scene):
    """
    Flatten a Scene into a single Trimesh while keeping per-geometry face ranges.
    Returns:
      combined_mesh: trimesh.Trimesh
      part_face_indices: List[List[int]] in combined mesh face indices, per part_id
    """
    meshes = []
    for geom in scene.geometry.values():
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
            meshes.append(geom)

    if len(meshes) == 0:
        return None, []

    face_lists = []
    face_offset = 0
    for m in meshes:
        nf = len(m.faces)
        face_lists.append(list(range(face_offset, face_offset + nf)))
        face_offset += nf

    combined = trimesh.util.concatenate(meshes)
    return combined, face_lists

def mesh_connected_components(mesh: trimesh.Trimesh):
    """
    Split a mesh into connected components and also return face indices in the ORIGINAL mesh.
    Returns:
      parts: List[trimesh.Trimesh]
      face_ids_per_part: List[List[int]] where each list are face indices into the original mesh
    """
    # trimesh uses "graph.connected_components" internally; split gives submeshes
    # But we need original face indices. We use split with "return_face_index=True" if available.
    try:
        parts = mesh.split(only_watertight=False)
        # Unfortunately, parts don't always carry original face mapping.
        # We'll reconstruct via nearest face matching only if needed, but that's expensive.
        # Better: use "submesh" on connected components face sets:
        comps = mesh.faces_sparse.connected_components()
        # comps is list of face index arrays
        parts = [mesh.submesh([c], append=True, repair=False) for c in comps]
        face_ids = [c.tolist() for c in comps]
        # Filter empties
        out_parts, out_ids = [], []
        for p, ids in zip(parts, face_ids):
            if p is not None and len(p.faces) > 0 and len(ids) > 0:
                out_parts.append(p)
                out_ids.append(ids)
        return out_parts, out_ids
    except Exception:
        # fallback: treat as single part
        return [mesh], [list(range(len(mesh.faces)))]

def compute_part_bbox_weights(mesh: trimesh.Trimesh, l2f_dict: dict):
    """
    Match your original weight:
      weight = dx*dy + dy*dz + dz*dx  using bbox extents.
    Returns sorted info dict fields.
    """
    bboxes = []
    part_faceid = []
    part_face_label = []

    for label, faces in l2f_dict.items():
        if faces is None or len(faces) == 0:
            continue
        part = mesh.submesh([faces], append=True, repair=False)
        if part is None or len(part.faces) == 0:
            continue
        bbox = part.bounding_box.bounds
        bboxes.append(bbox)
        part_faceid.append(faces)
        part_face_label.append(int(label))

    if len(bboxes) == 0:
        return None

    bboxes = np.stack(bboxes)  # [np,2,3]
    dxyz = bboxes[:, 1] - bboxes[:, 0]
    weights = dxyz[:, 0] * dxyz[:, 1] + dxyz[:, 1] * dxyz[:, 2] + dxyz[:, 2] * dxyz[:, 0]
    sort_idx = np.argsort(weights)[::-1]

    info = {
        "bboxes": bboxes[sort_idx].tolist(),
        "ordered_faceid": [part_faceid[i] for i in sort_idx],
        "weights": weights[sort_idx].tolist(),
        "ordered_face_label": [part_face_label[i] for i in sort_idx],
    }
    return info

def write_json(obj, path):
    safe_makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f)

def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


# =========================================================
# Stage 0: Build anno_infos + face2label + per-part glbs
# =========================================================

def prepare_instance_from_glb(glb_in_path: str,
                              anno_infos_root: str,
                              textured_part_glbs_root: str,
                              max_parts: int = 0):
    """
    Creates:
      anno_infos/<uid>/<uid>_segmented.glb
      anno_infos/<uid>/<uid>_face2label.json
      textured_part_glbs/<uid>/<k>.glb   (k matches ordered_face_label ids)
    Returns:
      uid, ok
    """
    uid = uid_from_filename(glb_in_path)
    ins_dir = os.path.join(anno_infos_root, uid)
    safe_makedirs(ins_dir)

    glb_path = os.path.join(ins_dir, f"{uid}_segmented.glb")
    f2l_path = os.path.join(ins_dir, f"{uid}_face2label.json")

    # copy/overwrite segmented glb
    if not os.path.exists(glb_path):
        shutil.copy2(glb_in_path, glb_path)

    # load
    try:
        obj = load_as_scene_or_mesh(glb_path)
    except Exception as e:
        print(f"[FAIL load] {uid}: {e}")
        return uid, False

    # Build (mesh, face_ids_per_part, part_id_mapping)
    # part_id_mapping: org part id (filename id) for each rank later; here we set it 0..P-1
    if isinstance(obj, trimesh.Scene):
        combined_mesh, face_lists = scene_to_mesh_and_face_ranges(obj)
        if combined_mesh is None or len(face_lists) == 0:
            return uid, False
        mesh = combined_mesh
        face_ids_per_part = face_lists
    else:
        mesh = obj
        parts, face_ids_per_part = mesh_connected_components(mesh)

        # If we created "parts" via sparse CC, mesh is still original and face_ids_per_part refer to original faces.
        # Great. We'll use original mesh for submesh extraction in info stage, so keep "mesh" original.

    # Apply max_parts cap if requested (keep largest by bbox-weight proxy quickly)
    if max_parts and len(face_ids_per_part) > max_parts:
        # quick weight by bbox proxy
        weights = []
        for faces in face_ids_per_part:
            part = mesh.submesh([faces], append=True, repair=False)
            if part is None or len(part.faces) == 0:
                weights.append(-1)
                continue
            bb = part.bounding_box.bounds
            d = (bb[1] - bb[0])
            w = d[0]*d[1] + d[1]*d[2] + d[2]*d[0]
            weights.append(float(w))
        keep_idx = np.argsort(np.array(weights))[::-1][:max_parts].tolist()
        face_ids_per_part = [face_ids_per_part[i] for i in keep_idx]

    # face2label: face_index -> part_label
    # Here "part_label" = 0..P-1
    face2label = {}
    for part_label, faces in enumerate(face_ids_per_part):
        for fi in faces:
            face2label[str(int(fi))] = int(part_label)

    write_json(face2label, f2l_path)

    # Export per-part GLBs into textured_part_glbs/<uid>/<part_label>.glb
    # These IDs must correspond to "ordered_face_label" AFTER sorting in info1.
    # We'll export them now as raw part_label IDs (0..P-1).
    part_dir = os.path.join(textured_part_glbs_root, uid)
    safe_makedirs(part_dir)

    # Only export if folder is empty (resume-safe)
    existing = [p for p in os.listdir(part_dir) if p.endswith(".glb")] if os.path.exists(part_dir) else []
    if len(existing) == 0:
        for part_label, faces in enumerate(face_ids_per_part):
            part_mesh = mesh.submesh([faces], append=True, repair=False)
            if part_mesh is None or len(part_mesh.faces) == 0:
                continue
            out_path = os.path.join(part_dir, f"{part_label}.glb")
            try:
                export_trimesh_glb(part_mesh, out_path)
            except Exception as e:
                print(f"[WARN export part] {uid} part {part_label}: {e}")

    return uid, True


# =========================================================
# Stage 1: post_process_info1 (same logic as yours, with f2l auto present)
# =========================================================

def post_process_info1(anno_infos_root):
    uids = sorted(os.listdir(anno_infos_root))
    valid_uids = []

    for uid in tqdm(uids, total=len(uids), desc="info1"):
        ins_dir = os.path.join(anno_infos_root, uid)
        glb_path = os.path.join(ins_dir, uid + "_segmented.glb")
        f2l_path = os.path.join(ins_dir, uid + "_face2label.json")
        info_path = os.path.join(ins_dir, uid + "_info.json")

        if not os.path.exists(glb_path) or not os.path.exists(f2l_path) or os.path.exists(info_path):
            continue

        try:
            f2l_dict = read_json(f2l_path)
        except Exception:
            print("Error json:", f2l_path)
            continue

        l2f_dict = {}
        for k, v in f2l_dict.items():
            k, v = int(k), int(v)
            l2f_dict.setdefault(v, []).append(k)

        try:
            mesh = trimesh.load(glb_path, force="mesh", process=False)
        except Exception as e:
            print(f"[FAIL load mesh] {uid}: {e}")
            continue

        info = compute_part_bbox_weights(mesh, l2f_dict)
        if info is None:
            continue

        valid_uids.append(uid)
        write_json(info, info_path)

    return valid_uids


# =========================================================
# Stage 2: post_process_info2 (fixed signature; uses passed anno_infos_root)
# =========================================================

def post_process_info2(valid_uids, anno_infos_root, save_path):
    weights_statistic = []
    for uid in tqdm(valid_uids, total=len(valid_uids), desc="info2-stats"):
        ins_dir = os.path.join(anno_infos_root, uid)
        info_path = os.path.join(ins_dir, uid + "_info.json")
        info = read_json(info_path)
        weights_statistic.append(np.array(info["weights"], dtype=np.float32))

    if len(weights_statistic) == 0:
        raise RuntimeError("No valid weights found; check your data.")

    weights_statistic = np.concatenate(weights_statistic)
    weights_statistic = np.sort(weights_statistic)[::-1]

    bin_resolution = 10  # percentage
    weight_bound = []
    for i in range(1, 100 // bin_resolution):
        idx = (weights_statistic.shape[0] // (100 // bin_resolution)) * i
        idx = min(idx, weights_statistic.shape[0] - 1)
        weight_bound.append(float(weights_statistic[idx]))

    print("priority weight bound:", weight_bound)

    for uid in tqdm(valid_uids, total=len(valid_uids), desc="info2-write"):
        ins_dir = os.path.join(anno_infos_root, uid)
        info_path = os.path.join(ins_dir, uid + "_info.json")
        info = read_json(info_path)

        bboxes = np.array(info["bboxes"], dtype=np.float32)  # (p,2,3)
        centers = (bboxes[:, 0] + bboxes[:, 1]) / 2.0
        weights = np.array(info["weights"], dtype=np.float32)

        ordered_part_level = np.digitize(weights, weight_bound)
        same_level_order = np.arange(len(weights))

        for level in np.unique(ordered_part_level):
            mask = ordered_part_level == level
            # original comment says index=1 is z axis for objaverse; keep as-is
            sort_idx = np.argsort(centers[mask, 1])
            same_level_order[mask] = same_level_order[mask][sort_idx]

        info["ordered_part_level"] = ordered_part_level[same_level_order].tolist()
        info["weights"] = weights[same_level_order].tolist()
        info["bboxes"] = [info["bboxes"][i] for i in same_level_order]
        info["ordered_faceid"] = [info["ordered_faceid"][i] for i in same_level_order]
        info["ordered_face_label"] = [info["ordered_face_label"][i] for i in same_level_order]

        write_json(info, info_path)

    safe_makedirs(os.path.dirname(save_path))
    write_json({"weight_bound": weight_bound, "uids": valid_uids}, save_path)

    valid_txt = os.path.join(os.path.dirname(save_path), "valid_ins.txt")
    with open(valid_txt, "w") as f:
        f.write("\n".join(valid_uids))


# =========================================================
# Stage 2.5: Ensure textured_part_glbs match ordered_face_label order
# =========================================================

def reorder_or_export_parts_to_match_info(anno_infos_root, textured_part_glbs_root, valid_uids):
    """
    Your render stage assumes:
      len(textured_part_glbs/<uid>/*.glb) == len(info['ordered_part_level'])
    and it uses:
      org_part_id = info['ordered_face_label'][cur_part_rank]
    then loads part files by listing directory.

    To make this robust, we ensure that for each uid:
      textured_part_glbs/<uid>/<org_part_id>.glb exists for every org_part_id in ordered_face_label.
    """
    for uid in tqdm(valid_uids, desc="sync-parts"):
        ins_dir = os.path.join(anno_infos_root, uid)
        glb_path = os.path.join(ins_dir, uid + "_segmented.glb")
        info_path = os.path.join(ins_dir, uid + "_info.json")
        if not os.path.exists(info_path):
            continue
        info = read_json(info_path)

        ordered_face_label = info.get("ordered_face_label", [])
        ordered_faceid = info.get("ordered_faceid", [])
        if len(ordered_face_label) == 0 or len(ordered_faceid) == 0:
            continue

        out_dir = os.path.join(textured_part_glbs_root, uid)
        safe_makedirs(out_dir)

        # Export missing parts directly from segmented mesh (guaranteed consistent)
        mesh = trimesh.load(glb_path, force="mesh", process=False)

        for rank, org_part_id in enumerate(ordered_face_label):
            out_path = os.path.join(out_dir, f"{org_part_id}.glb")
            if os.path.exists(out_path):
                continue
            faces = ordered_faceid[rank]
            part_mesh = mesh.submesh([faces], append=True, repair=False)
            if part_mesh is None or len(part_mesh.faces) == 0:
                continue
            try:
                export_trimesh_glb(part_mesh, out_path)
            except Exception as e:
                print(f"[WARN export missing] {uid} org_part_id {org_part_id}: {e}")


# =========================================================
# Stage 3: Render max-visible masks (optional)
# =========================================================

@torch.no_grad()
def post_process_render_mask(anno_infos_root, textured_part_glbs_root, valid_uids, max_visible_info_save_path, device="cuda"):
    if flex_render is None or kal is None:
        raise RuntimeError("flex_render/kaolin not available. Install them or run with --skip_render.")

    cameras = flex_render.get_rotate_camera_batch(
        8,
        iter_res=[512, 512],
        cam_radius=1.59,
        device=device,
        rot_yx_90=True,
        azimuth=[-np.pi / 2, np.pi / 2 * 3],
    )

    infos = {}
    unvisible_ins = []
    unvalid_ins = []

    for ins in tqdm(valid_uids, total=len(valid_uids), desc="render-mask"):
        part_ins_dir = os.path.join(textured_part_glbs_root, ins)
        glb_path = os.path.join(anno_infos_root, ins, ins + "_segmented.glb")
        info_path = os.path.join(anno_infos_root, ins, ins + "_info.json")

        if not os.path.exists(part_ins_dir) or not os.path.exists(glb_path) or not os.path.exists(info_path):
            continue

        info = read_json(info_path)

        mesh = trimesh.load(glb_path, process=False, force="mesh")
        mesh, _, _, _ = normalize_mesh_to_05(mesh)
        mesh_v = torch.as_tensor(np.array(mesh.vertices, dtype=np.float32), device=device)
        mesh_f = torch.as_tensor(np.array(mesh.faces, dtype=np.int64), device=device)

        part_files = [p for p in os.listdir(part_ins_dir) if p.endswith(".glb")]
        part_ids = []
        for p in part_files:
            try:
                part_ids.append(int(os.path.splitext(p)[0]))
            except Exception:
                continue

        if len(part_ids) == 0:
            continue

        num_parts = len(info.get("ordered_part_level", []))
        if num_parts == 0:
            continue

        if num_parts != len(part_ids):
            # It's safer to enforce equality; otherwise labels won't align.
            print(f"Error part number for {ins}: info={num_parts} dir={len(part_ids)}")
            unvalid_ins.append(ins)
            continue

        part_id_mapping = info.get("ordered_face_label", None)

        mesh_kal = kal.rep.SurfaceMesh(mesh_v, mesh_f)
        render_targets = flex_render.render_mesh(mesh_kal, cameras, [512, 512], return_types=["face_id", "depth"])
        face_id = render_targets["face_id"].long().squeeze(-1)

        mesh_label = torch.zeros((mesh_f.shape[0],), dtype=torch.long, device=device)
        for cur_part_rank in range(num_parts):
            mesh_label[info["ordered_faceid"][cur_part_rank]] = cur_part_rank + 1
        mesh_label_ = mesh_label + 1
        mesh_label_ = torch.cat((torch.zeros_like(mesh_label[:1]), mesh_label_), dim=0)
        render_labels = mesh_label_[face_id]  # (v,h,w)

        ins_info = {}
        for cur_part_rank in range(num_parts):
            cur_part_mesh_unnorm = mesh.submesh([info["ordered_faceid"][cur_part_rank]], append=True, repair=False)
            part_mesh_v = torch.as_tensor(np.array(cur_part_mesh_unnorm.vertices, dtype=np.float32), device=device)
            part_mesh_f = torch.as_tensor(np.array(cur_part_mesh_unnorm.faces, dtype=np.int64), device=device)
            org_part_id = int(part_id_mapping[cur_part_rank])

            mesh_kal_part = kal.rep.SurfaceMesh(part_mesh_v, part_mesh_f)
            _ = flex_render.render_mesh(mesh_kal_part, cameras, [512, 512], return_types=["mask"])

            mask = render_labels == (cur_part_rank + 2)
            mask_sum = mask.sum(dim=[1, 2])  # (v,)
            max_visible_view_id = int(mask_sum.argmax().item())

            if int(mask_sum.max().item()) == 0:
                unvisible_ins.append(f"{ins}_{org_part_id}")

            indices = torch.nonzero(mask[max_visible_view_id], as_tuple=False)
            if indices.numel() == 0:
                bbox2d = (-1, -1, -1, -1)
            else:
                y = indices[:, 0]
                x = indices[:, 1]
                bbox2d = (int(x.min().item()), int(y.min().item()), int(x.max().item()), int(y.max().item()))

            ins_info[org_part_id] = {"max_visible_view_id": max_visible_view_id, "bbox2d_max_visible": bbox2d}

        infos[ins] = ins_info

    safe_makedirs(os.path.dirname(max_visible_info_save_path))
    with open(max_visible_info_save_path, "w") as f:
        json.dump(infos, f, indent=4)


# =========================================================
# Main
# =========================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet", help="Dataset root")
    ap.add_argument("--global_info_save_path", type=str, default="/scratch3/qin017/dataset/partgen/raw/shapenet/fixed_shapenet/global_info.json", help="Save global info json")
    ap.add_argument("--max_visible_info_save_path", type=str, default="/scratch3/qin017/dataset/partgen/raw/shapenet/fixed_shapenet/max_visible.json", help="Save visibility info json")
    ap.add_argument("--anno_info_path", type=str, default="/scratch3/qin017/dataset/partgen/raw/shapenet/fixed_shapenet/anno_infos")
    # ap.add_argument("--glb_dirname", type=str, default="glbs", help="Folder under data_root containing input glbs")
    ap.add_argument("--max_parts", type=int, default=0, help="Cap number of parts per instance (0 = no cap)")
    ap.add_argument("--skip_render", action="store_true", help="Skip CUDA render visibility stage")
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu (render requires cuda)")
    args = ap.parse_args()

    data_root = args.data_root
    glb_root = os.path.join(data_root)
    anno_infos_root = args.anno_info_path
    textured_part_glbs_root = os.path.join(data_root, "textured_part_glbs")

    if not os.path.exists(glb_root):
        raise FileNotFoundError(f"Input glb folder not found: {glb_root}")

    safe_makedirs(anno_infos_root)
    safe_makedirs(textured_part_glbs_root)

    glb_paths = sorted(glob.glob(os.path.join(glb_root, "*.glb")))
    if len(glb_paths) == 0:
        raise RuntimeError(f"No .glb found in {glb_root}")

    # Stage 0: build instance folders + face2label + per-part glbs
    ok_uids = []
    for p in tqdm(glb_paths, desc="prepare"):
        uid, ok = prepare_instance_from_glb(
            p,
            anno_infos_root=anno_infos_root,
            textured_part_glbs_root=textured_part_glbs_root,
            max_parts=args.max_parts,
        )
        if ok:
            ok_uids.append(uid)

    # Stage 1: info1
    valid_uids = post_process_info1(anno_infos_root=anno_infos_root)

    # Intersect with prepared ok_uids to be safe
    valid_uids = [u for u in valid_uids if u in set(ok_uids)]
    if len(valid_uids) == 0:
        raise RuntimeError("No valid instances after info1.")

    # Stage 2: info2
    post_process_info2(valid_uids, anno_infos_root=anno_infos_root, save_path=args.global_info_save_path)

    # Stage 2.5: Ensure parts exist for ordered_face_label
    reorder_or_export_parts_to_match_info(anno_infos_root, textured_part_glbs_root, valid_uids)

    # Stage 3: render masks (optional)
    if not args.skip_render:
        if args.device != "cuda":
            raise ValueError("Render stage requires --device cuda (default). Use --skip_render to skip.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; run with --skip_render.")
        post_process_render_mask(
            anno_infos_root=anno_infos_root,
            textured_part_glbs_root=textured_part_glbs_root,
            valid_uids=valid_uids,
            max_visible_info_save_path=args.max_visible_info_save_path,
            device=args.device,
        )
    else:
        print("[SKIP] render stage skipped (no max-visible info will be produced).")


if __name__ == "__main__":
    import glob
    main()
