# Adapted from OLD v3
import argparse
import os
import json
import time
import gc
from glob import glob
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from accelerate.utils import set_seed

from src.utils.data_utils import get_colored_mesh_composition
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
from src.utils.image_utils import prepare_image
from src.models.briarmbg import BriaRMBG
from src.utils.metric_utils import compute_cd_and_f_score_in_training, compute_IoU
from sklearn.neighbors import NearestNeighbors

MAX_NUM_PARTS = 16
ICP_ITERATIONS = 50

# # ---------------- Nearest Neighbors ---------------- #
# def compute_nearest_neighbors(points1: np.ndarray, points2: np.ndarray, K: int = 1, metric: str = 'l2', return_nn: bool = False):
#     if points1.ndim == 3:
#         points1 = points1.squeeze(0)
#     if points2.ndim == 3:
#         points2 = points2.squeeze(0)
#     nn = NearestNeighbors(n_neighbors=K, metric=metric).fit(points2)
#     dists, idx = nn.kneighbors(points1)
#     knn = points2[idx] if return_nn else None
#     return dists, idx, knn

# # ---------------- Rigid Transform ---------------- #
# def compute_rigid_transform(A, B):
#     centroid_A = A.mean(dim=1, keepdim=True)
#     centroid_B = B.mean(dim=1, keepdim=True)
#     AA = A - centroid_A
#     BB = B - centroid_B
#     H = torch.matmul(AA.transpose(1, 2), BB)
#     U, S, Vt = torch.svd(H)
#     V = Vt.transpose(1, 2)
#     R = torch.matmul(V, U.transpose(1, 2))
#     det_R = torch.det(R)
#     ones = torch.ones_like(det_R)
#     diag = torch.diag_embed(torch.stack([ones, ones, det_R], dim=1))
#     R = torch.matmul(torch.matmul(V, diag), U.transpose(1, 2))
#     t = centroid_B.transpose(1, 2) - torch.matmul(R, centroid_A.transpose(1, 2))
#     return R, t

# ---------------- Conversions ---------------- #
def trimesh_to_tensor(mesh: trimesh.Trimesh, device="cuda") -> torch.Tensor:
    verts = torch.from_numpy(mesh.vertices).float().to(device)
    return verts.unsqueeze(0)

def np_to_tensor(points: np.ndarray, device="cuda") -> torch.Tensor:
    return torch.from_numpy(points).float().to(device).unsqueeze(0)

# ---------------- ICP ---------------- #
def icp(src: torch.Tensor, dst: torch.Tensor, max_iterations=20, tolerance=1e-5):
    src_transformed = src.clone()
    prev_error = float("inf")
    B = src.shape[0]
    cumulative_R = torch.eye(3, device=src.device).unsqueeze(0).repeat(B, 1, 1)
    cumulative_t = torch.zeros((B, 3, 1), device=src.device)
    for i in range(max_iterations):
        dists = torch.cdist(src_transformed, dst)
        nn_indices = dists.argmin(dim=2)
        nearest_neighbors = torch.gather(dst, 1, nn_indices.unsqueeze(-1).expand(-1, -1, 3))
        R, t = compute_rigid_transform(src_transformed, nearest_neighbors)
        src_transformed = torch.matmul(src_transformed, R.transpose(1, 2)) + t.transpose(1, 2)
        cumulative_R = torch.matmul(R, cumulative_R)
        cumulative_t = torch.matmul(R, cumulative_t) + t
        mean_error = torch.mean(torch.norm(src_transformed - nearest_neighbors, dim=2))
        if torch.abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error
    return src_transformed, cumulative_R, cumulative_t

# ---------------- Dataset ---------------- #
class ImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        base_name = os.path.basename(os.path.dirname(path))
        npy_path = os.path.join(os.path.dirname(path), "points.npy")
        gt_pts_obj = np.load(npy_path, allow_pickle=True).item()["object"]["surface_points"]
        return {"image": image, "path": path, "base_name": base_name, "gt_pts_obj": gt_pts_obj}

def collate_fn(batch):
    return {
        "image": [item["image"] for item in batch],
        "path": [item["path"] for item in batch],
        "base_name": [item["base_name"] for item in batch],
        "gt_pts_obj": [item["gt_pts_obj"] for item in batch]
    }

# ---------------- Run TripOSG ---------------- #
@torch.no_grad()
def run_triposg(pipe, image_input, num_parts, rmbg_net, seed, num_tokens=1024,
                num_inference_steps=50, guidance_scale=7.0, max_num_expanded_coords=1e9,
                use_flash_decoder=False, rmbg=False, dtype=torch.float16, device="cuda"):
    img_pil = prepare_image(image_input, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=rmbg_net) if rmbg else image_input
    start_time = time.time()
    outputs = pipe(
        image=[img_pil] * num_parts,
        attention_kwargs={"num_parts": num_parts},
        num_tokens=num_tokens,
        generator=torch.Generator(device=pipe.device).manual_seed(seed),
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        max_num_expanded_coords=max_num_expanded_coords,
        use_flash_decoder=use_flash_decoder,
    ).meshes

    # ---- CLEAN MEMORY BETWEEN PIPE RUNS ----
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()

    end_time = time.time()
    print(f"Time elapsed: {end_time - start_time:.2f}s for {num_parts} parts")
    for i in range(len(outputs)):
        if outputs[i] is None:
            outputs[i] = trimesh.Trimesh(vertices=[[0,0,0]], faces=[[0,0,0]])
    return outputs, img_pil

# ---------------- Helpers ---------------- #
def load_existing_results(export_dir):
    metrics_json_path = os.path.join(export_dir, "metrics_partial.json")
    existing_results = []
    processed_images = set()
    if os.path.exists(metrics_json_path):
        try:
            with open(metrics_json_path, "r") as jf:
                existing_results = json.load(jf)
                processed_images = set(res["image"] for res in existing_results if "image" in res)
                print(f"✅ Loaded {len(existing_results)} existing results from {metrics_json_path}")
        except json.JSONDecodeError:
            print(f"⚠️ Warning: Could not parse {metrics_json_path}, starting fresh.")
    return existing_results, processed_images

def save_partial_results(export_dir, new_results, existing_results):
    os.makedirs(export_dir, exist_ok=True)
    metrics_json_path = os.path.join(export_dir, "metrics_partial.json")
    existing_map = {res["image"]: res for res in existing_results if "image" in res}
    for res in new_results:
        if res["image"] not in existing_map:
            existing_results.append(res)
    with open(metrics_json_path, "w") as jf:
        json.dump(existing_results, jf, indent=4)
    print(f"✅ Saved partial results ({len(new_results)} new, {len(existing_results)} total)")

def save_metrics_to_files(export_dir, all_cds, all_f1s, all_ious):
    metrics_json_path = os.path.join(export_dir, "metrics_partial.json")
    per_image_results = []
    if os.path.exists(metrics_json_path):
        with open(metrics_json_path, "r") as jf:
            per_image_results = json.load(jf)
    mean_cd = float(np.mean(all_cds)) if all_cds else 1e6
    mean_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0
    mean_iou = float(np.mean(all_ious)) if all_ious else 0.0
    results_dict = {
        "dataset_mean_cd": mean_cd,
        "dataset_mean_f1": mean_f1,
        "dataset_mean_iou": mean_iou,
        "per_image_metrics": per_image_results
    }
    metrics_final_path = os.path.join(export_dir, "metrics.json")
    with open(metrics_final_path, "w") as jf:
        json.dump(results_dict, jf, indent=4)
    print(f"✅ Final metrics saved to {metrics_final_path}")

def load_paint_ids() -> list:
    txt_path = Path("/scratch3/qin017/codebase/2025/PartCrafter/midi_eval_output/20251024_22_06_08/paint_item_ids.txt")
    with txt_path.open("r") as f:
        ids = [line.strip() for line in f if line.strip()]
    return ids

# ---------------- Main ---------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="/scratch3/qin017/codebase/2025/PartCrafter/preprocessed_data/abo")
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_tokens", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--use_flash_decoder", action="store_true")
    parser.add_argument("--rmbg", action="store_true")
    parser.add_argument("--dataset_type", type=str, default=None, choices=["abo", "3dfront", "shapenet", "objaverse"])
    args = parser.parse_args()

    set_seed(args.seed)

    # --------- NEW: multi-GPU aware device selection ----------
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        local_rank = -1
        device = "cpu"

    print(f"[Rank {local_rank}] Using device: {device}")
    dtype = torch.float16

    # ---------------- Dataset ---------------- #
    if args.dataset_type is None:
        switch args.dataset_dir.split("/")[-1]:
            case "abo":
                args.dataset_type = "abo"
            case "preprocessed_3dfront":
                args.dataset_type = "3dfront"
            case "preprocessed_shapenet":
                args.dataset_type = "shapenet"
            case "preprocessed_objaverse":
                args.dataset_type = "objaverse"

    # if args.dataset_type == "3dfront":
    #     image_paths = 
    image_paths = glob(os.path.join(args.dataset_dir, "**/rendering.png"), recursive=True)
    dataset = ImageDataset(image_paths)
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # ---------------- Load Models ---------------- #
    partcrafter_weights_dir = "pretrained_weights/PartCrafter"
    rmbg_weights_dir = "pretrained_weights/RMBG-1.4"
    pipe: PartCrafterPipeline = PartCrafterPipeline.from_pretrained(partcrafter_weights_dir).to(device, dtype)
    rmbg_net = BriaRMBG.from_pretrained(rmbg_weights_dir).to(device)
    rmbg_net.eval()
    set_seed(args.seed)

    export_dir = args.output_dir
    existing_results, processed_images = load_existing_results(export_dir)

    # ---------------- Evaluation Loop ---------------- #
    all_cds, all_f1s, all_ious = [], [], []
    new_results_batch = []
    errors = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        images, paths, base_names, gt_pts_objs = batch["image"], batch["path"], batch["base_name"], batch["gt_pts_obj"]
        for img, path, base_name, gt_pts_obj in zip(images, paths, base_names, gt_pts_objs):
            if base_name in processed_images:
                print(f"Skipping {base_name} (already processed)")
                continue
            try:
                start_time_image = time.time()

                # --- Load number of parts ---
                num_parts_json = os.path.join(os.path.dirname(path), "num_parts.json")
                if os.path.exists(num_parts_json):
                    with open(num_parts_json, "r") as jf:
                        num_parts_dict = json.load(jf)
                    num_parts = max(1, min(MAX_NUM_PARTS, int(num_parts_dict.get("num_parts", 1))))
                else:
                    num_parts = 1

                # --- Generate predicted meshes ---
                outputs, _ = run_triposg(
                    pipe, img, num_parts, rmbg_net, args.seed,
                    num_tokens=args.num_tokens,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    use_flash_decoder=args.use_flash_decoder,
                    rmbg=args.rmbg, dtype=dtype, device=device
                )
                elapsed_time = time.time() - start_time_image

                # --- Save predicted meshes ---
                img_export_dir = os.path.join(export_dir, base_name)
                os.makedirs(img_export_dir, exist_ok=True)
                for i, mesh in enumerate(outputs):
                    mesh.export(os.path.join(img_export_dir, f"part_{i:02}.glb"))
                merged_mesh = get_colored_mesh_composition(outputs)
                merged_mesh.export(os.path.join(img_export_dir, "object.glb"))

                # --- Prepare GT tensor & mesh ---
                tgt_tensor = np_to_tensor(gt_pts_obj, device=device)
                gt_mesh_path = os.path.join(os.path.dirname(path), "object.glb")
                gt_mesh = trimesh.load(gt_mesh_path, force='mesh') if os.path.exists(gt_mesh_path) else None

                # --- ICP & metrics ---
                parts_cd, parts_f, parts_iou = [], [], []
                for mesh in outputs:
                    src_tensor = trimesh_to_tensor(mesh, device=device)
                    src_aligned, _, _ = icp(src_tensor, tgt_tensor, max_iterations=ICP_ITERATIONS)
                    mesh.vertices = src_aligned.squeeze(0).cpu().numpy()
                    del src_tensor, src_aligned

                    cd, f = compute_cd_and_f_score_in_training(gt_pts_obj, mesh)
                    iou = compute_IoU(gt_mesh, mesh) if gt_mesh else 0.0
                    parts_cd.append(cd or 1e6)
                    parts_f.append(f or 0.0)
                    parts_iou.append(iou or 0.0)

                image_cd, image_f1, image_iou = np.mean(parts_cd), np.mean(parts_f), np.mean(parts_iou)
                all_cds.append(image_cd)
                all_f1s.append(image_f1)
                all_ious.append(image_iou)

                new_results_batch.append({
                    "image": base_name,
                    "num_parts": num_parts,
                    "cd": float(image_cd),
                    "f1": float(image_f1),
                    "iou": float(image_iou),
                    "elapsed_time": float(elapsed_time)
                })

                # ---------------- CLEAN GPU MEMORY COMPLETELY ---------------- #
                try:
                    # Delete Python references
                    del outputs
                    del merged_mesh
                    del parts_cd, parts_f, parts_iou
                    del tgt_tensor
                    if gt_mesh is not None:
                        del gt_mesh

                    if torch.cuda.is_available():
                        # Make sure GPU has finished everything
                        torch.cuda.synchronize()
                        # Clear PyTorch GPU allocator caches
                        torch.cuda.empty_cache()
                        # Collect interprocess cached memory
                        torch.cuda.ipc_collect()

                    # CPU garbage collector
                    gc.collect()

                except Exception as e_cleanup:
                    print(f"[MemoryCleanup] ⚠️ Cleanup failed: {e_cleanup}")

                # --- Save partial results every 20 images ---
                if len(new_results_batch) >= 20:
                    save_partial_results(export_dir, new_results_batch, existing_results)
                    new_results_batch = []
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

            except Exception as e:
                print(f"❌ Error processing {base_name}: {repr(e)}")
                errors.append({"image": base_name, "path": path, "error": str(e)})
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue

    # --- Save remaining results & final metrics ---
    if new_results_batch:
        save_partial_results(export_dir, new_results_batch, existing_results)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    save_metrics_to_files(export_dir, all_cds, all_f1s, all_ious)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("🎉 Evaluation complete!")
