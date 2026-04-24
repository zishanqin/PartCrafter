import torch
from pytorch3d.ops import knn_points

from chamfer_distance import ChamferDistance


# Compute metrics
def compute_chamfer_distance(
    pred: torch.Tensor, gt: torch.Tensor, chamfer_distance_cls: torch.nn.Module = None
):
    """
    Compute Chamfer Distance between predicted and ground truth point clouds.

    Args:
        pred (torch.Tensor): Predicted point cloud of shape (B, N, 3)
        gt (torch.Tensor): Ground truth point cloud of shape (B, M, 3)

    Returns:
        torch.Tensor: Chamfer Distance for each batch
    """
    if chamfer_distance_cls is None:
        chamfer_distance_cls = ChamferDistance().to(pred.device)

    # Compute Chamfer Distance
    dist1, dist2 = chamfer_distance_cls(pred, gt)

    # Average the distances
    dist1 = dist1.mean(dim=1)
    dist2 = dist2.mean(dim=1)

    return dist1 + dist2, dist1, dist2


def compute_fscore(pred, gt, tau=0.1, chunk_size=2048):
    """
    Compute F-Score between predicted and ground truth point clouds.

    Args:
        pred (torch.Tensor): Predicted point cloud of shape (B, N, 3)
        gt (torch.Tensor): Ground truth point cloud of shape (B, M, 3)
        tau (float): Distance threshold for F-score
        chunk_size (int): Size of chunks to process at a time

    Returns:
        torch.Tensor: F-Score for each batch
    """
    B, N, _ = pred.shape
    _, M, _ = gt.shape

    # Initialize tensors to store minimal distances
    min_dists_pred_to_gt = torch.zeros(B, N, device=pred.device)
    min_dists_gt_to_pred = torch.zeros(B, M, device=gt.device)

    for b in range(B):
        pred_b = pred[b]  # (N, 3)
        gt_b = gt[b]  # (M, 3)

        # Process pred to gt in chunks
        for i in range(0, N, chunk_size):
            pred_chunk = pred_b[i : i + chunk_size]  # (chunk_size, 3)
            # Compute distances and get minimum
            dists = torch.cdist(
                pred_chunk.unsqueeze(0), gt_b.unsqueeze(0), p=2
            )  # (1, chunk_size, M)
            min_dists = dists.min(dim=2).values.squeeze(0)  # (chunk_size,)
            min_dists_pred_to_gt[b, i : i + chunk_size] = min_dists

        # Process gt to pred in chunks
        for i in range(0, M, chunk_size):
            gt_chunk = gt_b[i : i + chunk_size]  # (chunk_size, 3)
            # Compute distances and get minimum
            dists = torch.cdist(
                gt_chunk.unsqueeze(0), pred_b.unsqueeze(0), p=2
            )  # (1, chunk_size, N)
            min_dists = dists.min(dim=2).values.squeeze(0)  # (chunk_size,)
            min_dists_gt_to_pred[b, i : i + chunk_size] = min_dists

    # Determine matches within tau distance
    precision_matches = (min_dists_pred_to_gt < tau).float()  # (B, N)
    recall_matches = (min_dists_gt_to_pred < tau).float()  # (B, M)

    # Calculate precision and recall
    precision = precision_matches.sum(dim=1) / N  # (B,)
    recall = recall_matches.sum(dim=1) / M  # (B,)
    print(N, M)
    # exit()

    # Calculate F-Score
    fscore = (
        2 * (precision * recall) / (precision + recall + 1e-8)
    )  # Avoid division by zero

    return fscore


def voxelize(points, voxel_size, grid_size, min_bound):
    """
    Voxelize the point cloud.

    Args:
        points (torch.Tensor): Point cloud of shape (B, N, 3)
        voxel_size (float): Size of each voxel
        grid_size (int): Number of voxels along each dimension
        min_bound (torch.Tensor): Minimum bounds of the grid

    Returns:
        torch.Tensor: Voxel grid of shape (B, grid_size, grid_size, grid_size) with boolean type
    """
    # Shift points to positive grid and scale
    scaled_points = (points - min_bound) / voxel_size
    indices = torch.floor(scaled_points).long()

    # Clamp indices to grid size
    indices = indices.clamp(0, grid_size - 1)

    # Create voxel grid
    voxel_grid = torch.zeros(
        (points.shape[0], grid_size, grid_size, grid_size),
        device=points.device,
        dtype=torch.bool,
    )
    for b in range(points.shape[0]):
        voxel_grid[b, indices[b, :, 0], indices[b, :, 1], indices[b, :, 2]] = True

    return voxel_grid


def compute_volume_iou(pred, gt, voxel_size=0.05, grid_size=64, mode="pcd"):
    """
    Compute Volume IoU between predicted and ground truth point clouds.

    Args:
        pred (torch.Tensor): Predicted point cloud of shape (B, N, 3)
        gt (torch.Tensor): Ground truth point cloud of shape (B, N, 3)
        voxel_size (float): Size of each voxel
        grid_size (int): Number of voxels along each dimension
        mode (str): Mode of computing volume iou, either "pcd" or "bbox"

    Returns:
        torch.Tensor: Volume IoU for each batch
    """
    if mode == "pcd":
        # Define the grid bounds
        min_bound = torch.min(torch.min(pred, dim=1).values, dim=0).values
        max_bound = torch.max(torch.max(pred, dim=1).values, dim=0).values
        min_bound = torch.min(min_bound, torch.min(gt, dim=1).values.min(dim=0).values)
        max_bound = torch.max(max_bound, torch.max(gt, dim=1).values.max(dim=0).values)

        # Voxelize the point clouds
        pred_voxels = voxelize(pred, voxel_size, grid_size, min_bound)
        gt_voxels = voxelize(gt, voxel_size, grid_size, min_bound)

        # Compute intersection and union
        intersection = (pred_voxels & gt_voxels).sum(dim=(1, 2, 3)).float()
        union = (pred_voxels | gt_voxels).sum(dim=(1, 2, 3)).float()

        # Compute IoU
        iou = intersection / (union + 1e-8)

    elif mode == "bbox":
        # Compute bounding boxes
        pred_min = pred.min(dim=1).values
        pred_max = pred.max(dim=1).values
        gt_min = gt.min(dim=1).values
        gt_max = gt.max(dim=1).values

        # Compute intersection
        intersection_min = torch.max(pred_min, gt_min)
        intersection_max = torch.min(pred_max, gt_max)
        inter_dims = (intersection_max - intersection_min).clamp(min=0)
        inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

        # Compute union
        pred_dims = (pred_max - pred_min).clamp(min=0)
        pred_vol = pred_dims[:, 0] * pred_dims[:, 1] * pred_dims[:, 2]  # (B,)
        gt_dims = (gt_max - gt_min).clamp(min=0)
        gt_vol = gt_dims[:, 0] * gt_dims[:, 1] * gt_dims[:, 2]

        # Compute IoU
        union_vol = pred_vol + gt_vol - inter_vol
        iou = inter_vol / (union_vol + 1e-8)

    else:
        raise ValueError(f"Invalid mode: {mode}")

    return iou


# Utils
def compute_nearest_neighbors(src, dst, use_faiss=False):
    """
    Compute nearest neighbors from src → dst.

    Args:
        src: (B, N, 3) torch.Tensor
        dst: (B, M, 3) torch.Tensor
        use_faiss: bool. If True → FAISS, else PyTorch3D.

    Returns:
        nn_indices: (B, N) long tensor
    """
    B, N, _ = src.shape

    # ---- Case 1: Use FAISS (safe for large N/M) ----
    if use_faiss:
        import faiss

        # FAISS only supports float32 numpy arrays
        src_np = src.squeeze(0).detach().cpu().numpy().astype(np.float32)  # (N, 3)
        dst_np = dst.squeeze(0).detach().cpu().numpy().astype(np.float32)  # (M, 3)

        # Build index (L2)
        index = faiss.IndexFlatL2(3)
        index.add(dst_np)  # add M points

        # Query nearest neighbor for each src point
        _, I = index.search(src_np, 1)  # (N, 1)

        # Convert back to torch indices on GPU
        nn_indices = torch.from_numpy(I[:, 0]).long().unsqueeze(0).to(src.device)
        return nn_indices

    # ---- Case 2: Use PyTorch3D (for small clouds only) ----
    else:
        from pytorch3d.ops import knn_points
        knn = knn_points(src, dst, K=1)  # full NxM distances → OOM if clouds are large
        nn_indices = knn.idx.squeeze(-1)  # (B, N)
        return nn_indices



def compute_rigid_transform(A, B):
    """
    Compute the rigid transformation (R, t) that aligns A to B.

    Args:
        A (torch.Tensor): Source point cloud of shape (B, N, 3)
        B (torch.Tensor): Target point cloud of shape (B, N, 3)

    Returns:
        R (torch.Tensor): Rotation matrices of shape (B, 3, 3)
        t (torch.Tensor): Translation vectors of shape (B, 3, 1)
    """
    # Compute centroids
    centroid_A = A.mean(dim=1, keepdim=True)
    centroid_B = B.mean(dim=1, keepdim=True)

    # Center the points
    AA = A - centroid_A
    BB = B - centroid_B

    # Compute covariance matrix
    H = torch.matmul(AA.transpose(1, 2), BB)

    # Compute SVD
    U, S, Vt = torch.svd(H)
    V = Vt.transpose(1, 2)
    R = torch.matmul(V, U.transpose(1, 2))

    # Handle reflection case
    det_R = torch.det(R)
    ones = torch.ones_like(det_R)
    eye = torch.eye(3, device=R.device).unsqueeze(0).repeat(R.size(0), 1, 1)
    diag = torch.diag_embed(torch.stack([ones, ones, det_R], dim=1))
    R = torch.matmul(torch.matmul(V, diag), U.transpose(1, 2))

    # Compute translation
    t = centroid_B.transpose(1, 2) - torch.matmul(
        R, centroid_A.transpose(1, 2)
    )  # (B, 3, 1)

    return R, t


def icp(src, dst, max_iterations=50, tolerance=1e-5):
    """
    Perform ICP algorithm to align src to dst.

    Args:
        src (torch.Tensor): Source point cloud of shape (B, N, 3)
        dst (torch.Tensor): Destination point cloud of shape (B, M, 3)
        max_iterations (int): Maximum number of ICP iterations
        tolerance (float): Convergence tolerance

    Returns:
        torch.Tensor: Transformed source point cloud
        torch.Tensor: Cumulative rotation matrices of shape (B, 3, 3)
        torch.Tensor: Cumulative translation vectors of shape (B, 3, 1)
    """
    src_transformed = src.clone()
    prev_error = float("inf")

    # Initialize cumulative rotation and translation
    cumulative_R = (
        torch.eye(3, device=src.device).unsqueeze(0).repeat(src.shape[0], 1, 1)
    )
    cumulative_t = torch.zeros((src.shape[0], 3, 1), device=src.device)

    for i in range(max_iterations):
        # Step 1: Find nearest neighbors
        nn_indices = compute_nearest_neighbors(src_transformed, dst, use_faiss=False)
        B, N, _ = src_transformed.shape

        # Gather nearest neighbors
        nearest_neighbors = torch.gather(
            dst, 1, nn_indices.unsqueeze(-1).expand(-1, -1, 3)
        )

        # Step 2: Compute the transformation
        R, t = compute_rigid_transform(src_transformed, nearest_neighbors)

        # Step 3: Apply transformation
        src_transformed = torch.matmul(
            src_transformed, R.transpose(1, 2)
        ) + t.transpose(1, 2)

        # Update cumulative transformation
        cumulative_R = torch.matmul(R, cumulative_R)
        cumulative_t = torch.matmul(R, cumulative_t) + t

        # Step 4: Check for convergence
        mean_error = torch.mean(torch.norm(src_transformed - nearest_neighbors, dim=2))
        if torch.abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error

    return src_transformed, cumulative_R, cumulative_t

def icp_refined(src, dst, max_iterations=50, tolerance=1e-6, reject_outliers=True, reject_percentile=90):
    """
    High-quality ICP for precise geometric alignment (prioritizes accuracy).

    Args:
        src (torch.Tensor): Source point cloud (B, N, 3)
        dst (torch.Tensor): Target point cloud (B, M, 3)
        max_iterations (int): Max number of iterations
        tolerance (float): Early stopping threshold
        reject_outliers (bool): Whether to reject long correspondences
        reject_percentile (float): Percentile cutoff for distance filtering

    Returns:
        src_aligned (torch.Tensor): Transformed source
        cumulative_R (torch.Tensor): Rotation matrices (B, 3, 3)
        cumulative_t (torch.Tensor): Translation vectors (B, 3, 1)
    """
    device = src.device
    B, N, _ = src.shape
    src_aligned = src.clone()

    R_total = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)
    t_total = torch.zeros((B, 3, 1), device=device)
    prev_error = torch.full((B,), float("inf"), device=device)

    for it in range(max_iterations):
        # ---- 1️⃣ Find nearest neighbors both ways ---- #
        dists = torch.cdist(src_aligned, dst, p=2)
        nn_idx = torch.argmin(dists, dim=-1)
        nearest_dst = torch.gather(dst, 1, nn_idx.unsqueeze(-1).expand(-1, -1, 3))

        # (optional) bidirectional consistency (dst→src)
        if dst.shape[1] < src.shape[1]:
            back_idx = torch.argmin(torch.cdist(dst, src_aligned, p=2), dim=-1)
            valid_mask = torch.zeros_like(nn_idx, dtype=torch.bool)
            for b in range(B):
                valid_mask[b] = (torch.arange(nn_idx[b].numel(), device=device) == back_idx[nn_idx[b]])
            # Keep only mutual correspondences
            src_masked = torch.stack([s[m] for s, m in zip(src_aligned, valid_mask)])
            dst_masked = torch.stack([d[m] for d, m in zip(nearest_dst, valid_mask)])
        else:
            src_masked = src_aligned
            dst_masked = nearest_dst

        # ---- 2️⃣ Outlier rejection ---- #
        if reject_outliers:
            dist_vals = torch.norm(src_masked - dst_masked, dim=-1)
            cutoff = torch.quantile(dist_vals, reject_percentile / 100.0, dim=-1, keepdim=True)
            mask = dist_vals <= cutoff
            src_masked = torch.stack([s[m] for s, m in zip(src_masked, mask)])
            dst_masked = torch.stack([d[m] for d, m in zip(dst_masked, mask)])

        # ---- 3️⃣ Compute rigid transform ---- #
        src_centroid = src_masked.mean(dim=1, keepdim=True)
        dst_centroid = dst_masked.mean(dim=1, keepdim=True)
        src_centered = src_masked - src_centroid
        dst_centered = dst_masked - dst_centroid

        H = torch.bmm(src_centered.transpose(1, 2).double(), dst_centered.double())
        U, _, Vt = torch.linalg.svd(H)
        R = torch.bmm(Vt.transpose(1, 2), U.transpose(1, 2)).float()

        # Fix improper rotation (reflection)
        det = torch.det(R)
        mask = det < 0
        if mask.any():
            Vt[mask, 2, :] *= -1
            R[mask] = torch.bmm(Vt[mask].transpose(1, 2), U[mask].transpose(1, 2)).float()

        t = dst_centroid.transpose(1, 2) - torch.bmm(R, src_centroid.transpose(1, 2))

        # ---- 4️⃣ Apply transformation ---- #
        src_aligned = torch.bmm(src_aligned, R.transpose(1, 2)) + t.transpose(1, 2)

        # ---- 5️⃣ Accumulate transformation ---- #
        R_total = torch.bmm(R, R_total)
        t_total = torch.bmm(R, t_total) + t

        # ---- 6️⃣ Check convergence ---- #
        mean_error = torch.mean(torch.norm(src_masked - dst_masked, dim=2))
        delta_R = torch.norm(R - torch.eye(3, device=device), dim=[1, 2]).mean()
        delta_t = torch.norm(t, dim=[1, 2]).mean()

        if delta_R < tolerance and delta_t < tolerance:
            print(f"✅ Converged at iteration {it+1}")
            break

        if torch.allclose(mean_error, prev_error, atol=tolerance):
            print(f"⚖️ Error stabilized at iteration {it+1}")
            break

        prev_error = mean_error

    return src_aligned, R_total, t_total