import subprocess
from pathlib import Path
from tqdm import tqdm
import shutil
import argparse
import sys

# =======================
# DATASET ROOT REGISTRY
# =======================
DATASET_ROOTS = {
    "3dfront": Path("/scratch3/qin017/dataset/partgen/raw/3dfront/preprocessed_3d_front"),
    # "abo": Path("/scratch3/qin017/dataset/partgen/raw/abo/preprocessed"),
    # "objaverse": Path("/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/preprocessed"),
    "partverse": Path("/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/preprocessed"),
}

RMBG_SCRIPT = Path(
    "/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/rmbg.py"
)
PYTHON = "python"

# =======================
# ARGPARSE
# =======================
parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    type=str,
    required=True,
    choices=list(DATASET_ROOTS.keys()) + ["custom"],
    help="Dataset name (e.g. 3dfront, abo, objaverse, partverse)"
)
parser.add_argument(
    "--root",
    type=str,
    default=None,
    help="Optional override root path (required if dataset=custom)"
)
args = parser.parse_args()

# =======================
# RESOLVE ROOT
# =======================
if args.dataset == "custom":
    if args.root is None:
        print("[ERROR] --root must be provided when dataset=custom")
        sys.exit(1)
    ROOT = Path(args.root)
else:
    ROOT = DATASET_ROOTS[args.dataset]

if not ROOT.exists():
    print(f"[ERROR] ROOT does not exist: {ROOT}")
    sys.exit(1)

print(f"[INFO] Dataset      : {args.dataset}")
print(f"[INFO] Root directory: {ROOT}")

# =======================
# FIND ALL rendering_*.png
# =======================
renderings = sorted(
    p for p in ROOT.rglob("rendering_*.png")
    if not p.name.endswith("_rmbg.png")
)

print(f"[INFO] Found {len(renderings)} rendering PNGs")

# =======================
# PROCESS
# =======================
for img in tqdm(renderings, desc="RMBG per view"):
    out_dir = img.parent
    view_name = img.stem                      # rendering_00
    final_out = out_dir / f"{view_name}_rmbg.png"

    # Skip if already done
    if final_out.exists():
        continue

    # rmbg.py writes to <output>/<mesh_name>/rendering_rmbg.png
    tmp_root = out_dir.parent
    mesh_name = out_dir.name
    tmp_out = tmp_root / mesh_name / "rendering_rmbg.png"

    cmd = [
        PYTHON,
        str(RMBG_SCRIPT),
        "--input", str(img),
        "--output", str(tmp_root),
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        print(f"[FAIL] rmbg crashed on {img}")
        continue

    if not tmp_out.exists():
        print(f"[FAIL] no output for {img}")
        continue

    # Rename to rendering_xx_rmbg.png
    shutil.move(tmp_out, final_out)

print("\n✅ RMBG per-view pass finished")
