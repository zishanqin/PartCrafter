#!/bin/bash -l
#SBATCH --job-name=pre_objaverse
#SBATCH --account=OD-236096
#SBATCH --time=72:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/objaverse_pre_%j.out
#SBATCH --error=logs/objaverse_pre_%j.err

set -e
set -o pipefail

echo "===== JOB START ====="
date
hostname
pwd

# -------------------------
# Create logs folder safely
# -------------------------
mkdir -p logs

# -------------------------
# Load conda properly
# -------------------------
# source ~/miniconda3/etc/profile.d/conda.sh
conda activate p3d-2

# Debug
which python
python -V

# -------------------------
# Environment
# -------------------------
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1

# Optional but sometimes needed on HPC
export MESA_GL_VERSION_OVERRIDE=4.5

# -------------------------
# Paths
# -------------------------
MERGED=/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/80K_glbs
PRE=/scratch3/qin017/dataset/partgen/raw/objaverse/20251112/preprocessed
SCRIPT=/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/calculate_iou.py
CODE=/scratch3/qin017/codebase/2025/PartCrafter-JAN

cd "$CODE"
export PYTHONPATH="$CODE"

echo "PYTHONPATH=$PYTHONPATH"

# -------------------------
# Main Loop
# -------------------------
echo "Starting preprocessing loop..."

find "$MERGED" -name "*.glb" | while read glb; do

    uid=$(basename "$glb" .glb)
    out_dir="$PRE"
    iou_file="$out_dir/$uid/iou.json"

    if [ ! -f "$iou_file" ]; then
        echo "[RUN] $uid"

        mkdir -p "$out_dir"

        python "$SCRIPT" \
            --input "$glb" \
            --output "$out_dir"

    else
        echo "[SKIP] $uid"
    fi

done

echo "===== JOB DONE ====="
date
