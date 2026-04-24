#!/bin/bash
#SBATCH --job-name=pre_objaverse
#SBATCH --account=OD-236096
#SBATCH --time=72:00:00
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=logs/objaverse_pre_%j.out
#SBATCH --error=logs/objaverse_pre_%j.err

export PYOPENGL_PLATFORM=egl
conda activate p3d-2

MERGED=/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet
PRE=/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet
SCRIPT=/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/calculate_iou.py

cd /scratch3/qin017/codebase/2025/PartCrafter-JAN
export PYTHONPATH=$(pwd)

find "$MERGED" -name "*.glb" | while read glb; do

    uid=$(basename "$glb" .glb)
    out_dir="$PRE/$uid"
    iou_file="$out_dir/iou.json"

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