#!/bin/bash

MERGED=/scratch3/qin017/dataset/partgen/raw/shapenet/merged_shapenet
PRE=/scratch3/qin017/dataset/partgen/raw/shapenet/preprocessed_shapenet
SCRIPT=/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/calculate_iou.py
OVERSEG_LIST=/scratch3/qin017/dataset/partgen/raw/shapenet/oversegmented_mesh_list.txt

cd /scratch3/qin017/codebase/2025/PartCrafter-JAN
export PYTHONPATH=$(pwd)

> "$OVERSEG_LIST"

checked=0
overseg=0
ran_iou=0
missing_np=0

while IFS= read -r -d '' glb; do
    ((checked++))

    uid=$(basename "$glb" .glb)

    np_file="$PRE/$uid/num_parts.json"
    iou_file="$PRE/$uid/iou.json"

    ################################
    # STRICT: Require num_parts first
    ################################
    if [ ! -f "$np_file" ]; then
        echo "[NO NUM_PARTS SKIP IOU] $uid"
        ((missing_np++))
        continue
    fi

    ################################
    # Read num_parts
    ################################
    if command -v jq &> /dev/null; then
        num_parts=$(jq '.num_parts' "$np_file" 2>/dev/null)
    else
        num_parts=$(grep -o '[0-9]\+' "$np_file" | head -1)
    fi

    ################################
    # Overseg filter
    ################################
    if [ "$num_parts" -gt 16 ]; then
        echo "$glb" >> "$OVERSEG_LIST"
        echo "[OVERSEG SKIP IOU] $uid ($num_parts)"
        ((overseg++))
        continue
    fi

    ################################
    # Normal IoU compute
    ################################
    if [ ! -f "$iou_file" ]; then
        echo "[RUN IOU] $uid"

        python "$SCRIPT" \
            --input "$glb" \
            --output "$PRE"

        ((ran_iou++))
    fi

done < <(find "$MERGED" -type f -name "*.glb" -print0)

echo "================================"
echo "Checked        : $checked"
echo "Oversegmented  : $overseg"
echo "IoU Ran        : $ran_iou"
echo "Missing np.json: $missing_np"
