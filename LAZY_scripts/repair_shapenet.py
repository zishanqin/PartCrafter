import os
import shutil
import subprocess

PYTHON = "python"
SCRIPT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/render.py"

TEST_GLB_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/glbs"
VALID_GLB_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/valid_shapenet_glbs"

PRE_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/test/preprocessed"
ID_LIST = "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/test_id.txt"

REQUIRED_FILES = [
    "rendering.png",
    "points.npy",
    "num_parts.json",
    "iou.json",
]

os.makedirs(TEST_GLB_ROOT, exist_ok=True)
os.makedirs(PRE_ROOT, exist_ok=True)

done_render = 0
done_copy = 0
skipped = 0
failed = []

with open(ID_LIST, "r") as f:
    ids = [line.strip() for line in f if line.strip()]

for obj_id in ids:
    # -----------------------
    # Step 1: ensure GLB
    # -----------------------
    test_glb = os.path.join(TEST_GLB_ROOT, f"{obj_id}.glb")
    if not os.path.isfile(test_glb):
        src_glb = os.path.join(VALID_GLB_ROOT, f"{obj_id}.glb")
        if not os.path.isfile(src_glb):
            print(f"[MISSING GLB] {obj_id}")
            failed.append(obj_id)
            continue
        shutil.copy2(src_glb, test_glb)
        done_copy += 1
        print(f"[COPY GLB] {obj_id}")

    # -----------------------
    # Step 2: check outputs
    # -----------------------
    out_dir = os.path.join(PRE_ROOT, obj_id)
    missing = []

    if not os.path.isdir(out_dir):
        missing = REQUIRED_FILES
    else:
        for f in REQUIRED_FILES:
            if not os.path.isfile(os.path.join(out_dir, f)):
                missing.append(f)

    if not missing:
        skipped += 1
        continue

    # -----------------------
    # Step 3: render missing
    # -----------------------
    cmd = [
        PYTHON,
        SCRIPT,
        "--input", test_glb,
        "--output", PRE_ROOT,
    ]

    print(f"[RENDER] {obj_id} (missing: {missing})")
    try:
        subprocess.run(cmd, check=True)
        done_render += 1
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] {obj_id}: {e}")
        failed.append(obj_id)

# -----------------------
# Summary
# -----------------------
print("\n===== SHAPENET TEST REPAIR SUMMARY =====")
print(f"📦 GLBs copied   : {done_copy}")
print(f"🎨 rendered      : {done_render}")
print(f"⏭ skipped       : {skipped}")
print(f"❌ failed        : {len(failed)}")

if failed:
    print("\nFirst 10 failures:")
    for f in failed[:10]:
        print(" ", f)
