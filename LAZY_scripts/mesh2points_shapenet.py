import os
import subprocess
import json
import time
from collections import Counter
from tqdm import tqdm

# =====================
# CONFIG (STRICT)
# =====================
PYTHON = "python"
SCRIPT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/mesh_to_point.py"

GLB_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/valid_shapenet_glbs"
PRE_ROOT = "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/valid_preprocessed"

TEST_ID_TXT = "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/test_id.txt"

MIN_PARTS = 1
MAX_PARTS = 16
TARGET_TEST_SIZE = 2000

# batching policy
FIRST_BATCH = 1000
SECOND_BATCH = 1000
NEXT_BATCH = 100

# checkpoint policy
CHECKPOINT_INTERVAL = 100   # every 100 processed GLBs

# IO wait policy
WAIT_SECONDS = 0.05
MAX_WAIT_ROUNDS = 40   # ~2 seconds max


def wait_for_num_parts(uid: str):
    path = os.path.join(PRE_ROOT, uid, "num_parts.json")
    for _ in range(MAX_WAIT_ROUNDS):
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)["num_parts"]
            except Exception:
                pass
        time.sleep(WAIT_SECONDS)
    return None


def write_test_ids(test_ids):
    with open(TEST_ID_TXT, "w") as f:
        for uid in test_ids:
            f.write(uid + "\n")
    print(f"[CHECKPOINT] wrote {len(test_ids)} test ids → {TEST_ID_TXT}")


def print_selected_distribution(selected_ids, part_cache, tag=""):
    counter = Counter()
    for uid in selected_ids:
        if uid in part_cache:
            counter[part_cache[uid]] += 1

    print(f"\n===== Selected Test Set Part Distribution {tag} =====")
    for k in sorted(counter):
        print(f"{k:3d} parts : {counter[k]:6d}")
    print("====================================================\n")


def run_batch(glb_files, start, batch_size, selected_ids, part_cache):
    end = min(start + batch_size, len(glb_files))
    batch = glb_files[start:end]

    print(f"[PROCESS] GLBs {start} -> {end} (batch={batch_size})")

    for fname in tqdm(batch):
        uid = fname.replace(".glb", "")
        glb_path = os.path.join(GLB_ROOT, fname)

        cmd = [
            PYTHON,
            SCRIPT,
            "--input", glb_path,
            "--output", PRE_ROOT,
        ]

        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            print(f"[FAIL] preprocess: {uid}")
            continue

        num_parts = wait_for_num_parts(uid)
        if num_parts is None:
            print(f"[WARN] num_parts.json not ready: {uid}")
            continue

        part_cache[uid] = num_parts

        if MIN_PARTS <= num_parts <= MAX_PARTS:
            selected_ids.append(uid)

        if len(selected_ids) >= TARGET_TEST_SIZE:
            break

    return end


def main():
    os.makedirs(PRE_ROOT, exist_ok=True)

    glb_files = sorted(f for f in os.listdir(GLB_ROOT) if f.endswith(".glb"))
    total_glbs = len(glb_files)

    print(f"[INFO] Total valid GLBs: {total_glbs}")

    processed_idx = 0
    selected_test_ids = []
    part_cache = {}

    # =====================
    # Stage 1: first 1000
    # =====================
    processed_idx = run_batch(
        glb_files, processed_idx, FIRST_BATCH,
        selected_test_ids, part_cache
    )
    write_test_ids(selected_test_ids)
    print_selected_distribution(selected_test_ids, part_cache, "(after first 1000)")

    # =====================
    # Stage 2: second 1000
    # =====================
    if len(selected_test_ids) < TARGET_TEST_SIZE:
        processed_idx = run_batch(
            glb_files, processed_idx, SECOND_BATCH,
            selected_test_ids, part_cache
        )
        write_test_ids(selected_test_ids)
        print_selected_distribution(selected_test_ids, part_cache, "(after second 1000)")

    # =====================
    # Stage 3: incremental 100
    # =====================
    while (
        len(selected_test_ids) < TARGET_TEST_SIZE
        and processed_idx < total_glbs
    ):
        prev_idx = processed_idx
        processed_idx = run_batch(
            glb_files, processed_idx, NEXT_BATCH,
            selected_test_ids, part_cache
        )

        # checkpoint every 500 processed
        if processed_idx // CHECKPOINT_INTERVAL > prev_idx // CHECKPOINT_INTERVAL:
            write_test_ids(selected_test_ids)

        if processed_idx % 1000 == 0:
            print_selected_distribution(
                selected_test_ids,
                part_cache,
                f"(after {processed_idx} processed)"
            )

    # =====================
    # Finalize
    # =====================
    if len(selected_test_ids) < TARGET_TEST_SIZE:
        raise RuntimeError(
            f"Not enough valid test IDs: "
            f"{len(selected_test_ids)} < {TARGET_TEST_SIZE}"
        )

    final_test_ids = selected_test_ids[:TARGET_TEST_SIZE]
    write_test_ids(final_test_ids)

    print("\n===== DONE =====")
    print(f"✅ Final test size : {len(final_test_ids)}")
    print(f"✅ Part constraint: [{MIN_PARTS}, {MAX_PARTS}]")
    print_selected_distribution(final_test_ids, part_cache, "(final)")


if __name__ == "__main__":
    main()
