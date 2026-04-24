import os
import argparse
import subprocess

PYTHON = "python"
SCRIPT = "/scratch3/qin017/codebase/2025/PartCrafter-JAN/datasets/preprocess/mesh_to_point.py"

def get_paths(dataset: str):
    """
    Resolve dataset-specific paths.
    Extend this dict when adding new datasets.
    """
    if dataset == "3dfront":
        return {
            "GLB_ROOT": "/scratch3/qin017/dataset/partgen/raw/3dfront/test/glbs",
            "PRE_ROOT": "/scratch3/qin017/dataset/partgen/raw/3dfront/test/preprocessed",
            "SCRIPT": SCRIPT,
        }

    elif dataset == "partverse":
        return {
            "GLB_ROOT": "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/raw",
            "PRE_ROOT": "/scratch3/qin017/dataset/partgen/raw/partverse/partcrafter-style/preprocessed",
            "SCRIPT": SCRIPT,
        }

    elif dataset == "shapenet":
        return {
            "GLB_ROOT": "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/valid_shapenet_glbs",
            "PRE_ROOT": "/scratch3/qin017/dataset/partgen/raw/shapenet/valid/valid_preprocessed",
            "SCRIPT": SCRIPT,
        }

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["3dfront", "partverse", "shapenet"],
        help="Dataset name"
    )
    args = parser.parse_args()

    paths = get_paths(args.dataset)
    GLB_ROOT = paths["GLB_ROOT"]
    PRE_ROOT = paths["PRE_ROOT"]
    SCRIPT = paths["SCRIPT"]

    done = 0
    skipped = 0
    failed = []

    for fname in sorted(os.listdir(GLB_ROOT)):
        if not fname.endswith(".glb"):
            continue

        scene_room = fname.replace(".glb", "")
        glb_path = os.path.join(GLB_ROOT, fname)

        cmd = [
            PYTHON,
            SCRIPT,
            "--input", glb_path,
            "--output", PRE_ROOT,
            "--npy_only",
        ]

        print(f"[RUN] {scene_room}")
        try:
            subprocess.run(cmd, check=True)
            done += 1
        except subprocess.CalledProcessError as e:
            print(f"[FAIL] {scene_room}: {e}")
            failed.append(scene_room)

    print("\n[DONE]")
    print(f"✅ completed : {done}")
    print(f"⚠️ skipped   : {skipped}")
    print(f"❌ failed    : {len(failed)}")

    if failed:
        print("First 10 failures:")
        for f in failed[:10]:
            print(" ", f)


if __name__ == "__main__":
    main()
