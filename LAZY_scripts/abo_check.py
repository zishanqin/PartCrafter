import os
import json
import trimesh
from tqdm import tqdm

GLB_ROOT = "/scratch3/qin017/dataset/partgen/raw/abo/3dmodels/combined"
JSON_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter-beforeJAN/preprocessed_data/abo"
OUT_JSON = "/scratch3/qin017/dataset/partgen/raw/abo/num_part_check.json"

results = {}

glbs = [f for f in os.listdir(GLB_ROOT) if f.endswith(".glb")]

for f in tqdm(glbs):

    uid = os.path.splitext(f)[0]

    glb_path = os.path.join(GLB_ROOT, f)
    num_json_path = os.path.join(JSON_ROOT, uid, "num_parts.json")

    # ---------- compute from GLB ----------
    try:
        m = trimesh.load(glb_path, process=False)

        if isinstance(m, trimesh.Scene):
            glb_parts = len([
                g for g in m.geometry.values()
                if hasattr(g, "faces") and len(g.faces) > 0
            ])
        else:
            glb_parts = len(m.split(only_watertight=False))

    except Exception:
        glb_parts = -1

    # ---------- read json ----------
    json_parts = None
    if os.path.exists(num_json_path):
        try:
            d = json.load(open(num_json_path))

            if isinstance(d, dict):
                json_parts = d.get("num_parts", None)
            else:
                json_parts = d
        except:
            json_parts = None

    results[uid] = {
        "glb_num_parts": glb_parts,
        "json_num_parts": json_parts,
        "match": (glb_parts == json_parts)
    }

# ---------- save ----------
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

print("Saved to:", OUT_JSON)
