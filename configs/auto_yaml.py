import os
import glob
from pathlib import Path

# -------------------------------------------------
# Paths
# -------------------------------------------------
JSON_DIR = Path("/scratch3/qin017/codebase/2025/PartCrafter/preprocessed_data/jsons")
TEMPLATE_YAML = Path("/scratch3/qin017/codebase/2025/PartCrafter/configs/template.yaml")
OUTPUT_DIR = Path("/scratch3/qin017/codebase/2025/PartCrafter/configs/temporary")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# Find newest JSON by modification time
# -------------------------------------------------
json_files = list(JSON_DIR.glob("*.json"))
if not json_files:
    raise RuntimeError(f"No JSON files found in {JSON_DIR}")

latest_json = max(json_files, key=lambda p: p.stat().st_mtime)

# -------------------------------------------------
# Extract date from filename
# Example: 20251220_xxx.json → 20251220
# -------------------------------------------------
date_token = latest_json.stem.split("_")[0]

# -------------------------------------------------
# Load template YAML
# -------------------------------------------------
with open(TEMPLATE_YAML, "r") as f:
    yaml_text = f.read()

if "???" not in yaml_text:
    raise RuntimeError("Template YAML does not contain '???' placeholder")

# -------------------------------------------------
# Replace placeholder
# -------------------------------------------------
yaml_text = yaml_text.replace("???", str(latest_json))

# -------------------------------------------------
# Write output YAML
# -------------------------------------------------
output_yaml = OUTPUT_DIR / f"{date_token}_config.yaml"
with open(output_yaml, "w") as f:
    f.write(yaml_text)

# -------------------------------------------------
# Log
# -------------------------------------------------
print("✅ Latest JSON :", latest_json)
print("✅ Output YAML :", output_yaml)
