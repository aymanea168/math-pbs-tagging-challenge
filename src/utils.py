from pathlib import Path
import yaml

ROOT = Path().resolve()
DATA_PATH = ROOT / "data" / "raw"
PROCESSED_DATA_PATH = ROOT / "data" / "processed"
SAMPLES_PATH = ROOT / "data" / "samples"
MODELS_PATH = ROOT / "models"
RESULTS_PATH = ROOT / "results"
OUTPUTS_PATH = ROOT / "outputs"

TARGET_TAGS = [
    "math", "graphs", "strings", "number theory",
    "trees", "geometry", "games", "probabilities"
]


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def merge_configs(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and k in base:
            base[k] = merge_configs(base[k], v)
        else:
            base[k] = v
    return base