from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name="generator_config.yaml"):
    """Read a YAML file from the config folder."""
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)