"""Build deploy/models/: exactly what the live service needs, small enough for a free 512 MB server.

    python -m src.serve.make_deploy

Copies the final model, the prepaid model and the input ranges from models/, and builds a SLIM feature store
(every pincode / district / courier rate, but only customers and devices active in the last 90 days).
deploy/ is committed to git so Render can build the Docker image; models/ and data/ never are.
What it may hold is checked by tests/test_deploy.py: rates, counts and hashes only, no raw data.
"""
import shutil
from pathlib import Path

from src.serve.feature_store import build_and_save

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy" / "models"
COPY = ["lr_final.joblib", "lr_final_meta.json", "prepaid.joblib", "input_bounds.json"]
SLIM_DAYS = 90


def main():
    DEPLOY.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        src = ROOT / "models" / f
        if not src.exists():
            raise FileNotFoundError(f"models/{f} missing: run python -m src.models.train and python -m src.decision.pipeline")
        shutil.copy2(src, DEPLOY / f)
    store, out = build_and_save(slim_days=SLIM_DAYS, out=DEPLOY / "feature_store.joblib")
    for f in sorted(DEPLOY.iterdir()):
        print(f"  {f.name:24} {f.stat().st_size / 1e6:6.2f} MB")
    print(f"slim store: {len(store.cust):,} customers, {len(store.dev):,} devices (active in the last {SLIM_DAYS} days)")


if __name__ == "__main__":
    main()
