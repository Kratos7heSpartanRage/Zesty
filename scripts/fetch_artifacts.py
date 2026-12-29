"""Download model/dataset artifacts at container startup when missing locally."""

import os
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FILES = [
    "anime_recommender.pkl",
    "manga_recommender.pkl",
    "refined_anime_dataset.json",
    "refined_manga_dataset.json",
]


def ensure_artifacts() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES if not (DATA_DIR / f).exists()]
    if not missing:
        return

    base_url = os.getenv("ARTIFACT_BASE_URL", "").strip().rstrip("/")
    hf_repo = os.getenv("HF_DATA_REPO", "").strip()

    if base_url:
        for name in missing:
            dest = DATA_DIR / name
            url = f"{base_url}/{name}"
            print(f"[artifacts] Downloading {name} from {url}")
            urllib.request.urlretrieve(url, dest)
        return

    if hf_repo:
        from huggingface_hub import hf_hub_download

        for name in missing:
            print(f"[artifacts] Downloading {name} from HF dataset {hf_repo}")
            hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=name,
                local_dir=str(DATA_DIR),
                token=os.getenv("HF_TOKEN") or None,
            )
        return

    raise FileNotFoundError(
        f"Missing required files in data/: {missing}. "
        "Upload them to a Hugging Face Dataset (set HF_DATA_REPO) or "
        "a GitHub Release (set ARTIFACT_BASE_URL)."
    )


if __name__ == "__main__":
    ensure_artifacts()
