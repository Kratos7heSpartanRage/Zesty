"""Download model/dataset artifacts at container startup when missing locally."""

import os
from pathlib import Path

import httpx

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FILES = [
    "anime_recommender.pkl",
    "manga_recommender.pkl",
    "refined_anime_dataset.json",
    "refined_manga_dataset.json",
]


def _download(url: str, dest: Path, token: str = "") -> None:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                out.write(chunk)


def ensure_artifacts() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES if not (DATA_DIR / f).exists()]
    if not missing:
        return

    base_url = os.getenv("ARTIFACT_BASE_URL", "").strip().rstrip("/")
    hf_repo = os.getenv("HF_DATA_REPO", "").strip()
    token = (os.getenv("HF_TOKEN") or "").strip()

    if base_url:
        for name in missing:
            dest = DATA_DIR / name
            url = f"{base_url}/{name}"
            print(f"[artifacts] Downloading {name} from {url}")
            _download(url, dest)
        return

    if hf_repo:
        for name in missing:
            dest = DATA_DIR / name
            url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{name}"
            print(f"[artifacts] Downloading {name} from HF dataset {hf_repo}")
            _download(url, dest, token=token)
        return

    raise FileNotFoundError(
        f"Missing required files in data/: {missing}. "
        "Upload them to a Hugging Face Dataset (set HF_DATA_REPO) or "
        "a GitHub Release (set ARTIFACT_BASE_URL)."
    )


if __name__ == "__main__":
    ensure_artifacts()
