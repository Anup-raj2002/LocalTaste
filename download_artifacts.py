import os
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "anupraj2002/localtaste-artifacts"
TOKEN = os.environ.get("HF_TOKEN")

if not TOKEN:
    raise RuntimeError("HF_TOKEN environment variable is missing.")

artifacts = {
    "localtaste.db": Path("data/processed/localtaste.db"),
    "sentiment_model.pkl": Path("models/sentiment_model.pkl"),
    "tfidf_vectorizer.pkl": Path("models/tfidf_vectorizer.pkl"),
}

for filename, destination in artifacts.items():
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {filename}...")

    hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        token=TOKEN,
        local_dir=str(destination.parent),
    )

    if not destination.exists():
        raise FileNotFoundError(f"Download failed: {destination}")

    print(f"Verified: {destination}")

print("All LocalTaste artifacts downloaded successfully.")
