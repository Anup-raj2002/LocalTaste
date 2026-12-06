
from huggingface_hub import HfApi
from pathlib import Path

REPO_ID = "anupraj2002/localtaste-artifacts"

folder = Path("deployment_artifacts")

api = HfApi()

print("Starting LocalTaste artifact upload...")

api.upload_folder(
    folder_path=str(folder),
    repo_id=REPO_ID,
    repo_type="dataset",
    commit_message="Upload LocalTaste deployment artifacts"
)

print("Upload completed successfully!")
print("Repository:", f"https://huggingface.co/datasets/{REPO_ID}")
