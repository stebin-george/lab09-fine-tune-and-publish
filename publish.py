"""Upload the model folder, then the Space. No token is stored here."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent


def main() -> None:
    model_id = os.environ["HF_MODEL_ID"]
    api = HfApi()
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT / "model"),
        repo_id=model_id,
        repo_type="model",
    )
    print(f"model: https://huggingface.co/{model_id}")
    space_id = os.environ.get("HF_SPACE_ID")
    if not space_id:
        return
    api.create_repo(
        space_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(ROOT / "space"),
        repo_id=space_id,
        repo_type="space",
    )
    print(f"space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
