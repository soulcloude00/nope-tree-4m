"""Backup trained NoPE-Tree 4M checkpoints + code + paper to a PRIVATE HuggingFace repo."""
from pathlib import Path

import modal

app = modal.App("hssa-hf-backup")
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
if modal.is_local():
    # Include versioned research materials only. Never mount the entire working tree.
    import subprocess
    root = Path(__file__).resolve().parent
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    for name in files:
        path = root / name
        if (path.suffix in (".py", ".md", ".bib", ".tex", ".pdf", ".png", ".json", ".mp4")
                or name in ("LICENSE", "requirements.txt", "recurrent/reader.cpp",
                            "recurrent/demo.html", "recurrent/browser.js")) and path.is_file() and not path.is_symlink():
            image = image.add_local_file(path, "/repo/"+name)


@app.function(
    image=image,
    volumes={"/checkpoints": ckpt_vol},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=1800,
)
def backup_to_hf(repo_name: str = "qwen35-4b-nope-tree-4m") -> str:
    import os
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    assert token, f"No HF token found in modal secret 'huggingface'. Env keys: {[k for k in os.environ if 'HF' in k or 'HUG' in k]}"

    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    repo_id = f"{username}/{repo_name}"

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="model").private:
        raise ValueError("Backup target must be private")
    print(f"Created/verified private HF repo: https://huggingface.co/{repo_id}", flush=True)

    # 1. Upload all checkpoints + training/eval JSONs from Modal Volume
    api.upload_folder(
        folder_path="/checkpoints/qwen35-4b-hssa-4m",
        path_in_repo="checkpoints",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload trained NoPE-Tree 4M H-SSA checkpoints and metrics",
    )
    print("Uploaded checkpoints/", flush=True)

    # 2. Upload all code, paper, figures, and paper.pdf
    api.upload_folder(
        folder_path="/repo",
        path_in_repo="code_and_paper",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload NoPE-Tree source code, paper (LaTeX/MD/PDF), and figures",
    )
    print("Uploaded code_and_paper/", flush=True)
    return f"https://huggingface.co/{repo_id}"


@app.local_entrypoint()
def main(repo_name: str = "qwen35-4b-nope-tree-4m"):
    url = backup_to_hf.remote(repo_name=repo_name)
    print(f"PRIVATE HF BACKUP COMPLETE: {url}")
