"""Backup trained NoPE-Tree 4M checkpoints + code + paper to a PRIVATE HuggingFace repo."""
import modal

app = modal.App("hssa-hf-backup")
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub")
    .add_local_dir(
        "/Users/hareshk/dev/myllm/hssa",
        "/repo",
        ignore=["test_3m_context.txt", "__pycache__", "*.pyc", ".git"],
    )
)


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
