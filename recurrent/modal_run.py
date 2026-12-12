"""Opt-in, bounded single-L4 runs. No retries or training artifacts."""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent
app = modal.App("nope-tree-recurrent")
image = (modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel")
         .pip_install("datasets==5.2.0")
         .env({"HF_DATASETS_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}))
for name in ("__init__", "model", "memory", "data", "run", "pairs", "extrapolation", "age"):
    image = image.add_local_file(root / f"{name}.py", f"/root/recurrent/{name}.py")


def execute(task, seeds, steps, long, dense_limit=262144):
    import json
    from recurrent.run import run
    report = run(task=task, seeds=seeds, steps=steps, device="cuda", long=long, dense_limit=dense_limit)
    return json.dumps(report, indent=2, allow_nan=False)+"\n"


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=300)
def pilot():
    return execute("recall", "17", 400, 4000000, dense_limit=8192)


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=1000)
def synthetic(seeds: str = "37,101,149", steps: int = 1600):
    return execute("recall", seeds, steps, 4000000)


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=1400)
def text(seeds: str = "37,101,149", steps: int = 3200):
    return execute("text", seeds, steps, 0)


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=550)
def pairs():
    import json
    from recurrent.pairs import compare
    return json.dumps(compare(), indent=2, allow_nan=False)+"\n"


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=450)
def extrapolation():
    import json
    from recurrent.extrapolation import compare
    return json.dumps(compare(), indent=2, allow_nan=False)+"\n"


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=460)
def continuous():
    import json
    from recurrent.extrapolation import compare
    return json.dumps(compare("recurrent_tree"), indent=2, allow_nan=False)+"\n"


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=900)
def age():
    import json
    from recurrent.age import compare
    return json.dumps(compare(), indent=2, allow_nan=False)+"\n"
