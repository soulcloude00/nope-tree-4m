"""One bounded L4 training job. The local caller retains the CPU-readable weights."""
import hashlib
import json
from pathlib import Path

import modal

root = Path(__file__).resolve().parent
app = modal.App("nope-tree-recurrent-scale")
image = (modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel")
         .pip_install("datasets==5.2.0")
         .env({"HF_DATASETS_DISABLE_PROGRESS_BARS":"1","HF_HUB_DISABLE_IMPLICIT_TOKEN":"1"})
         .pip_install("safetensors==0.6.2"))
for name in ("__init__", "model", "memory", "data", "run", "two_rate", "age", "ablation", "extrapolation"):
    image = image.add_local_file(root / f"{name}.py", f"/root/recurrent/{name}.py")


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=1200)
def large():
    import time
    import torch
    from safetensors.torch import save
    from recurrent.data import wikitext
    from recurrent.run import fit
    from recurrent.two_rate import TwoRateLM

    start = time.monotonic()
    torch.set_num_threads(2)
    corpus, digests = wikitext(torch.device("cpu"))
    torch.manual_seed(37)
    groups = dict(fast=192, adaptive=True, innovation=True)
    width, layers, steps, lr = 1280, 6, 3200, .0005
    model = TwoRateLM(width, layers, **groups).cuda()
    print("Parameters", sum(p.numel() for p in model.parameters()), flush=True)
    stats = fit(model, corpus, torch.Generator().manual_seed(1037), steps, 32, 256, lr=lr,
                objective=model.objective, max_seconds=1000-(time.monotonic()-start))
    metadata = dict(model="two_rate", width=width, layers=layers, groups=groups, lr=lr, seed=37,
                    steps=stats["trace"][-1]["step"], scheduled=steps, batch=32, length=256,
                    torch=str(torch.__version__), corpus=digests, fit=stats, autocast="bfloat16",
                    device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
    state = {k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    return metadata, save(state)


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=1200)
def ablate():
    from recurrent.ablation import compare
    return json.dumps(compare(), indent=2, allow_nan=False)+"\n"


@app.function(image=image, gpu="L4", cpu=2, memory=12288, retries=0, max_containers=1, timeout=700)
def readouts():
    from recurrent.ablation import compare
    from safetensors.torch import save

    weights = {}

    def retain(name, model):
        weights[name] = save({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()})

    report = compare(limit=590,readouts=True,save=retain)
    return report, weights


def store(path, record, data):
    record["sha256"] = hashlib.sha256(data).hexdigest()
    with path.open("xb") as file:
        file.write(data)
    with path.with_suffix(".json").open("x") as file:
        file.write(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print("Saved", record["steps"], "steps to", path, flush=True)


@app.local_entrypoint()
def main(output: str, compare_readouts: bool = False):
    path = Path(output)
    info = path.with_suffix(".json")
    if path.suffix != ".safetensors" or path.exists() or info.exists():
        raise ValueError("Choose unused model and metadata paths")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not compare_readouts:
        store(path, *large.remote())
        return
    targets = {name:path.with_stem(path.stem+"-"+name) for name in ("boundary","signed")}
    if any(t.exists() or t.with_suffix(".json").exists() for t in targets.values()):
        raise ValueError("Choose an unused prefix for the readout checkpoints")
    report, weights = readouts.remote()
    env = report["env"]
    for row in report["rows"]:
        name = row["model"]
        if name in weights:
            meta = {key:env[key] for key in ("width","layers","lr","batch","length","torch","steps",
                                              "corpus","autocast","device")}
            meta.update(seed=37,model="recurrent_tree",readout=name,fit=row["fit"])
            store(targets[name],meta,weights[name])
            row["sha256"] = meta["sha256"]
    with info.open("x") as file:
        file.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
