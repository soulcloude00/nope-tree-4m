"""Can the model combine two tree reads if neither operand is given as a reply?"""
import json
import torch

from .data import recall
from .model import ByteLM, MODELS
from .run import fit, precision, speed


@torch.inference_mode()
def evaluate(model, gen, length, mode, auxiliary):
    totals = torch.zeros(4, dtype=torch.long, device=gen.device)
    batch = min(32, 16384//length)
    for _ in range(128//batch):
        x, p, y, operands = recall(gen, batch, length, pairs=True, heldout=True, mode=mode)
        with precision(gen.device):
            scores = model(x, p)
            off = model(x, p, use_memory=False) if model.read else scores
        hit = scores[..., :256].argmax(-1) == y
        disabled = off[..., :256].argmax(-1) == y
        pair = (scores[..., 256:].reshape(batch, -1, 16).argmax(-1) == operands)
        totals += torch.stack((hit.sum(), hit.all(-1).sum(), disabled.sum(), pair.sum()))
    correct, all_correct, disabled, recovered = totals.tolist()
    return dict(length=length, mode=mode, questions=512, correct=correct, all_correct_sequences=all_correct,
                memory_disabled=disabled, operands_correct=recovered if auxiliary else None)


def compare(seeds=(37, 101), steps=1000, device="cuda"):
    """Same data, head capacity and initialization with and without auxiliary supervision."""
    device = torch.device(device)
    env = dict(device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU", torch=torch.__version__,
               steps=steps, batch=32, length=256, seeds=seeds, layers=3, width=96)
    rows = []
    for i, seed in enumerate(seeds):
        sample = None
        for kind in (MODELS if i % 2 == 0 else reversed(MODELS)):
            for auxiliary in (bool(i % 2), not i % 2):
                print("PAIRS", seed, kind, auxiliary, flush=True)
                torch.manual_seed(seed)
                model = ByteLM(kind)
                # The last 32 logits only predict the two four-bit operands.
                # They are never passed back to the model or used to select a byte.
                model.head = torch.nn.Linear(96, 256+2*16, bias=False)
                model.to(device)
                gen = torch.Generator(device=device).manual_seed(seed+4000)
                train = fit(model, None, gen, steps, 32, 256, auxiliary=auxiliary)
                if sample is not None and train["first_batch"] != sample:
                    raise RuntimeError("Unmatched training inputs")
                sample = train["first_batch"]
                model.eval()
                gen.manual_seed(seed+5000)
                metrics = [evaluate(model, gen, n, mode, auxiliary) for n in (256, 2048)
                           for mode in ("random", "near", "update", "early")]
                row = dict(seed=seed, model=kind, parameters=sum(p.numel() for p in model.parameters()),
                           auxiliary=auxiliary, train=train, metrics=metrics)
                if model.recurrent:
                    row["long"] = speed(model, seed+6000, 4000000, device, repeats=3, pairs=True)
                rows.append(row)
                print("PAIRED_ROW", json.dumps(row, allow_nan=False), flush=True)
                del model
    return dict(env=env, rows=rows)
