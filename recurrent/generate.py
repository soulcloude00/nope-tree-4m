"""CPU text continuations from the attention-free byte model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .model import ByteLM
from .stream import Stream


@torch.inference_mode()
def generate(model, prompt, count=160, *, temperature=.8, seed=37, library=None, mix=False):
    """Sample exactly count bytes. A zero temperature selects the greedy continuation."""
    if not isinstance(prompt, bytes) or not prompt or type(count) is not int or count < 1 or temperature < 0 or not math.isfinite(temperature):
        raise ValueError("Expected prompt bytes, a positive length and a finite nonnegative temperature")
    stream = Stream(model, library=library)
    rng = torch.Generator().manual_seed(seed)
    for i in range(0, len(prompt), 2048):
        scores = stream.feed(prompt[i:i+2048], mix=mix)
    result = bytearray()
    for i in range(count):
        if temperature:
            p = ((scores-scores.max())/temperature).softmax(-1)
            byte = int(torch.multinomial(p, 1, generator=rng))
        else:
            byte = int(scores.argmax())
        result.append(byte)
        if i+1 < count:
            scores = stream.feed(bytes((byte,)), mix=mix)
    return bytes(result)


def train(path, steps=3200, *, kind="recurrent_tree"):
    """Repeat the seed-37 training recipe on CPU, retaining a local checkpoint."""
    from safetensors.torch import save_file
    from .data import wikitext
    from .run import fit

    if kind not in ("recurrent_tree", "transformer_tree") or type(steps) is not int or steps < 1:
        raise ValueError("Expected a phrase model and a positive number of training steps")
    metadata = path.with_suffix(".json")
    if path.suffix != ".safetensors" or path.exists() or metadata.exists():
        raise ValueError("Choose a new .safetensors file and unused metadata path")
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus, digests = wikitext(torch.device("cpu"))
    torch.manual_seed(37)
    model = ByteLM(kind)
    stats = fit(model, corpus, torch.Generator().manual_seed(1037), steps, 32, 256)
    save_file(model.state_dict(), str(path))
    report = dict(model=kind, seed=37, steps=steps, batch=32, length=256,
                  torch=torch.__version__, corpus=digests, fit=stats,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    metadata.write_text(json.dumps(report, indent=2)+"\n")


def load(path, *, kind="recurrent_tree"):
    from safetensors.torch import load_file

    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata["model"] != kind or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Checkpoint does not match the training record")
    model = ByteLM(kind)
    model.load_state_dict(load_file(str(path)))
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--library", type=Path, help="Optional local build of reader.cpp")
    parser.add_argument("--train", action="store_true", help="Train from scratch and save before sampling")
    parser.add_argument("--mix", action="store_true", help="Mix long phrase successors into output probabilities")
    parser.add_argument("--prompt", default="The history of ")
    parser.add_argument("--bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--seed", type=int, default=37, help="Sampling seed")
    args = parser.parse_args()
    if args.train:
        torch.set_num_threads(3)
        train(args.checkpoint)
    torch.set_num_threads(1)
    sample = generate(load(args.checkpoint), args.prompt.encode(), args.bytes,
                      temperature=args.temperature, seed=args.seed, library=args.library, mix=args.mix)
    print(json.dumps(dict(continuation=sample.decode(errors="replace"), bytes=len(sample),
                          sha256=hashlib.sha256(sample).hexdigest())))
