"""CPU text continuations from the attention-free byte model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .model import ByteLM, READOUTS
from .stream import Stream
from .posterior import Continuation


@torch.inference_mode()
def generate(model, prompt, count=160, *, temperature=.8, seed=37, library=None, mix=False, adapt=False,
             continuation=None, history=None, native=False, certify=False):
    """Sample exactly count bytes. A zero temperature selects the greedy continuation."""
    if not isinstance(prompt, bytes) or not prompt or type(count) is not int or count < 1 or temperature < 0 or not math.isfinite(temperature):
        raise ValueError("Expected prompt bytes, a positive length and a finite nonnegative temperature")
    if certify and (temperature or continuation!="cursor" or history is None):
        raise ValueError("Certified completion needs greedy decoding, a history and cursor memory")
    stream = Stream(model, library=library, adapt=adapt, continuation=continuation, native=native)
    if history is not None:
        with Path(history).open("rb") as handle:
            while chunk := handle.read(2048):
                stream.feed(chunk, mix=mix)
        if continuation == "cursor":
            stream.continuation.start_prompt(extend=True)
    rng = torch.Generator().manual_seed(seed)
    for i in range(0, len(prompt), 2048):
        scores = stream.feed(prompt[i:i+2048], mix=mix)
    result = bytearray()
    for i in range(count):
        if certify and count-i>1:
            tail = stream.continuation.certified_tail(count-i)
            if tail and tail[0]==int(scores.argmax()):
                return bytes(result)+tail
        if temperature:
            p = ((scores-scores.max())/temperature).softmax(-1)
            byte = int(torch.multinomial(p, 1, generator=rng))
        else:
            byte = int(scores.argmax())
        result.append(byte)
        if i+1 < count:
            scores = stream.feed(bytes((byte,)), mix=mix)
    return bytes(result)


def build(recipe):
    width, layers = recipe.get("width", 96), recipe.get("layers", 3)
    if recipe["model"] == "two_rate":
        from .two_rate import TwoRateLM
        return TwoRateLM(width, layers, **recipe["groups"])
    return ByteLM(recipe["model"], width, layers, readout=recipe.get("readout","silu"))


def train(path, steps=3200, *, kind="recurrent_tree", width=96, layers=3, lr=.003, recover=False,
          groups=None, readout="silu", seed=37):
    """Repeat the training recipe on CPU with matched initialization and data seeds."""
    from safetensors.torch import save_file
    from .data import wikitext
    from .run import fit

    if kind not in ("recurrent_tree", "transformer_tree") or type(steps) is not int or steps < 1:
        raise ValueError("Expected a phrase model and a positive number of training steps")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    metadata = path.with_suffix(".json")
    if path.suffix != ".safetensors" or path.exists() or metadata.exists():
        raise ValueError("Choose a new .safetensors file and unused metadata path")
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus, digests = wikitext(torch.device("cpu"))
    if type(seed) is not int or not 0<=seed<2**63:
        raise ValueError("Expected a nonnegative integer training seed below 2^63")
    torch.manual_seed(seed)
    recipe = dict(model=kind, width=width, layers=layers, lr=lr, seed=seed, steps=steps, batch=32, length=256,
                  torch=str(torch.__version__), corpus=digests)
    if readout != "silu":
        if groups is not None:
            raise ValueError("Readout ablations require the single-rate model")
        recipe["readout"] = readout
    if groups is not None:
        if kind != "recurrent_tree":
            raise ValueError("Two-rate training requires a recurrent model")
        recipe.update(model="two_rate", groups=groups)
    model = build(recipe)
    resume = path.with_suffix(".resume.pt")
    stats = fit(model, corpus, torch.Generator().manual_seed(seed+1000), steps, 32, 256, lr=lr,
                recovery=(resume, recipe) if recover else None,
                objective=model.objective if groups is not None else None)
    save_file(model.state_dict(), str(path))
    report = dict(**recipe, fit=stats, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    metadata.write_text(json.dumps(report, indent=2)+"\n")
    if recover and resume.exists():
        resume.unlink()


def load(path, *, kind=None):
    from safetensors.torch import load_file

    metadata = json.loads(path.with_suffix(".json").read_text())
    supported = (kind,) if kind else ("recurrent_tree", "two_rate")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if metadata["model"] not in supported or digest != metadata["sha256"]:
        raise ValueError("Checkpoint does not match the training record")
    # Avoid materializing a second random 400 MB network at the largest scale.
    with torch.device("meta"):
        model = build(metadata)
    model.load_state_dict(load_file(str(path)), assign=True)
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--library", type=Path, help="Optional local build of reader.cpp")
    parser.add_argument("--native", action="store_true", help="Use the optional CPU inference.cpp evaluator")
    parser.add_argument("--certify", action="store_true", help="Stop greedy evaluation when the remaining bytes are forced")
    parser.add_argument("--continuation", choices=Continuation.MODES,
                        help="Use bounded suffix predictions from continuation.cpp and --library")
    parser.add_argument("--train", action="store_true", help="Train from scratch and save before sampling")
    parser.add_argument("--width", type=int, default=96, help="Training width, divisible by 32")
    parser.add_argument("--layers", type=int, default=3, help="Number of training blocks")
    parser.add_argument("--lr", type=float, default=.003, help="Peak training learning rate")
    parser.add_argument("--readout", choices=READOUTS, default="silu")
    parser.add_argument("--fast-width", type=int, help="Enable the two-rate model, using this byte width")
    parser.add_argument("--fixed-clock", action="store_true", help="Close a group every four bytes")
    parser.add_argument("--raw-groups", action="store_true", help="Omit forecast subtraction from groups")
    parser.add_argument("--threads", type=int, default=3, help="CPU training threads")
    parser.add_argument("--recover", action="store_true", help="Save and resume intermediate CPU optimizer state")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--adapt", action="store_true", help="Learn copy trust online from prior observations")
    policy.add_argument("--mix", action="store_true", help="Mix long phrase successors into output probabilities")
    parser.add_argument("--history", type=Path,
                        help="Stream a local file before the prompt. Cursor reads start a new match at the prompt")
    parser.add_argument("--prompt", default="The history of ")
    parser.add_argument("--bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--seed", type=int, default=37, help="Sampling seed")
    parser.add_argument("--train-seed", type=int, default=37, help="Model seed. Data seed adds 1000")
    args = parser.parse_args()
    if args.train:
        torch.set_num_threads(args.threads)
        groups = None
        if args.fast_width is not None:
            groups = dict(fast=args.fast_width, adaptive=not args.fixed_clock, innovation=not args.raw_groups)
        elif args.fixed_clock or args.raw_groups:
            parser.error("The group ablations require --fast-width")
        train(args.checkpoint, width=args.width, layers=args.layers, lr=args.lr, recover=args.recover,
              groups=groups, readout=args.readout, seed=args.train_seed)
    torch.set_num_threads(1)
    sample = generate(load(args.checkpoint), args.prompt.encode(), args.bytes,
                      temperature=args.temperature, seed=args.seed, library=args.library, mix=args.mix,
                      adapt=args.adapt, continuation=args.continuation, history=args.history, native=args.native,
                      certify=args.certify)
    print(json.dumps(dict(continuation=sample.decode(errors="replace"), bytes=len(sample),
                          sha256=hashlib.sha256(sample).hexdigest())))
