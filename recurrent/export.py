"""Embed one validated, local CPU checkpoint in a self-contained offline HTML file."""
import argparse
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json

import torch

from .generate import load
from .model import ByteLM
from .posterior import CopyPosterior


def word_schema(model, aliases=False):
    """Freeze only the training-vocabulary directions. Unknown words run in the browser."""
    from .roles import FIELDS, Reader
    from .transfer import Transfer

    output_head = model.head
    try:
        transfer = Transfer(None, Reader(model).model, aliases=aliases)
    finally:
        model.head = output_head
    return dict(names=[w.decode("ascii") for w in sorted(transfer.names)],
                shared=[w.decode("ascii") for w in sorted(transfer.background)],
                fields=[FIELDS[i].title() for i in transfer.labels],
                directions=(transfer.fields-transfer.center).tolist())


def projection(path, aliases):
    """Optional fixed-schema projection of the external vocabulary onto all field directions."""
    from .transfer import Transfer, glove

    table = glove(path)
    reader = Transfer(None, None, aliases=aliases, external=table)
    directions = reader.fields-reader.center
    words = sorted(table.keys()-reader.known)
    chunks = []
    for i in range(0, len(words), 4096):
        similarities = reader.vectors(words[i:i+4096]) @ directions.T
        chunks.append(similarities.numpy().astype("<f4", copy=False).tobytes())
    return dict(words=b" ".join(words).decode("ascii"), scores=b64encode(b"".join(chunks)).decode("ascii"))


def export(checkpoint, output, reader=None, vocabulary=None, vectors=None):
    root = Path(__file__).parent
    model = load(checkpoint)
    if not isinstance(model, ByteLM):
        raise ValueError("The two-rate model runs in the Python generator")
    if vocabulary is not None and (reader is None or vocabulary not in ("known", "aliases")):
        raise ValueError("Choose a record reader and its training vocabulary")
    if output.suffix != ".html" or output.resolve() == (root / "demo.html").resolve():
        raise ValueError("Choose an HTML output separate from the template")
    raw = checkpoint.read_bytes()
    page = (root / "demo.html").read_text()
    page = page.replace("__PARAMETERS__", f"{sum(p.numel() for p in model.parameters()):,}")
    page = page.replace("__LAYERS__", str(len(model.blocks)))
    page = page.replace("__READOUT__", model.blocks[0].mix.readout)
    page = page.replace("__FILTER__", json.dumps(dict(tilts=CopyPosterior.TILTS, masses=CopyPosterior.MASSES)))
    roles, count = b"", 0
    if reader:
        from safetensors.torch import load_file

        data = load_file(str(reader))
        width = data["norm.weight"].numel() if "norm.weight" in data else 0
        layers = sum(k.endswith(".mix.bias") for k in data)
        with torch.device("meta"):
            net = ByteLM("recurrent_tree", width, layers)
        expected = {k:v.shape for k,v in net.state_dict().items() if not k.startswith(("read.", "head."))}
        expected["roles.weight"] = (4, 5*width)
        count = sum(t.numel() for t in data.values())
        if ({k:tuple(v.shape) for k,v in data.items()} != expected
                or any(not v.is_floating_point() or v.element_size() != 4 for v in data.values())):
            raise ValueError("Expected an FP32 recurrent role reader")
        roles = reader.read_bytes()
    if vectors and not vocabulary:
        raise ValueError("External vectors require a supervised vocabulary")
    schema = word_schema(model, vocabulary == "aliases") if vocabulary else None
    extra = projection(vectors, vocabulary == "aliases") if vectors else None
    page = page.replace("__VECTORS__", json.dumps(extra,allow_nan=False))
    page = page.replace("__VOCAB__", json.dumps(schema,allow_nan=False))
    page = page.replace("__READER_COUNT__", f"{count:,}")
    page = page.replace("__READER__", b64encode(roles).decode("ascii"))
    page = page.replace("__READER_DIGEST__", sha256(roles).hexdigest()[:12])
    page = page.replace("__ENGINE__", (root / "browser.js").read_text())
    page = page.replace("__DIGEST__", sha256(raw).hexdigest()[:12])
    page = page.replace("__WEIGHTS__", b64encode(raw).decode("ascii"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page)
    return output.resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--reader", type=Path, help="Optional classifier from recurrent.roles --save")
    parser.add_argument("--vocabulary", choices=("known","aliases"),
                        help="Enable transfer using the reader's supervised training vocabulary")
    parser.add_argument("--vectors", type=Path, help="Optionally include GloVe similarities for comparison")
    parser.add_argument("--output", type=Path, default=Path("recurrent/local/try.html"))
    print(export(**vars(parser.parse_args())))
