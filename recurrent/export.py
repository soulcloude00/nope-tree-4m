"""Embed one validated, local CPU checkpoint in a self-contained offline HTML file."""
import argparse
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

from .generate import load


def export(checkpoint, output, reader=None):
    root = Path(__file__).parent
    model = load(checkpoint)
    if sum(p.numel() for p in model.parameters()) != 360960:
        raise ValueError("The browser demo requires the 3-layer, width-96 byte model")
    if output.suffix != ".html" or output.resolve() == (root / "demo.html").resolve():
        raise ValueError("Choose an HTML output separate from the template")
    raw = checkpoint.read_bytes()
    page = (root / "demo.html").read_text()
    roles = b""
    if reader:
        from safetensors.torch import load_file

        expected = {k:v.shape for k,v in model.state_dict().items() if not k.startswith(("read.", "head."))}
        expected["roles.weight"] = (4, 480)
        data = load_file(str(reader))
        if ({k:tuple(v.shape) for k,v in data.items()} != expected
                or any(not v.is_floating_point() or v.element_size() != 4 for v in data.values())):
            raise ValueError("Expected a width-96 FP32 role reader")
        roles = reader.read_bytes()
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
    parser.add_argument("--output", type=Path, default=Path("recurrent/local/try.html"))
    print(export(**vars(parser.parse_args())))
