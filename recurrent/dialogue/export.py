"""Package one binary network and its inference code into a local offline page."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from .chat import open_model
from .model import BinaryLM



def compile_kernel(source):
    """Optional SIMD fast path. Use clang with the wasm32 target and wasm-ld."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"project.wasm"
        subprocess.run(["clang","--target=wasm32","-nostdlib","-O3","-msimd128",
                        "-Wl,--no-entry,--export=project,--export=__heap_base,--export-memory,--strip-all",
                        str(source),"-o",str(target)],check=True)
        return b64encode(target.read_bytes()).decode("ascii")


def snapshot_packet(directory,net,digest):
    """Attach a measured four-million-byte prefill, never an answer to a test question."""
    from .refresh import calibrate
    from .snapshots import resume
    if directory is None:
        return ""
    report = json.loads((directory/"stream.json").read_text())
    last = report["measurements"][-1]
    path = directory/"4000000.safetensors"
    if (last["bytes"]!=4000000 or report["checkpoint"]!=digest or
            last["sha256"]!=sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Expected a complete passage run with matching checkpoint")
    c = resume(net,path,digest=digest)
    bank = calibrate(net)
    def encode(t):
        return b64encode(t.cpu().numpy().astype("<f4").tobytes()).decode("ascii")
    packet = dict(slow=[encode(s) for s in c.state[3]],centers=encode(bank),
                  saved=[list(b) for b in c.span.saved],writes=c.span.writes,
                  messages=report["messages"],filler=report["filler_sha256"])
    return b64encode(json.dumps(packet).encode()).decode("ascii")

def export(checkpoint,output,simd=False,passage=None):
    root = Path(__file__).resolve().parent
    template = root/"chat.html"
    if output.suffix!=".html" or output.resolve() in (template,root.parent/"demo.html"):
        raise ValueError("Choose a new .html file separate from the templates")
    net = open_model(checkpoint)
    if not isinstance(net,BinaryLM):
        raise ValueError("Select an FP32 binary model")
    total = sum(p.numel() for p in net.parameters())
    raw = checkpoint.read_bytes()
    engine = (root.parent/"browser.js").read_text()
    # The shared matrix and recurrent functions are all that chat needs.
    engine,marker,_ = engine.partition("// One causal filter per sample.")
    if not marker:
        raise RuntimeError("Missing end of browser primitives")
    worker = engine+"\n"+(root/"worker.js").read_text()
    page = template.read_text()
    packet = snapshot_packet(passage,net,sha256(raw).hexdigest())
    kernel = compile_kernel(root/"project.c") if simd else ""
    taught = json.loads(checkpoint.with_suffix(".json").read_text()).get("schedule") in ("course","review")
    for key,value in (("__QUESTION__","Why is Earth round?" if taught else "Tell me a joke."),
                      ("__EXERCISE__","What is 6 + 7?" if taught else "How can I learn guitar?"),
                      ("__COUNT__",f"{total:,}"),("__DIGEST__",sha256(raw).hexdigest()[:12]),
                      ("__PASSAGE__",packet),("__KERNEL__",kernel),("__WORKER__",worker),("__MODEL__",b64encode(raw).decode("ascii"))):
        if page.count(key)!=1:
            raise ValueError(f"Unexpected placeholder count for {key}")
        page = page.replace(key,value)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(page)
    return output.resolve()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/l40/fresh.safetensors"))
    cli.add_argument("--output",type=Path,default=Path("recurrent/local/bit-chat.html"))
    cli.add_argument("--simd",action="store_true",help="Include the optional WebAssembly SIMD kernel")
    cli.add_argument("--passage",type=Path,help="Include a completed, public demonstration passage")
    print(export(**vars(cli.parse_args())))
