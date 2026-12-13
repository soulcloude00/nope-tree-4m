"""Replay one real history, then reopen the saved prefix for independent questions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from .generate import load
from .latency import single_thread
from .prefix import CursorPrefix
from .quotes import history, windows


def timed(fn):
    wall = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    result = fn()
    return result,dict(cpu_ns=time.thread_time_ns()-cpu,wall_ns=time.perf_counter_ns()-wall)


@torch.inference_mode()
def trace(prefix,question,count):
    """Hash all FP32 logits, including the prompt and each autoregressive step."""
    stream = prefix._stream
    out = bytearray()
    digest = sha256()
    with stream.trial(len(question)+count-1):
        stream.continuation.start_prompt()
        scores = stream.feed(question,last=False)
        digest.update(scores.contiguous().numpy())
        for i in range(count):
            byte = int(scores[-1].argmax())
            out.append(byte)
            if i+1<count:
                scores = stream.feed(bytes([byte]),last=False)
                digest.update(scores.contiguous().numpy())
    return dict(scores=digest.hexdigest(),sha256=sha256(out).hexdigest())


def measure(model,library,data,seed,directory):
    source = directory/"input"
    saved = directory/"state.safetensors"
    source.write_bytes(data)

    def start(saved=None):
        return CursorPrefix(model,library,source.read_bytes(),saved=saved)

    full,initial = timed(start)
    size,write = timed(lambda:full.save(saved))
    summary = dict(initial=initial,write=write,saved_bytes=size,index_bytes=full.index_bytes,
                   state_bytes=full._stream.states.nbytes,bank_bytes=24*10*8,
                   saved_sha256=sha256(saved.read_bytes()).hexdigest())
    print("Initial",summary,flush=True)
    rows = []
    tests = list(windows(len(data),seed))
    for repeat in range(6):
        prefix,elapsed = timed(lambda:start(saved))
        if not torch.equal(prefix._stream.states,full._stream.states):
            raise RuntimeError("Different recurrent states")
        cases = []
        for i,width,count in tests[12*repeat:12*(repeat+1)]:
            q = data[i:i+width]
            ordinary = trace(full,q,count)
            restored = trace(prefix,q,count)
            shortcut = sha256(prefix.ask(q,count)).hexdigest()
            if restored!=ordinary or shortcut!=ordinary["sha256"]:
                raise RuntimeError("Different saved-history predictions")
            cases.append(dict(start=i,width=width,count=count,ordinary=ordinary,
                              restored=restored,shortcut=shortcut))
        rows.append(dict(repeat=repeat,load=elapsed,cases=cases))
        print("Reload",repeat,elapsed,len(cases),"checks passed",flush=True)
        del prefix
    return summary,rows


def evaluate(checkpoint,library,calgary):
    with single_thread(library) as threads,TemporaryDirectory() as tmp:
        model = load(checkpoint)
        recipe = json.loads(checkpoint.with_suffix(".json").read_text())
        data,_ = history(calgary,recipe)
        seed = 88471
        summary,rows = measure(model,library,data,seed,Path(tmp))
        env = dict(task="reopen",seeds=[seed],torch=str(torch.__version__),threads=threads,
                   checkpoint=recipe["sha256"],library=sha256(library.read_bytes()).hexdigest(),
                   history=sha256(data).hexdigest(),bytes=len(data),**summary)
    return dict(env=env,rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/wiki37.safetensors"))
    cli.add_argument("--library",type=Path,required=True)
    cli.add_argument("--calgary",type=Path,default=Path("recurrent/local/calgary"))
    cli.add_argument("--write",type=Path,required=True)
    args = cli.parse_args()
    report = evaluate(args.checkpoint,args.library,args.calgary)
    args.write.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
