"""Test a sufficient condition for finishing an exact greedy quote without more neural calls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import torch

from .data import wikitext
from .generate import load
from .latency import single_thread
from .stream import Stream


def windows(n,seed):
    """Eight disjoint, stratified positions per cue and answer length. No content filtering."""
    schedule = [(q,k) for q in (16,64,256) for k in (8,64,256)]
    rng = random.Random(seed)
    for band in range(8):
        rng.shuffle(schedule)
        for i,(q,k) in enumerate(schedule):
            ix = 9*band+i
            start = rng.randrange(max(512,ix*n//72),(ix+1)*n//72-512)
            yield start,q,k


@torch.inference_mode()
def answer(stream, question, count, certify):
    start = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    result = bytearray()
    skipped = 0
    with stream.trial(len(question)+count-1):
        stream.continuation.start_prompt()
        scores = stream.feed(question)
        for i in range(count):
            x = int(scores.argmax())
            if certify and count-i>1:
                tail = stream.continuation.certified_tail(count-i)
                if tail and x==tail[0]:
                    result.extend(tail)
                    skipped = len(tail)-1
                    break
            result.append(x)
            if i+1<count:
                scores = stream.feed(bytes([x]))
    spent = time.thread_time_ns()-cpu
    elapsed = time.perf_counter_ns()-start
    return bytes(result),dict(cpu_ns=spent,wall_ns=elapsed,skipped=skipped)


def measure(model, library, data, seed):
    if len(data)!=4_000_000:
        raise ValueError("Expected a four-million-byte history")
    stream = Stream(model,library=library,native=True,continuation="cursor")
    start = time.perf_counter()
    for i in range(0,len(data),2048):
        stream.feed(data[i:i+2048])
    prefix = time.perf_counter()-start
    print("Indexed",len(data),prefix,flush=True)
    for flag in (False,True):
        answer(stream,data[1024:1088],64,flag)
    rows = []
    parity = {}
    for start,width,count in windows(len(data),seed):
        q = data[start:start+width]
        truth = data[start+width:start+width+count]
        pointer = data.rindex(q)
        literal = data[pointer+width:pointer+width+count]
        pair = (width,count)
        first = parity[pair] = not parity.get(pair,False)
        check = {}
        row = dict(start=start,width=width,count=count,source=pointer,certify_first=first,
                   expected=sha256(truth).hexdigest(),literal=sha256(literal).hexdigest())
        for flag in (first,not first):
            name = "shortcut" if flag else "ordinary"
            check[name],stats = answer(stream,q,count,flag)
            row[name] = dict(**stats,sha256=sha256(check[name]).hexdigest())
        if check["shortcut"]!=check["ordinary"] or len(check["ordinary"])!=count:
            raise RuntimeError("Shortcut changed the greedy output")
        rows.append(row)
        if len(rows)%9==0:
            print(len(rows),"matched pairs",sum(r["shortcut"]["skipped"] for r in rows),
                  "calls saved",flush=True)
    assert len(data)==stream.memory.end==stream.continuation.end
    return prefix,rows


def evaluate(checkpoint,library,calgary):
    with single_thread(library) as threads:
        model = load(checkpoint)
        corpus,metadata = wikitext(torch.device("cpu"))
        recipe = json.loads(checkpoint.with_suffix(".json").read_text())
        if metadata!=recipe["corpus"]:
            raise ValueError("Expected matching training metadata")
        parts = {part:corpus[part].numpy().tobytes() for part in ("validation","test")}
        for name in ("book1","book2","news"):
            parts[name] = (calgary/name).read_bytes()
        data = b"".join(parts.values())[:4_000_000]
        seed = 88471
        elapsed,rows = measure(model,library,data,seed)
        env = dict(task="quotes",seeds=[seed],torch=str(torch.__version__),threads=threads,
                   checkpoint=recipe["sha256"],library=sha256(library.read_bytes()).hexdigest(),
                   history=sha256(data).hexdigest(),bytes=len(data),prefix_seconds=elapsed,
                   parts=[dict(name=k,bytes=len(v),sha256=sha256(v).hexdigest()) for k,v in parts.items()])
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
