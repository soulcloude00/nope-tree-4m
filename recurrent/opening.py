"""First opening with a bounded neural suffix, exact reloading and fresh-text controls."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from .generate import load
from .latency import single_thread
from .prefix import CursorPrefix
from .quotes import history, windows
from .reopen import timed


@torch.inference_mode()
def forecast(prefix,text):
    """An independent marked stream after the shared history, with no gaps or resets."""
    stream = prefix._stream
    pieces = []
    with stream.trial(len(text)-1):
        stream.continuation.start_prompt()
        for i in range(0,len(text)-1,2048):
            data = text[i:min(i+2048,len(text)-1)]
            pieces.append(stream.feed(data,last=False))
    return torch.cat(pieces).log_softmax(-1)


def score(ref,scores,labels):
    # Keep the first page separate so long-run averages cannot hide a cold-start failure.
    out = {}
    for name,limit in (("first",256),("all",len(labels))):
        p,q,y = ref[:limit],scores[:limit],labels[:limit]
        original,pred = p.argmax(1),q.argmax(1)
        a,b = original==y,pred==y
        loss = -q.gather(1,y[:,None]).double().mean()/math.log(2)
        divergence = (p.double().exp()*(p.double()-q.double())).sum(1).mean()/math.log(2)
        out[name] = dict(targets=limit,bpb=float(loss),kl_bits=float(divergence),
                         correct=int(b.sum()),gained=int((~a&b).sum()),lost=int((a&~b).sum()),
                         changed=int((original!=pred).sum()))
    return out


def queries(prefix,source,seed,prior):
    controls = []
    for start,width,count in windows(len(source),seed):
        cue = source[start:start+width]
        expected = source[start+width:start+width+count]
        result = prefix.ask(cue,count)
        controls.append((result==expected,sha256(result).hexdigest()))
    if prior is None:
        prior = controls
    score = dict(correct=sum(hit for hit,_ in controls),answers=[digest for _,digest in controls],
                 gained=sum(x and not y for (x,_),(y,_) in zip(controls,prior,strict=True)),
                 lost=sum(y and not x for (x,_),(y,_) in zip(controls,prior,strict=True)))
    return score,controls


def measure(model,library,data,heldout,seed,directory):
    source = directory/"input"
    source.write_bytes(data)
    saved = directory/"exact"
    def start(method):
        raw = source.read_bytes()
        if method=="recent":
            raw = raw[-2048:]
        return CursorPrefix(model,library,raw,saved=saved if method=="saved" else None,
                            neural_tail=method if type(method) is int else None)

    full,elapsed = timed(lambda:start("full"))
    full.save(saved)
    ref = forecast(full,heldout)
    labels = torch.tensor(list(heldout[1:]))
    baseline,prior = queries(full,data,seed,None)
    rows = [dict(method="full",time=[elapsed],quotes=baseline,text=score(ref,ref,labels))]
    print("full",elapsed,rows[0]["text"],flush=True)
    del full
    order = ["recent",0,2048,16384,65536,"saved"]
    times = {key:[] for key in order}
    rng = random.Random(seed)
    for repeat in range(5):
        rng.shuffle(order)
        for key in order:
            prefix,elapsed = timed(lambda:start(key))
            times[key].append(elapsed)
            if repeat==0:
                continuation = forecast(prefix,heldout)
                quotes,answers = queries(prefix,data,seed,prior)
                if key=="saved" and (not torch.equal(continuation,ref) or answers!=prior):
                    raise RuntimeError("Nonidentical saved predictions")
                record = dict(method=key,time=times[key],quotes=quotes,text=score(ref,continuation,labels))
                rows.append(record)
                print(key,elapsed,quotes["correct"],record["text"]["all"],flush=True)
                del continuation
            del prefix
        print("Completed timing block",repeat+1,flush=True)
    return rows


def evaluate(checkpoint,library,calgary):
    with single_thread(library) as threads,TemporaryDirectory() as tmp:
        model = load(checkpoint)
        recipe = json.loads(checkpoint.with_suffix(".json").read_text())
        data,parts = history(calgary,recipe)
        start = len(data)-sum(len(v) for k,v in parts.items() if k!="news")
        heldout = parts["news"][start:start+65537]
        if start<=0 or len(heldout)!=65537 or data[-64:]!=parts["news"][start-64:start]:
            raise ValueError("Unexpected split")
        seed = 88471
        rows = measure(model,library,data,heldout,seed,Path(tmp))
        env = dict(task="opening",seeds=[seed],torch=str(torch.__version__),threads=threads,
                   checkpoint=recipe["sha256"],library=sha256(library.read_bytes()).hexdigest(),
                   history=sha256(data).hexdigest(),bytes=len(data),news_offset=start,
                   news=sha256(parts["news"]).hexdigest(),fresh=sha256(heldout).hexdigest())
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
