"""An independent continuous passage with learned writes live throughout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import torch

from .chat import BinaryConversation,open_model
from .snapshots import dump_states
from .stream import Prefill


def passage(inputs,book):
    sources = [inputs/key for key in ("validation","test","alice29.txt","asyoulik.txt","lcet10.txt","plrabn12.txt")]
    parts = [item.read_bytes() for item in [*sources,book]]
    raw = b"\n".join(parts)[:4000000]
    if len(raw)!=4000000 or min(raw)<5:
        raise ValueError("The gap must be four million ordinary bytes")
    return raw,[dict(name=f.name,sha256=sha256(b).hexdigest()) for f,b in zip([*sources,book],parts,strict=True)]


def run(path,inputs,book,output,name="Anton Marsden",code="QZ73-19"):
    torch.set_num_threads(2)
    net = open_model(path)
    raw,sources = passage(inputs,book)
    c = BinaryConversation(net)
    display = (f"My name is {name}.",f"The code is {code}.")
    replies = [c.reply(v,80,0.).decode(errors="replace") for v in display]
    transcript = dict(checkpoint=sha256(path.read_bytes()).hexdigest(),messages=display,replies=replies,
                      torch=str(torch.__version__),input_files=sources,bytes=len(raw),device="cpu",
                      filler_sha256=sha256(raw).hexdigest(),measurements=[])
    c.feed(b"\2")
    scanner = Prefill(net,512)
    output.mkdir(parents=True,exist_ok=False)
    pos,events,total = 0,0,0.
    for stop in (0,65536,262144,1048576,2097152,3145728,4000000):
        if stop:
            t = time.monotonic()
            events += scanner(c,raw[pos:stop])
            total += time.monotonic()-t
        pos = stop
        digest = dump_states(output/f"{pos}.safetensors",[c],digest=transcript["checkpoint"])
        record = dict(bytes=pos,sha256=digest,seconds=round(total,4),writes=c.span.writes,
                      events=events,saved=[r.hex() for r in c.span.saved])
        transcript["measurements"].append(record)
        (output/"stream.json").write_text(json.dumps(transcript,indent=2)+"\n")
        print(pos,round(total,2),c.span.writes,events,c.span.saved,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","inputs","book","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--name",default="Anton Marsden")
    cli.add_argument("--code",default="QZ73-19")
    args = cli.parse_args()
    run(args.model,args.inputs,args.book,args.output,args.name,args.code)
