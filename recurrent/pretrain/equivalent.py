"""Count the sampled next-byte targets using an external tokenizer for scale only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .data import checksum


def count(path,model,*,seed,length,batch,steps,expected=None):
    """Tokenize each target window independently, adding no framing tokens."""
    from tokenizers import Tokenizer,__version__
    raw = path.read_bytes()
    if min(steps,batch,length)<=0 or length*steps*batch>len(raw)-1:
        raise ValueError("Requested stream is too short")
    digest = sha256(raw).hexdigest()
    order = torch.randperm((len(raw)-1)//length,generator=torch.Generator().manual_seed(seed))
    chosen = order[:steps*batch]
    trace = sha256(chosen.numpy()).hexdigest()
    if expected is not None:
        if trace!=expected["order_sha256"] or digest!=expected["corpus"]["splits"]["train"]["sha256"]:
            raise ValueError("Training order or data mismatch")
    tok = Tokenizer.from_file(str(model))
    tok.no_truncation()
    tok.no_padding()
    total = damaged = 0
    for block in chosen.split(1024):
        strings = [raw[i*length+1:(i+1)*length+1].decode(errors="replace") for i in block.tolist()]
        damaged += sum("\ufffd" in s for s in strings)
        total += sum(len(enc.ids) for enc in tok.encode_batch(strings,add_special_tokens=False))
    return dict(version=__version__,tokenizer=checksum(model),stream=digest,order_sha256=trace,
                windows=len(chosen),length=length,bytes=len(chosen)*length,
                windows_with_replacement=damaged,tokens=total)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("record",type=Path)
    parser.add_argument("tokenizer",type=Path)
    args = parser.parse_args()
    r = json.loads(args.record.read_text())
    # Continuations mix additional text with previously seen windows.
    # Count only the fresh side of those batches.
    print(json.dumps(count(args.data,args.tokenizer,seed=r["seed"],length=r["length"],
                           batch=r["batch"]-r.get("replay",0),steps=r["steps"],expected=r),indent=2))
