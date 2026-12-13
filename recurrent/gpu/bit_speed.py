"""Time the binary dialogue checkpoint on resident raw bytes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import torch
from safetensors.torch import load_file
from ..dialogue.model import BINARY_MODELS
from .prefill import fast,delta


@torch.inference_mode()
def main(path,source,output):
    info = json.loads(path.with_suffix(".json").read_text())
    if sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
        raise ValueError("Digest mismatch")
    net = BINARY_MODELS[info["model"]](info["width"],info["layers"])
    net.load_state_dict(load_file(str(path)))
    net.eval().cuda()
    raw = source.read_bytes()[:4000000]
    if len(raw)!=4000000:
        raise ValueError("Expected at least four million bytes")
    x = torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().cuda()[None]
    table = net.encode(net.charts()[0])
    def feed(ids,tile=16384):
        state = None
        for u in ids.split(tile,1):
            h,state = net.through(table[u],u,state)
        fast_state = net.predict(h[:,-1])
        return fast_state,state
    check_ids = x[:,:8192].clone()
    check_ids[:,135]=3
    check_ids[:,4200]=4
    check_ids[:,7821]=3
    base,h = feed(check_ids)
    fast(net)
    y,s = feed(check_ids,1024)
    checks = [delta(a,b) for a,b in zip([base]+h,[y]+s)]
    print(checks,flush=True)
    if any(not row["relative"]<.001 for row in checks):
        raise ArithmeticError("Failed fast state check")
    data = dict(model=info["sha256"],torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                dtype="bfloat16",checks=checks,tile=16384,sha256=sha256(raw).hexdigest(),rows=[])
    with torch.autocast("cuda",torch.bfloat16):
        for n in (8192,131072,1048576,4000000):
            ids = x[:,:n]
            feed(ids)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            durations = []
            for _ in range(3):
                start = time.perf_counter()
                vector,held = feed(ids)
                odds = (net.probe[0]*vector).sum(-1)
                torch.cuda.synchronize()
                durations.append(time.perf_counter()-start)
            if not odds.isfinite().all():
                raise ArithmeticError("Invalid log odds")
            row = dict(length=n,seconds=durations,peak=torch.cuda.max_memory_allocated(),
                       carried=sum(z.nbytes for z in held))
            data["rows"].append(row)
            print("TIMED",n,median(durations),row["peak"],flush=True)
            output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--text",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    main(args.model,args.text,args.output)
