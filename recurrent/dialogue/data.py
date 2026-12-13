"""Materialize the public, pinned conversational sources as compact UTF-8 segments."""
from hashlib import sha256
import json
from pathlib import Path
import argparse
import urllib.request

import pyarrow.parquet as pq


SOURCES = (
    ("HuggingFaceTB/everyday-conversations-llama3.1-2k","14f543216b9ba42b6b951dc5bd199460d193b162",
     "data/train_sft-00000-of-00001.parquet",2050609,
     "4750214d12b4b92d07fca953e0b5cc59e313c575282d08b605c639aa87531daa"),
    ("HuggingFaceTB/smol-smoltalk","f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
     "data/train-00000-of-00004.parquet",229710350,
     "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856"),
    ("HuggingFaceTB/smol-smoltalk","f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
     "data/train-00001-of-00004.parquet",230298184,
     "5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6"),
    ("HuggingFaceTB/smol-smoltalk","f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
     "data/train-00002-of-00004.parquet",230587255,
     "aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7"),
    ("HuggingFaceTB/smol-smoltalk","f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
     "data/train-00003-of-00004.parquet",231879938,
     "c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db"),
)


def fetch(root,extended=False,*,base_only=False):
    root.mkdir(exist_ok=True,parents=True)
    records = []
    for i,(repo,rev,sub,length,expected) in enumerate(SOURCES[:2] if base_only else SOURCES if extended else SOURCES[:3]):
        target = root/f"source-{i}.parquet"
        if not target.exists():
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{sub}"
            tmp = target.with_suffix(".part")
            with urllib.request.urlopen(url,timeout=60) as response,tmp.open("wb") as out:
                while block:=response.read(1024*1024):
                    out.write(block)
            if tmp.stat().st_size!=length:
                raise ValueError("Unexpected download size")
            tmp.replace(target)
        digest = sha256()
        with target.open("rb") as inp:
            while block:=inp.read(1024*1024):
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError("Conversation source checksum mismatch")
        pf = pq.ParquetFile(target)
        print(repo,len(pf.schema),pf.metadata.num_rows,pf.schema.names,digest.hexdigest(),flush=True)
        records.append(dict(repo=repo,revision=rev,shard=sub,bytes=length,sha256=digest.hexdigest(),
                            rows=pf.metadata.num_rows))
    (root/"sources.json").write_text(json.dumps(records,indent=2)+"\n")



def pack(messages):
    """Convert complete conversation turns into byte controls and assistant target flags."""
    turns = [m for m in messages if m["role"]!="system"]
    if not turns or len(turns)%2:
        return
    x, y = bytearray(b"\x01"), bytearray(b"\0")
    for i,m in enumerate(turns):
        assistant = i%2
        if m["role"]!=("user","assistant")[assistant]:
            return
        s = m["content"].strip()
        if not s or len(s)>4096 or any(c in s for c in ("\x00","\x01","\x02","\x03","\x04")):
            return
        raw = s.encode()
        if len(s)*1.15<len(raw) or len(raw)>4096 or "\x7f" in s:
            return
        x.append(2+assistant)
        y.append(0)
        if assistant:
            raw += b"\x04"
        x.extend(raw)
        y.extend(bytes([assistant])*len(raw))
    longest = max((m["content"] for m in turns[::2]),key=len)
    return bytes(x),bytes(y)," ".join(longest.casefold().split()).encode()


def partition(prompt):
    bucket = int.from_bytes(sha256(prompt).digest()[:4],"big")%100
    return ("test","val")[bucket] if bucket<2 else "train"


def prepare(root,extended=False,*,base_only=False):
    from contextlib import ExitStack
    seen = set()
    stats = {}
    for i in range(2):
        with ExitStack() as ctx:
            splits = ("train","val","test")
            streams = {s:[ctx.enter_context((root/f"{s}{i}.{ext}").open("wb")) for ext in ("bin","mask")]
                       for s in splits}
            for s in splits:
                stats[s+str(i)] = dict(dialogs=0,bytes=0,answer_bytes=0)
            for batch in pq.ParquetFile(root/f"source-{i}.parquet").iter_batches(1024,columns=["messages"]):
                for msgs in batch.column(0).to_pylist():
                    row = pack(msgs)
                    if row is None:
                        continue
                    data,mask,prompt = row
                    h = sha256(data).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                    s = partition(prompt)
                    streams[s][0].write(data)
                    streams[s][1].write(mask)
                    totals = stats[s+str(i)]
                    totals["dialogs"] += 1
                    totals["bytes"] += len(data)
                    totals["answer_bytes"] += mask.count(b"\1")
        print(stats,flush=True)
    (root/"stats.json").write_text(json.dumps(stats,indent=2)+"\n")

    if base_only:
        return
    for i,key in ((2,"new"),(3,"third"),(4,"fourth")):
        if i==3 and not extended:
            break
        n = 0
        with (root/(key+".bin")).open("wb") as out, (root/(key+".mask")).open("wb") as flags:
            for batch in pq.ParquetFile(root/f"source-{i}.parquet").iter_batches(1024,columns=["messages"]):
                for messages in batch.column(0).to_pylist():
                    entry = pack(messages)
                    if entry is None:
                        continue
                    row,mask,prompt = entry
                    h = sha256(row).digest()
                    if partition(prompt)!="train" or h in seen:
                        continue
                    seen.add(h)
                    n += 1
                    out.write(row)
                    flags.write(mask)
        kept = (root/(key+".bin")).read_bytes()
        stats = dict(kept=n,train_bytes=len(kept),train_digest=sha256(kept).hexdigest())
        (root/(key+".json")).write_text(json.dumps(stats,indent=2)+"\n")
        print(key,stats,flush=True)


if __name__=="__main__":
    from . import exercises
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--extended",action="store_true",help="Also prepare SmolTalk training shards three and four")
    size.add_argument("--base-only",action="store_true",help="Prepare only the two sources with test splits")
    args = parser.parse_args()
    fetch(args.path,args.extended,base_only=args.base_only)
    prepare(args.path,args.extended,base_only=args.base_only)
    exercises.prepare(args.path)
