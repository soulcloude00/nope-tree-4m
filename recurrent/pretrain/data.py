"""Pinned raw FineWeb-Edu and TinyStories documents. The loader never executes dataset code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import urllib.request


REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FILE = "sample/10BT/000_00000.parquet"
DIGEST = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
SIZE = 2152819114


def checksum(path):
    h = sha256()
    with path.open("rb") as src:
        for part in iter(lambda:src.read(4*1024*1024),b""):
            h.update(part)
    return h.hexdigest()


SOURCES = {
    "fineweb":(REPO,REVISION,FILE,SIZE,DIGEST),
    "stories":("roneneldan/TinyStories","f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
               "data/train-00000-of-00004-2d5a1467fff1081b.parquet",248731111,
               "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b")
}


def download(root,source="fineweb"):
    repo,rev,file,size,digest = SOURCES[source]
    root.mkdir(exist_ok=True,parents=True)
    target = root/"raw.parquet"
    if not target.exists():
        tmp = target.with_suffix(".part")
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset!=size:
            headers = {"Range":f"bytes={offset}-"} if offset else {}
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=100) as src:
                append = offset and src.status==206
                if append and not src.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise ValueError("Invalid resume range")
                with tmp.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(src,out,length=4*1024*1024)
        if tmp.stat().st_size!=size or checksum(tmp)!=digest:
            raise ValueError("Incomplete or corrupted dataset download")
        tmp.replace(target)
    elif target.stat().st_size!=size or checksum(target)!=digest:
        raise ValueError("Unexpected local data")
    return target


def documents(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=["text"]):
        yield from batch.column(0).to_pylist()


def partition(key):
    return {0:"validation",1:"test"}.get(key[0]%64,"train")


def materialize(rows,root,*,train=128*1024**2,evaluation=512*1024):
    """Keep whole documents in one split, then truncate after the requested byte."""
    root.mkdir(parents=True,exist_ok=True)
    limits = {"train":train+1,"validation":evaluation+1,"test":evaluation+1}
    if min(limits.values())<=1:
        raise ValueError("Need positive target counts")
    done = {k:bytearray() for k in limits}
    counts = {k:0 for k in limits}
    seen = set()
    for row in rows:
        if not isinstance(row,str):
            continue
        raw = row.strip().encode()
        if len(raw)<128 or min(raw)<5:
            continue
        key = sha256(raw).digest()
        if key in seen:
            continue
        seen.add(key)
        split = partition(key)
        if len(done[split])>=limits[split]:
            continue
        piece = (raw+b"\n\n")[:limits[split]-len(done[split])]
        done[split].extend(piece)
        counts[split]+=1
        if all(len(done[k])==n for k,n in limits.items()):
            break
    else:
        raise ValueError("Insufficient distinct documents")
    result = {}
    for k,data in done.items():
        (root/f"{k}.bin").write_bytes(data)
        result[k] = dict(documents=counts[k],bytes=len(data),sha256=sha256(data).hexdigest())
    return result


def prepare(root,train=128*1024**2,evaluation=512*1024,source="fineweb"):
    repo,rev,file,size,digest = SOURCES[source]
    path = download(root,source)
    portions = materialize(documents(path),root,train=train,evaluation=evaluation)
    info = dict(dataset=repo,revision=rev,file=file,bytes=size,sha256=digest,splits=portions)
    (root/"corpus.json").write_text(json.dumps(info,indent=2)+"\n")
    return info


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--source",choices=tuple(SOURCES),default="fineweb")
    cli.add_argument("--train",type=int,default=128*1024**2)
    cli.add_argument("--evaluation",type=int,default=512*1024)
    print(prepare(**vars(cli.parse_args())))
