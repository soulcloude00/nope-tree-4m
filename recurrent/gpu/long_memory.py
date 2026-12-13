"""Controlled recall across a single long user turn, with learned writes enabled."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import torch

from ..dialogue.chat import BinaryConversation
from ..dialogue.model import load_binary,SpanBinaryLM
from ..dialogue.lessons import RESERVED,RESERVED_CODES
from .prefill import fast
from ..dialogue.stream import replay_user
from ..dialogue.snapshots import dump_states


def continuation(chat):
    other = copy.copy(chat)
    other.span = copy.deepcopy(chat.span)
    return other


@torch.inference_mode()
def insert(model,table,ids,raw,chats):
    states = [torch.cat([c.state[3][i] for c in chats]).cuda() for i in range(len(model.blocks)+1)]
    active = [(i,c.span) for i,c in enumerate(chats) if c.span]
    # During a user turn without reserved control bytes, slots cannot
    # enter the slow network. We can therefore batch all write decisions.
    candidates = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda",torch.bfloat16):
        for row in ids.split(8192,1):
            x = row.expand(len(chats),-1)
            h,states = model.through(table[x],x,states)
            actions = model.events(h[:len(active)]).float().softmax(-1)
            candidates.append(actions)
    prob = torch.cat(candidates,dim=1)
    hits = torch.where((prob[:,:,1:4+1]>.5).any(-1))
    events = prob[hits].tolist()
    positions = [[] for _ in active]
    writes = [[] for _ in active]
    for index,t,p in zip(*[a.tolist() for a in hits],events,strict=True):
        positions[index].append(t)
        writes[index].append(p)
    for i,(index,span) in enumerate(active):
        replay_user(span,raw,positions[i],writes[i])
    # Entering a new frame only needs its input feature and the slow state.
    # Keep the actual fast state as well, so a direct next-bit read is valid.
    last = model.predict(h[:,-1].float()).cpu()
    states = [s.float().cpu() for s in states]
    for i,c in enumerate(chats):
        c.state = (0,torch.ones_like(last[i:i+1]),last[i:i+1],
                   [s[i:i+1] for s in states],torch.zeros(1,dtype=torch.long),None)
    torch.cuda.synchronize()
    return time.perf_counter()-start,[len(ps) for ps in positions]


@torch.inference_mode()
def run(path,text,output,boundaries=False,snapshots=None):
    torch.set_num_threads(2)
    net = load_binary(path)
    if not isinstance(net,SpanBinaryLM):
        raise ValueError("Expected the register model")
    device_net = fast(copy.deepcopy(net).cuda())
    table = device_net.encode(device_net.charts()[0])
    raw = text.read_bytes()[:4000000]
    if len(raw)!=4000000 or min(raw)<5:
        raise ValueError("Need four million bytes without role controls")
    ids = torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().cuda()[None]
    report = dict(checkpoint=sha256(path.read_bytes()).hexdigest(),text=sha256(raw).hexdigest(),
                  gap=len(raw),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),rows=[])
    samples = ([("name",n,"My name is "+n+".","What is my name?") for n in RESERVED[:4]]+
               [("code",c,"The code is "+c+".","What is the code?") for c in RESERVED_CODES[:4]])
    if snapshots is not None:
        snapshots.mkdir(parents=True,exist_ok=False)
    for kind,value,prompt,q in samples:
        chats = [BinaryConversation(net,memory=enabled) for enabled in (True,False)]
        rows = []
        def record(answer):
            return dict(text=answer.decode(errors="replace"),
                        match=bool(re.search(rb"\b"+value.encode()+rb"\b",answer,re.I)))
        for chat in chats:
            intro = chat.reply(prompt,80,0.)
            immediate = continuation(chat).reply(q,80,0.)
            rows.append(dict(memory=bool(chat.span),intro=record(intro),
                             immediate=record(immediate),writes=chat.span.writes if chat.span else 0))
            chat.feed(b"\2")
        elapsed,events = insert(device_net,table,ids,raw,chats)
        if snapshots is not None:
            dump_states(snapshots/f"{len(report['rows'])}.safetensors",chats,digest=report["checkpoint"])
        for chat,row in zip(chats,rows,strict=True):
            if boundaries:
                # Same stored values, no ground-truth write or read, three
                # causal policies for the start of the final question.
                row["retained"] = bool(chat.span and value.encode() in chat.span.saved)
                for policy in ("new_turn","damped","restart"):
                    branch = continuation(chat)
                    if policy=="damped":
                        slow = [state*.125 for state in branch.state[3]]
                        branch.state = (*branch.state[:3],slow,*branch.state[4:])
                    if policy=="restart":
                        # Drop every continuous state and preserve the slots.
                        fresh = BinaryConversation(net,memory=bool(branch.span))
                        fresh.feed(b"\1")
                        branch.state = fresh.state
                    branch.feed(b"\2"+q.encode()+b"\3")
                    row[policy] = record(branch.complete(80,0.))
            chat.feed(b"\n\n"+q.encode()+b"\3")
            row["delayed"] = record(chat.complete(80,0.))
            row["further_writes"] = chat.span.writes-row["writes"] if chat.span else 0
        report["rows"].append(dict(kind=kind,value=value,seconds=elapsed,events=events[0],cases=rows))
        output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(value,round(elapsed,2),events[0],[r["delayed"]["match"] for r in rows],flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--text",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--boundaries",action="store_true")
    cli.add_argument("--snapshots",type=Path)
    args = cli.parse_args()
    run(args.model,args.text,args.output,args.boundaries,args.snapshots)
