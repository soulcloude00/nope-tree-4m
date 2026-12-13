"""Test exact reuse of one identical suffix across different introductions.

During an ordinary user message, slots are write-only. Accept a shortcut
only at a verified match of the recurrent banks and pending-write state.
The cleared turn vector must be zero. Its zero signs are immaterial.
No approximation tolerance and no exchange of stored personal values.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .chat import BinaryConversation,open_model
from .passage import passage
from .refresh import calibrate,fork,refresh
from .snapshots import resume
from .stream import Prefill


def same_state(a,b):
    """Bitwise identity for the recurrent banks and a cleared turn vector.

    In a user turn the last register is exactly zero. Projected vectors
    times a false write mask can give it mixed zero signs. No future
    operation tests their sign or divides by this register. Preserve the
    caller's zero signs when reusing a common suffix.
    """
    if len(a)!=len(b) or len(a)<2 or a[-1].shape!=b[-1].shape:
        return False
    if (a[-1].dtype!=torch.float32 or b[-1].dtype!=torch.float32 or
            torch.count_nonzero(a[-1]) or torch.count_nonzero(b[-1])):
        return False
    return all(
        x.dtype==y.dtype==torch.float32 and x.shape==y.shape and
        torch.isfinite(x).all() and torch.equal(x.view(torch.int32),y.view(torch.int32))
        for x,y in zip(a[:-1],b[:-1],strict=True))


def ordinary(chat):
    span = chat.span
    return (span is not None and span.user and not span.answer and span.offset is None
            and not span.completed and span.pending is None and chat.state[0]==0)


def can_join(chat,reference):
    return (chat.net is reference.net and ordinary(chat) and ordinary(reference)
            and same_state(chat.state[3],reference.state[3]))


def replace_slow(chat,end):
    """Valid for an ordinary suffix with no committed writes. Next input must be a full frame."""
    if not ordinary(end) or not ordinary(chat) or chat.net is not end.net:
        raise ValueError("Expected ordinary user boundaries from the same network")
    states = [s.clone() for s in end.state[3][:-1]]+[chat.state[3][-1]]
    chat.state = (*chat.state[:3],states,*chat.state[4:])
    chat.needs_frame = True


class SharedPassage:
    """Reuse a recorded deterministic CPU run with no committed writes on its tail."""
    def __init__(self,model,raw,source):
        net = open_model(model)
        digest = sha256(model.read_bytes()).hexdigest()
        if not isinstance(raw,bytes) or not raw or not hasattr(net,"events"):
            raise ValueError("Expected a fixed ordinary passage and a span checkpoint")
        self.checkpoint = digest
        self.threads = torch.get_num_threads()
        self.net = net
        self.weights = self._fingerprint()
        trace = json.loads((source/"stream.json").read_text())
        if (trace["checkpoint"]!=digest or trace["torch"]!=str(torch.__version__)
                or trace["device"]!="cpu" or trace["bytes"]!=len(raw)
                or trace["filler_sha256"]!=sha256(raw).hexdigest() or min(raw)<5):
            raise ValueError("Different model, runtime or text")
        self.raw = raw
        self.scanner = Prefill(net,512)
        self.points = {}
        writes = -1
        for row in trace["measurements"]:
            n = row["bytes"]
            if not 0<=n<=len(raw) or (n<len(raw) and n%512) or n in self.points:
                raise ValueError("Expected unique cuts on tile boundaries")
            path = source/f"{n}.safetensors"
            if sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
                raise ValueError("State digest mismatch")
            self.points[n] = resume(net,path,digest=digest)
            span = self.points[n].span
            if span is None or span.writes!=row["writes"] or span.writes<writes:
                raise ValueError("Invalid reference write counts")
            writes = span.writes
        if list(self.points)!=sorted(self.points) or 0 not in self.points or len(raw) not in self.points:
            raise ValueError("Missing or unordered reference cuts")
        self.end = self.points[len(raw)]
        if not ordinary(self.end) or torch.count_nonzero(self.end.state[3][-1]):
            raise ValueError("The final write must be settled")
        # A 32K point was not in the recorded stream. Reconstruct it and
        # require the same 65,536-byte state as the original CPU execution.
        if 65536 in self.points and 32768 not in self.points:
            middle = fork(self.points[0])
            self.scanner(middle,raw[:32768])
            check = fork(middle)
            self.scanner(check,raw[32768:65536])
            if not can_join(check,self.points[65536]) or check.span.writes!=self.points[65536].span.writes:
                raise ArithmeticError("Could not reproduce reference prefill")
            self.points[32768] = middle
        self.cuts = sorted(n for n,c in self.points.items() if 0<n<len(raw) and ordinary(c)
                           and c.span.writes==self.end.span.writes)

    def _fingerprint(self):
        digest = sha256()
        for tensor in self.net.state_dict().values():
            if tensor.device.type!="cpu" or tensor.dtype!=torch.float32:
                raise ValueError("Expected a float32 CPU model")
            digest.update(tensor.contiguous().numpy())
        return digest.digest()

    def advance(self,chat):
        """On a miss fall back to scanning. Role changes are outside this operation."""
        pos = events = 0
        start = time.monotonic()
        if (chat.net is not self.net or self.net.training or self.threads!=torch.get_num_threads()
                or torch.is_autocast_enabled("cpu") or self.weights!=self._fingerprint()):
            raise ValueError("Model or CPU runtime changed")
        for n in [*self.cuts,len(self.raw)]:
            events += self.scanner(chat,self.raw[pos:n])
            pos = n
            if n<len(self.raw) and can_join(chat,self.points[n]):
                replace_slow(chat,self.end)
                break
        return dict(scanned=pos,reused=len(self.raw)-pos,events_in_scanned_prefix=events,
                    seconds=round(time.monotonic()-start,5))


# These prompts were written after fixing the candidate retention to one eighth.
# No calibration or training script imports this file.
TRIALS = (
    ("Nita Larkin","SR04-63","Which name did I introduce myself with?","Can you repeat the code I shared?"),
    ("Bennet","00295","How should you address me?","What was that code I asked about?"),
    ("Hina Sen","J53K","Could you remind me of my name, please?","Which code did we start with?"),
    ("Matilde","706811","What should you put on my name tag?","Read my code back to me."),
    ("Leila Mora","A97-2C","If you remember my name, say it.","Can I get my code again?"),
    ("Lenka","04089","I forgot what I said my name was. Do you know?","Could you say my code one more time?"),
    ("Nora Bell","BX8Y-44","What do you think my name is?","Can you give me the number from earlier?"),
    ("Dario","V3428","Do you still know who I am?","Do you still have the code?"),
    ("Yun Li","007009","Tell me the name I introduced myself with.","Remind me which code was mine."),
    ("Alba","Z742-K","What name did we settle on?","Can you check which code I gave you?"),
    ("Robin Wells","F601D","Do you remember the name from our first message?","What code was in my earlier message?"),
    ("Karin","39211","What did I ask you to call me again?","Tell me the code we talked about."),
)
NEUTRAL = ("What is your name?","How do I learn to code?","Have you got a joke?","Can you introduce yourself?",
           "Tell me about guitar chords.","How are you feeling?","What is a good name for a dog?",
           "Tell me a short story.","Do you write computer code?","What should I do today?",
           "Who are you?","What is a code of conduct?")


def opening(net,name,code):
    c = BinaryConversation(net)
    intros = [c.reply(q,80).decode(errors="replace")
              for q in (f"My name is {name}.",f"The code is {code}.")]
    c.feed(b"\2")
    return c,intros


def test_turn(c,prior,retain,q,expected):
    x = fork(c)
    before = x.span.reads
    if retain!=1.:
        refresh(x,prior,retain)
    answer = x.reply(q,80).decode(errors="replace")
    return dict(answer=answer,exact=answer==expected if expected else None,reads=x.span.reads-before,
                writes=x.span.writes-c.span.writes,retain=retain)


def verify(net,bank,report,source,verification):
    """Compare a fully scanned alternate introduction against a cache hit."""
    from safetensors.torch import load_file
    first = report["rows"][0]
    old,other = [json.loads((p/"stream.json").read_text()) for p in (source,verification)]
    if (other["messages"]!=[f"My name is {first['name']}.",f"The code is {first['code']}."]
            or other["replies"]!=first["intros"] or old["messages"]==other["messages"]
            or other["checkpoint"]!=report["checkpoint"] or other["filler_sha256"]!=report["text"]
            or other["torch"]!=report["torch"] or other["device"]!="cpu"):
        raise ValueError("Expected an independent run for the first cache trial")
    comparisons = []
    for one,two in zip(old["measurements"],other["measurements"],strict=True):
        n = one["bytes"]
        if n!=two["bytes"] or one["saved"]==two["saved"]:
            raise ValueError("Expected aligned cuts and distinct slots")
        for path,row in ((source,one),(verification,two)):
            if sha256((path/f"{n}.safetensors").read_bytes()).hexdigest()!=row["sha256"]:
                raise ValueError("Snapshot checksum mismatch")
        a,b = [load_file(str(p/f"{n}.safetensors")) for p in (source,verification)]
        if set(a)!=set(b) or any(t.dtype!=torch.float32 or not torch.isfinite(t).all()
                                 for t in [*a.values(),*b.values()]):
            raise ValueError("Invalid state")
        key = f"0.{len(net.blocks)}"
        if torch.count_nonzero(a[key]) or torch.count_nonzero(b[key]):
            raise ArithmeticError("Turn vector was not cleared")
        mismatch = {k:int((a[k].view(torch.int32)!=b[k].view(torch.int32)).sum()) for k in a}
        signs = mismatch.pop(key)
        if n>=first["prefill"]["scanned"] and sum(mismatch.values()):
            raise ArithmeticError("Slow states differ after the cache hit")
        comparisons.append(dict(bytes=n,turn_zero_signs=signs,different=sum(mismatch.values()),
                                compared=sum(t.numel() for k,t in a.items() if k!=key)))
    end = resume(net,verification/f"{report['length']}.safetensors",digest=report["checkpoint"])
    if end.span.saved!=[first["name"].encode(),first["code"].encode(),b""]:
        raise ArithmeticError("Personal registers changed on full replay")
    checked = 0
    for probe in first["probes"]:
        for arm in probe["arms"]:
            if test_turn(end,bank,arm["retain"],probe["question"],probe["expected"])!=arm:
                raise ArithmeticError("Predictions differ on full replay")
            checked += 1
    return dict(stream=other,comparisons=comparisons,matching_answers=checked)


def run(model,source,inputs,book,output,verification=None):
    torch.set_num_threads(2)
    raw,_ = passage(inputs,book)
    start = time.monotonic()
    cache = SharedPassage(model,raw,source)
    elapsed = time.monotonic()-start
    net = cache.net
    bank = calibrate(net)
    report = dict(checkpoint=cache.checkpoint,torch=str(torch.__version__),text=sha256(raw).hexdigest(),
                  length=len(raw),prior_sha256=sha256(bank.numpy()).hexdigest(),
                  init_seconds=round(elapsed,5),rows=[])
    for (name,code,q1,q2),neutral in zip(TRIALS,NEUTRAL,strict=True):
        chat,intros = opening(net,name,code)
        stats = cache.advance(chat)
        fields = [chat.span.saved[i]==v.encode() for i,v in enumerate([name,code])]
        probes = []
        for kind,q,expected in (("name",q1,f"Your name is {name}."),
                                ("code",q2,f"The code is {code}."),("neutral",neutral,None)):
            arms = [test_turn(chat,bank,r,q,expected) for r in (1.,.5,.125,0.)]
            probes.append(dict(kind=kind,question=q,expected=expected,arms=arms))
        report["rows"].append(dict(name=name,code=code,intros=intros,retained=fields,prefill=stats,probes=probes))
        print(name,stats,fields,[[a["exact"] if t["expected"] else a["reads"] for a in t["arms"]]
                                 for t in probes],flush=True)
        output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if verification:
        report["verification"] = verify(net,bank,report,source,verification)
        output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","source","inputs","book","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--verification",type=Path)
    args = cli.parse_args()
    run(**vars(args))
