"""Score fresh phrasings, corrected premises, comparisons and unrelated dialogue."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .chat import session,open_model
from .generalize import transfer,correct_answer
from .review import CLAIMS
from .train import load_data,score


# These subjects were omitted from the correction curriculum. Broad prior
# training may have included related statements. Predictions are constrained
# to choosing the more likely of Y and N, separate from generating a reply.
ADDITIONAL = (
    ("Venus","a planet","a star"),
    ("Sirius","a star","a planet"),
    ("a dolphin","a mammal","a fish"),
    ("a robin","a bird","a mammal"),
    ("an ant","an insect","an arachnid"),
    ("a scorpion","an arachnid","an insect"),
    ("the Atlantic","an ocean","a continent"),
    ("Africa","a continent","an ocean"),
    ("a sparrow","a bird","a mammal"),
    ("a seal","a mammal","a bird"),
    ("Jupiter","a planet","a star"),
    ("a butterfly","an insect","an arachnid"),
)


def frames():
    for group,claims in (("taught",CLAIMS),("additional",ADDITIONAL)):
        for subject,right,wrong,*_ in claims:
            name = subject.split("|")[0]
            for style,form in (
                ("direct","Is it really true that {s} is {p}?"),
                ("indirect","A classmate says {s} is {p}. Is this accurate?"),
                ("indirect2","I've been reading that {s} is {p}. Does that sound right to you?"),
                ("indirect3","The guidebook says {s} is {p}. Can that be true?"),
                ("indirect4","I just heard {s} is {p}. Would you agree?")):
                yield group,style,[form.format(s=name,p=v.split("|")[0]) for v in (right,wrong)]


@torch.inference_mode()
def rank(net):
    """Compare log P(Y) and log P(N) with a common answer prefix of length zero."""
    from .chat import prompt
    from .model import BinaryLM
    from ..pretrain.sample import leaf_logprob
    items = list(frames())
    texts = [b"\1"+prompt(q) for _,_,pair in items for q in pair]
    result = []
    binary = isinstance(net,BinaryLM)
    if binary:
        table,probes = net.charts()
        table = net.encode(table)
    for start in range(0,len(texts),16):
        rows = texts[start:start+16]
        end = max(map(len,rows))
        x = torch.tensor([list(b.ljust(end,b" ")) for b in rows])
        last = (torch.arange(len(rows)),torch.tensor(list(map(len,rows)))-1)
        if binary:
            hidden,_ = net.through(table[x],x)
            scores = leaf_logprob(net.predict(hidden[last])@probes.T)
        else:
            scores = net.segment(x,None)[0][last].log_softmax(-1)
        result.extend(scores[:,[ord("Y"),ord("N")]].tolist())
    output = {}
    for i,(group,style,_) in enumerate(items):
        row = output.setdefault(group,{}).setdefault(style,[])
        row.append(result[2*i:2*i+2])
    return output


def summarize_ranks(report):
    return {group:{k:sum(a[0]>a[1] and b[1]>b[0] for a,b in pairs) for k,pairs in rows.items()}
            for group,rows in report.items()}


def probes():
    """Taught claims in an unseen frame. No factual-discovery credit."""
    for names,yes,no,explanation in CLAIMS:
        topic = names.split("|")[0]
        questions = [f"A classmate says {topic} is {v.split('|')[0]}. Is this accurate?" for v in (yes,no)]
        yield topic,questions,explanation


def check(path,public):
    torch.set_num_threads(1)
    net = open_model(path)
    chat = session(net)
    def fresh(q,limit=160):
        chat.reset()
        return chat.reply(q,limit,0.).decode(errors="replace")
    result = dict(checkpoint=sha256(path.read_bytes()).hexdigest(),taught=[],comparisons=[])
    for topic,questions,explanation in probes():
        answers = [fresh(q) for q in questions]
        choices = ("Yes. ","No. ")
        result["taught"].append(dict(topic=topic,answers=answers,
              both_polarities=all(a.startswith(b) for a,b in zip(answers,choices,strict=True)),
              both_exact=answers==[prefix+explanation for prefix in choices]))
    for kind,qs,(prefix,targets) in transfer():
        if kind!="comparison":
            continue
        answers = [fresh(q,64) for q in qs]
        correct = [correct_answer(kind,q,prefix,v,a) for q,v,a in zip(qs,targets,answers,strict=True)]
        result["comparisons"].append(dict(answers=answers,correct=correct))
    result["rank"] = rank(net)
    result["daily"] = score(net,load_data(public,"test0","cpu"),complete=True)
    result["public"] = score(net,load_data(public,"test1","cpu"))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("models",type=Path,nargs="+")
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for path in args.models:
        report = check(path,args.public)
        print(path.stem,sum(r["both_polarities"] for r in report["taught"]),
              sum(r["both_exact"] for r in report["taught"]),
              sum(all(r["correct"]) for r in report["comparisons"]),
              report["daily"]["answer_bpb"],report["public"]["answer_bpb"],flush=True)
        (args.output/(path.stem+".json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
