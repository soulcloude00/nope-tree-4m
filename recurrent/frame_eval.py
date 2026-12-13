"""Score online alignment with held-out words, reordered questions and a violated prior."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from .frames import Frames, consensus, match_triple, supported, verified_change, witnesses
from .generate import load
from .roles import ALTERNATES, FIELDS, FRESH, NUMBER, Reader, index_records, normalize, panel, predict, tune
from .transfer import DISTANT, WORD, Transfer, datasets, paired

# New words and wording. Each triple belongs to its own independent history.
UNSEEN = (("roster","delivery","authorization"),("catalog","postage","permit"),
          ("roll","freight","entrance"))
FORMS = ("Please retrieve the {f} digits tied to station {s}.",
         "Under {f}, how is station {s} numbered?",
         "Station {s} needs confirmation of its {f} reference.",
         "Would you find station {s} on the {f} list?")
NEGATIVE = ("registration","enrollment","admission")
# Frozen after inspecting the other panels. Eight varying lead-ins make
# individual word positions rare and supply irrelevant substitutions.
VARIED = (("register","despatch","admittance"), ("inventory","transport","privilege"),
          ("ledger","sending","approval"))
LEADS = ("Hi", "Excuse me", "Quick check", "Before we finish", "One detail",
         "Hello", "Another request", "Good morning")
REQUESTS = ("what is the station {s} identifier under {f}?",
            "read back the {f} reference assigned to station {s}.",
            "for {f} at station {s}, what number should I enter?",
            "can you find station {s} in the {f} column?")


def additional(duplicate, *, varied=False):
    """Every station gets every field in every form. The negative maps two names to the same field."""
    histories = []
    seeds = (78857,78901,78919) if varied else (67511,67523,67531)
    for seed,words in zip(seeds,VARIED if varied else UNSEEN,strict=True):
        _,logs,queries = panel(seed, forms=FRESH)
        values = {}
        for q,answer in queries:
            slot, = (i for i,w in enumerate(FIELDS) if w.encode() in WORD.findall(normalize(q)))
            values[NUMBER.search(q)[0].decode(),slot] = answer
        terms = NEGATIVE if duplicate else words
        slots = (0,0,2) if duplicate else (0,1,2)
        templates = REQUESTS if varied else FORMS
        pairs = [(form.format(s=station,f=term).encode(),values[station,idx])
                 for station in sorted({s for s,_ in values}) for form in templates
                 for term,idx in zip(terms,slots,strict=True)]
        random.Random(seed+101).shuffle(pairs)
        if varied:
            rng = random.Random(seed+317)
            pairs = [(rng.choice(LEADS).encode()+b", "+q,a) for q,a in pairs]
        histories.append((logs,pairs))
    return histories


def cases():
    for key,histories in datasets():
        vocab = dict(known=(FIELDS,),renamed=(ALTERNATES,),new_phrasing=(ALTERNATES,),
                     different_initials=DISTANT)[key]
        yield key,histories,[vocab]*3
    yield "unseen",additional(False),[(words,) for words in UNSEEN]
    yield "duplicate",additional(True),[(NEGATIVE,)]*3
    yield "varied",additional(False,varied=True),[(words,) for words in VARIED]


def decisions(lines, model, spelling):
    """Commit choices before reading any answers. Reset all frames at each new history."""
    tracker = Frames(model)
    outputs = {"slot":[],"assignment":[],"letters":[],"consensus":[]}
    cache,linked = {},{}
    outputs.update(linked=[],linked_letters=[],linked_byte=[])
    for line in lines:
        group = tracker.observe(line)
        if group not in cache:
            cache[group] = dict(slot=match_triple(model,group,assign=False),
                                assignment=match_triple(model,group),
                                letters=match_triple(spelling,group),
                                consensus=consensus(model,spelling,group))
        for key,item in cache[group].items():
            outputs[key].append(item)
        expanded = tracker.connected()
        if expanded not in linked:
            linked[expanded] = dict(linked=supported(model,spelling,expanded),
                                    linked_letters=supported(spelling,spelling,expanded),
                                    linked_byte=supported(model,model,expanded))
        for key,item in linked[expanded].items():
            outputs[key].append(item)
    return outputs


def resolve(reader,logs,lines,choices,latest):
    """Compute baseline and possible reads. No gold code ever enters the reader."""
    memory = index_records(reader,logs)
    baseline = reader(lines)
    keys = [NUMBER.search(q)[0] for q in lines]
    def verify(selected):
        return [verified_change(key,pick,memory,latest) for key,pick in zip(keys,selected,strict=True)]
    methods = {k:verify(v) if k.startswith("linked") else v for k,v in choices.items()}
    methods["verified"] = verify(choices["consensus"])
    predictions = {name:[memory.get((key,(c or b)[0])) for key,c,b in zip(keys,picks,baseline,strict=True)]
                   for name,picks in methods.items()}
    return predictions,methods


def evaluate(path):
    torch.set_num_threads(1)
    recipe = json.loads(path.with_suffix(".json").read_text())
    model = Transfer(None,Reader(load(path)).model)
    letters = Transfer(None,None)
    seeds = [37,101,149]
    readers = [tune(load(path),seed) for seed in seeds]
    env = dict(task="frames",seeds=seeds,checkpoint=recipe["sha256"],torch=str(torch.__version__),
               readers=[info for _,info in readers],capacity=256,orders=[None,731,997,1597],panels={})
    results = []
    for name,histories,labels in cases():
        payload = b"\n".join(s for logs,pairs in histories for s in logs+[q+b"\0"+a for q,a in pairs])
        env["panels"][name] = dict(sha256=sha256(payload).hexdigest(),
                                   questions=sum(len(p) for _,p in histories))
        for ordering in env["orders"]:
            guess,annotation,truth = {},{},[]
            digest = sha256()
            for i,((logs,original),vocab) in enumerate(zip(histories,labels,strict=True)):
                pairs = original.copy()
                if ordering is not None:
                    random.Random(ordering+31*i).shuffle(pairs)
                lines = [q for q,_ in pairs]
                digest.update(b"\n".join(lines))
                picks = decisions(lines,model,letters)
                latest = witnesses(logs,model.names)
                predictions = [resolve(reader,logs,lines,picks,latest) for reader,_ in readers]
                refs = [predict(reader,logs,[(q,None) for q in lines]) for reader,_ in readers]
                truth.extend(a for _,a in pairs)
                targets = {word.encode():idx for group in vocab for idx,word in
                           zip((0,0,2) if name=="duplicate" else (0,1,2),group,strict=True)}
                for seed,ref,(answers,methods) in zip(seeds,refs,predictions,strict=True):
                    for k,q in enumerate(lines):
                        word, = [w for w in WORD.findall(normalize(q)) if w in targets]
                        for tag,seq in methods.items():
                            evidence = (seq[k] is not None,seq[k]==(targets[word],word))
                            annotation.setdefault((seed,tag),[]).append(evidence)
                    buckets = guess.setdefault(seed,{})
                    for tag,items in dict(base=ref,**answers).items():
                        buckets.setdefault(tag,[]).extend(items)
            scores = {}
            for seed,outputs in guess.items():
                metrics = {}
                for tag,seq in outputs.items():
                    row = paired(truth,outputs["base"],seq)
                    if tag!="base":
                        evidence = annotation[seed,tag]
                        row.update(active=sum(a for a,_ in evidence),identified=sum(b for _,b in evidence),
                                   strict=sum(p==y and ok for p,y,(_,ok) in zip(seq,truth,evidence,strict=True)))
                    metrics[tag] = row
                scores[str(seed)] = metrics
            results.append(dict(panel=name,order=ordering,sha256=digest.hexdigest(),scores=scores))
            print(name,ordering,{k:sum(v[k]["correct"] for v in scores.values()) for k in metrics},flush=True)
    return dict(env=env,rows=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/wiki37.safetensors"))
    cli.add_argument("--write",type=Path,required=True)
    args = cli.parse_args()
    report = evaluate(args.checkpoint)
    args.write.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
