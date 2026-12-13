"""Four-million-byte stress tests of a lexical control with negative queries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import time

from .terms import Terms


def dense(seed, n=4_000_000, *, variant="dense"):
    """All lines assign values. Random identifiers and values share the same alphabet."""
    rng = random.Random(seed)
    pool = set()
    def word():
        while True:
            w = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(5,12)))
            if w not in pool:
                pool.add(w)
                return w

    labels = ("harbor","warehouse","workshop","depot","outpost","terminal")
    forms = ("The {f} for {s} is {v}.", "{v} is listed as the {f} of {s}.",
             "For {s}, the {f} was moved to {v}.", "{s} now uses {v} as its {f}.")
    asks = ("Show the {f} of {s}.", "Where is the {f} for {s}?",
            "Look up {s} and return its {f}.", "{s} has which {f}?")
    if variant == "noisy":
        labels = ("acoustics","costume","lighting","makeup","scenery","props","budget","editing")
        forms = ("{s} assigned {v} to {f}.","{f} on {s} will be handled by {v}.",
                 "On {s}, taking over {f} is {v}.","{v} took over {f} on {s}.")
        asks = ("Who handles {f} on {s}?", "For {s} I need the {f} lead.",
                "Please check {s} and find the person responsible for {f}.",
                "In charge of {f} for {s}?")
    if variant == "insert":
        labels = ("altitude","climate","energy","gravity","pressure","mass","length","volume","speed")
        forms = ("{s} at {f} recorded {v}.","{f} has reading {v} for {s}.",
                 "{v} was filed under {f} by {s}.","At {s} use {v} for {f}.")
        asks = ("Read {f} at {s}.", "What was the {f} reading by {s}?",
                "For {s} please look up {f}.", "Value of {f} for {s}?")
    if variant == "transfer":
        labels = ("maple","oak","ash","birch","cedar","walnut","ebony")
        forms = ("Mark {s} under {f} with {v}.", "{s} keeps {f} at {v}.",
                 "For {f}, link {v} to {s}.", "Reassign {v} to {s} under {f}.")
        asks = ("Please get {s} under {f}.","{s} has what mark for {f}?",
                "Who is linked to {s} for {f}?", "Find {f} at {s}.")
    keys, raw, answers, edits = [], bytearray(), {}, set()
    extra = set()
    while len(raw) < n:
        subject = word()
        for field in rng.sample(labels,3 if variant == "dense" else 4):
            keys.append((subject,field))
            if len(keys)>10 and rng.random()<.3:
                chosen = [keys[rng.randrange(len(keys)-1)],keys[-1]]
            else:
                chosen = [keys[-1]]
            for s,f in chosen:
                v = word()
                sentence = rng.choice(forms).format(s=s,f=f,v=v)
                # A second equally rare word tests whether the method can
                # distinguish the requested value from an unrelated name.
                if variant == "transfer" and rng.random()<.6:
                    extra.add(v.encode())
                    parts = sentence.split()
                    phrase = rng.choice(("relayed via {}", "reference {}", "{} approved", "at {} today"))
                    parts.insert(rng.randrange(len(parts)+1),phrase.format(word()))
                    sentence = " ".join(parts)
                elif variant == "insert" and rng.random()<.5:
                    extra.add(v.encode())
                    parts = sentence.split()
                    parts.insert(rng.randrange(len(parts)+1),"verified by "+word())
                    sentence = " ".join(parts)
                elif variant == "noisy" and rng.random()<.25:
                    extra.add(v.encode())
                    sentence += " Signed by "+word()+"."
                line = (sentence+"\n").encode()
                if len(raw)+len(line)>n:
                    raw.extend(b" "*(n-len(raw)))
                    break
                if (s,f) in answers:
                    edits.add((s,f))
                answers[s,f] = (v.encode(),len(raw))
                raw.extend(line)
            if len(raw)>=n:
                break
    sets = {"unchanged":[],"revised":[],"absent_subject":[],"absent_field":[]}
    old = [k for k in answers if k not in edits]
    changed = [k for k in answers if k in edits]
    for original, subset in (("unchanged",old),("revised",changed)):
        for i,(s,f) in enumerate(rng.sample(subset,96)):
            template = asks[i%len(asks)]
            sets[original].append((template.format(s=s,f=f).encode(),*answers[s,f]))
            sets["absent_subject"].append((template.format(s=word(),f=f).encode(),None,None))
            absent = [a for a in labels if (s,a) not in answers]
            sets["absent_field"].append((template.format(s=s,f=rng.choice(absent)).encode(),None,None))
    if variant != "dense":
        sets["distractor"] = []
        for key in ("unchanged","revised"):
            sets["distractor"].extend(c for c in sets[key] if c[1] in extra)
            sets[key] = [c for c in sets[key] if c[1] not in extra]
    return bytes(raw),sets


def historical(seed):
    from .stream_eval import records
    data,cases = records(seed)
    panels = {"literal":[],"paraphrase":[],"absent_subject":[]}
    for i,(name,writes,a,b) in enumerate(cases):
        at,value = writes[-1]
        panels["literal"].append((a,str(value).encode(),at+1))
        panels["paraphrase"].append((b,str(value).encode(),at+1))
        missing = b.replace(str(name).encode(),str(2000000+i).encode())
        panels["absent_subject"].append((missing,None,None))
    return data,panels


def evaluate(memory, cases, mode):
    digest = sha256()
    correct = abstained = wrong_source = 0
    timings = []
    for q,expected,where in cases:
        t = time.perf_counter()
        hit = memory.read(q,mode=mode)
        timings.append((time.perf_counter()-t)*1000)
        word,at = (None,None) if hit is None else hit
        digest.update((word or b"")+b"\0"+str(at).encode()+b"\n")
        abstained += hit is None
        correct += word == expected and at == where
        wrong_source += word == expected and at != where
    return dict(queries=len(cases),correct=correct,abstained=abstained,wrong_source=wrong_source,
                sha256=digest.hexdigest(),median_ms=round(median(timings),6))


def run():
    seeds = {"historical":[3877,4523,6301],"dense":[25537,25609,25703],"noisy":[30557,30703,30851],
             "insert":[39209,39301,39409],"transfer":[45307,45413,45737]}
    report = dict(env=dict(task="terms",seeds=seeds,bytes=4000000,probes=32),rows=[])
    for name,conditions in seeds.items():
        for seed in conditions:
            data, panels = historical(seed) if name=="historical" else dense(seed,variant=name)
            start = time.perf_counter()
            memory = Terms(data)
            slots = memory.discover()
            seconds = time.perf_counter()-start
            results = {}
            for key,cases in panels.items():
                payload = b"\n".join(q+b"\0"+(expected or b"")+b"\0"+str(at).encode()
                                      for q,expected,at in cases)
                results[key] = dict(inputs=sha256(payload).hexdigest(),
                                    **{k:evaluate(memory,cases,k) for k in ("plain","guard","slots","aligned","shared")})
            report["rows"].append(dict(task=name,seed=seed,sha256=sha256(data).hexdigest(),bytes=len(data),
                                       lines=memory.rows,terms=len(memory.count),slots=len(slots),
                                       postings=sum(map(len,memory.recent.values())),
                                       seconds=round(seconds,6),scores=results))
            print(name,seed,{k:(v["aligned"]["correct"],v["shared"]["correct"]) for k,v in results.items()},flush=True)
            del memory
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",type=Path,required=True)
    opts = parser.parse_args()
    opts.write.write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n")
