"""Synthetic counterfactual pairs. The trainer receives no question parser at inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from .concepts import lesson


PEOPLE = "Sia Jim Tom Chen Leon Tomas Vera John Zoya Karl Kate Dan Ava Ben Sam Noah Mara Sofia Henry Zack Willa Jack Mia Tess Omar Adil Jules Amy Anya Tara Ray Mae Elin Hallie".split()
COLORS = "red blue green yellow pink brown gold gray white black purple orange plum teal violet cyan lime grey".split()
PLACES = "office kitchen pool gym hall yard shed barn shop cave park porch school lab attic garden library lobby bedroom cellar garage store bank".split()
TOOLS = "cup ball pen brush fork map coin key ring toy phone card letter book hat bell gift apple spoon bottle pencil kite".split()


def surface(q,rng):
    if rng.random()<.2:
        q = q.lower()
    return rng.choice(("","","","","Hi, ","Hey, ","So, ",""))+q+rng.choice(("?","?","?",""," please?"))


def facts(rng):
    pick = rng.choice
    kind = rng.random()
    if kind<.20:
        # Hold out all 100 ordered pairs in [10,19]^2 and one phrasing family.
        a,b = rng.choices(range(10),k=2)
        if rng.random()<.52:
            a,b = rng.choices(range(100),k=2)
        if 10<=a<20 and 10<=b<20:
            a += 20
        u,v = b,(b+1)%10 if b<10 else b+1
        if 10<=a<20 and 10<=v<20:
            v += 20
        pattern = pick(("What is {a} + {b}","What is {a} + {b}","What is {a} + {b}",
                        "Calculate {a}+{b}","Add {a} and {b}","How much is {a} plus {b}",
                        "Add {a} to {b}","What's {a} + {b}","{a}+{b}","What do {a} and {b} total",
                        "If I add {a} and {b} what is the sum","What do you get if you add {a} to {b}",
                        "Find the sum of {a} and {b}","How much is {a} and {b} together"))
        exact = rng.random()<.82
        for k in (u,v):
            answer = f"{a} + {k} = " if exact else "The answer is "
            yield "addition",surface(pattern.format(a=a,b=k),rng),answer,str(a+k),"."
    elif kind<.39:
        a,b = rng.sample(PEOPLE,2)
        obj = pick(["bag","bag","bag","cap","shirt","book","coat","hat","car","cup","ball","pen"])
        x,y = rng.sample(sorted(set(COLORS)),2)
        verb = pick(("has","has","owns","carries","bought","has"))
        stem = f"{a} {verb} a {x} {obj}. {b} {verb} a {y} {obj}. "
        query = pick(("What color is {who}'s {obj}","What color is {who}'s {obj}",
                      "Which color does {who} have","Tell me the color of {who}'s {obj}",
                      "What is the color of the {obj} that {who} has","Which color is {who}'s {obj}"))
        for person,color in ((a,x),(b,y)):
            yield "attribute",surface(stem+query.format(who=person,obj=obj),rng),f"The {obj} is ",color,"."
    elif kind<.55:
        a,b,c = rng.sample(PEOPLE,3)
        feature,opposite,ask = pick([("taller","shorter","tallest")]*4+
             [("shorter","taller","shortest"),("older","younger","oldest"),
              ("younger","older","youngest"),("faster","slower","fastest")])
        swap = rng.random()<.27
        query = pick((f"Who is {ask}",f"Who is the {ask}",f"Which person is {ask}",
                      f"Which of them is the {ask}",f"Who is {ask}"))
        for adj,name in ((feature,a),(opposite,c)):
            clauses = [f"{a} is {adj} than {b}. ",f"{b} is {adj} than {c}. "]
            yield "comparison",surface("".join(clauses[::-1] if swap else clauses)+query,rng),f"The {ask} is ",name,"."
    elif kind<.74:
        obj = pick(TOOLS)
        box = pick(("box","box","box","box","bag","basket","case"))
        x,y = rng.sample(sorted(set(COLORS)),2)
        a,b = rng.sample(PLACES,2)
        query = pick((f"Where is the {obj}",f"Where is the {obj}",f"Where can I find the {obj}",
                      f"Which room has the {obj}",f"Tell me where the {obj} is"))
        where = pick(("is in","is inside","is inside","is in","lies in","is kept in"))
        places = f"The {x} {box} is in the {a}. The {y} {box} is in the {b}. "
        first = rng.random()<.67
        for color,room in ((x,a),(y,b)):
            intro = f"The {obj} {where} the {color} {box}. "
            yield "two_hop",surface((intro+places if first else places+intro)+query,rng),f"The {obj} is in the ",room,"."
    elif kind<.89:
        obj = pick(("pens","pens","pens","apples","balls","books","coins","beads","hats","cups"))
        k,a = rng.randint(1,9),rng.randint(1,9)
        b = pick(tuple(n for n in range(1,10) if n!=a))
        r = rng.randint(1,min(9,k+min(a,b)))
        pat = pick(("I have {k} {obj}. I get {n} more {obj}. Then I give away {r}. How many {obj} do I have left",
                    "I have {k} {obj}. I find {n} more. I give {r} away. How many are left",
                    "I had {k} {obj} and I got {n} more. After that I gave away {r}. How many do I have now",
                    "I start with {k} {obj}. I get {n} more {obj}. Then I give away {r}. How many {obj} are left"))
        for n in (a,b):
            q = pat.format(k=k,obj=obj,n=n,r=r)
            yield "two_step",surface(q,rng),"I have ",str(k+n-r),"."
    else:
        for _ in range(2):
            q,reply = lesson(rng)
            yield "discussion",q,"",reply,""


def pack(item):
    kind,q,prefix,value,suffix = item
    start = b"\1\2"+q.encode()+b"\3"
    before,target,after = prefix.encode(),value.encode(),suffix.encode()+b"\4"
    tag = 1 if kind=="discussion" else (10 if kind in ("addition","two_step") else 5)
    weight = bytes(len(start))+bytes([1])*len(before)+bytes([tag])*len(target)+bytes([1])*len(after)
    return start+before+target+after,weight


def canonical(q):
    words = " ".join(q.casefold().strip(" .!?").split()).removesuffix(" please")
    return re.sub(r"^(?:hi|hey|so), ","",words)


def prepare(path,count=120000,seed=953):
    rng = Random(seed)
    stats = Counter()
    path.mkdir(parents=True,exist_ok=True)
    # Exclude exact matched-pair prompts, including normalized punctuation.
    from .reasoning import cases
    exclude = {canonical(q) for _,qs,_ in cases() for q in qs}
    text,weights = bytearray(),bytearray()
    # For pairs with identical answer scaffolding, supervise the first
    # byte that distinguishes the alternatives. Store only causal offsets.
    choices = bytearray()
    while sum(stats.values())<count*2:
        pair = list(facts(rng))
        if any(canonical(row[1]) in exclude for row in pair):
            continue
        (kind,q1,p1,t1,s1),(_,q2,p2,t2,s2) = pair
        if kind!="discussion" and p1==p2:
            left,right = (t1+s1).encode(),(t2+s2).encode()
            i = next(j for j,(a,b) in enumerate(zip(left,right)) if a!=b)
            positions = [2+len((q+p1).encode())+i for q in (q1,q2)]
            choices.extend((*positions,8-(left[i]^right[i]).bit_length(),1))
        else:
            choices.extend((0,0,0,0))
        for row in pair:
            x,w = pack(row)
            if len(x)!=len(w) or len(x)>257:
                raise ValueError("Invalid curriculum row")
            stats[row[0]]+=1
            text.extend(x)
            weights.extend(w)
    info = dict(seed=seed,counts=dict(stats),bytes=len(text),text=sha256(text).hexdigest(),
                weight=sha256(weights).hexdigest(),paired=sha256(choices).hexdigest(),
                valid_pairs=sum(choices[3::4]))
    (path/"course.pairs").write_bytes(choices)
    (path/"course.bin").write_bytes(text)
    (path/"course.weights").write_bytes(weights)
    (path/"course.json").write_text(json.dumps(info,indent=2)+"\n")
    return info


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    print(prepare(args.output))
