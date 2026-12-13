"""Follow-up curriculum after inspecting the stress tests. Values are generated from a seed."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import string

from .lessons import ASK,EXCLUDED,MISSING,NAME_PARTS,OPENERS,lessons,tagged


def examples(count=60000,seed=641):
    rng = Random(seed)
    pick = rng.choice
    def part():
        while True:
            value = "".join(pick(NAME_PARTS) for _ in range(pick((2,2,3,4))))
            if rng.random()<.44:
                i = rng.randrange(len(value))
                value = value[:i]+pick("éäôüøíëåñçšžïã")+value[i+1:]
            if value.casefold() not in EXCLUDED:
                return value.capitalize()
    base = iter(lessons(count,seed+1,trace=True))
    for i in range(count):
        if i%4==0:
            yield next(base)
            continue
        if i%7==0:
            value = "".join(pick(string.ascii_uppercase+string.digits) for _ in range(rng.randint(10,32)))
            yield tagged([(pick(OPENERS[3])+value+pick((".","","!")),value,(3,value),(3,value))],trace=True)
            continue
        name = part()+(" "+part() if rng.random()<.55 else "")
        intro = pick(OPENERS[1]+("I answer to ","My full name is ","My friends know me as ",
                               "For future reference, I answer to ","Around here I'm known as "))
        show = (intro+name+pick((".","","!")),pick(("Hello ","Hi ","Nice to meet you, "))+name+"!",(1,name),(1,name))
        q = pick(ASK[1])+"?"
        recall = (q,"Your name is "+name+".",None,(1,name))
        task = pick(("working","going home","curious","learning","not sure","out of time","okay","tired",
                     "happy","lost","busy","sorry","late","hungry","a student","interested in music",
                     "bored","a programmer","a bit nervous","trying to learn","in London","waiting","good",
                     "ready to begin","still here","new here","having a rough day","confused","studying math"))
        aside = pick(("I'm ","I am "))+task
        if rng.random()<.2:
            aside = pick(("Call me ","Please call me "))+pick(("when you can","in a minute","back","tomorrow","soon"))
        turn = (aside+pick((".","!","")),pick(("Tell me more.","What's on your mind?","How can I help?")),None,None)
        turns = pick(([show,recall],[show,turn,recall],[turn,(q,MISSING[1],None,None)]))
        yield tagged(turns,trace=True)


def prepare(path,count=60000):
    path.mkdir(exist_ok=False,parents=True)
    data = {name:bytearray() for name in ("bin","mask","events","ends")}
    for parts in examples(count):
        for dest,piece in zip(data.values(),parts,strict=True):
            dest.extend(piece)
    stats = {}
    for key,b in data.items():
        (path/("lessons."+key)).write_bytes(b)
        stats[key] = dict(length=len(b),sha256=sha256(b).hexdigest())
    (path/"lessons.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    import sys
    prepare(Path(sys.argv[1]))
