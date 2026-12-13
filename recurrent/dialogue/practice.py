"""Alternate positive reads with nearby questions that should leave the slots alone."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import string

from .broaden import examples
from .concepts import lesson
from .lessons import ASK,OPENERS,tagged


def practice(count=20000,seed=911):
    rng = Random(seed)
    pick = rng.choice
    for _ in range(count):
        name = "".join(pick(string.ascii_lowercase) for _ in range(rng.randint(3,9))).capitalize()
        code = "".join(pick(string.ascii_uppercase+string.digits) for _ in range(rng.randint(4,10)))
        n = (pick(OPENERS[1])+name+".","Hi "+name+"!",(1,name),(1,name))
        c = (pick(OPENERS[2])+code+".","I'll keep that in mind.",(2,code),None)
        slots = pick(((1,2),(2,1),(1,2),(1,),(2,)))
        turns = [{1:n,2:c}[key] for key in slots]
        field = pick(slots)
        q = {1:("Which name did you hear","Do you remember my first name","Tell me how you should address me",
                "Will you say the name I shared","What name did I mention","Say the name I told you before",
                "Could you remind me what my name is","Which name is mine","How did I say my name"),
             2:("What was my earlier code","Please tell me the code I mentioned","Can you recall my code",
                "Say my code again","Which code did I mention","Please repeat the number I told you",
                "What code was that","Could you remind me of my code","What is the code I shared with you")}
        value = {1:name,2:code}[field]
        right = (pick(ASK[field]+q[field])+"?",("Your name is " if field==1 else "The code is ")+value+".",
                 None,(field,value))
        distractor = pick((
            ("Can you help me write code?","I can try. What are you trying to build?"),
            ("How do I start coding?","Try writing a tiny program in Python that prints a greeting."),
            ("Where can I learn to write code?","Try Python. Start with a small program that adds two numbers."),
            ("What is a dress code?","A dress code is a set of guidelines for what people wear."),
            ("Explain a code of conduct.","A code of conduct describes how people should behave."),
            ("Can you write Python code?","I can try a small example. What should the program do?"),
            ("How do you write computer programs?","Start by deciding what the program should do. Then write and test one step at a time."),
            ("What is the name of a good pet?","How about Maple or Pepper?"),
            ("Name a color.","Blue."),
            ("What is your own name?","You can call me Bit."),
            ("What can I name a new puppy?","How about Pepper?"),
        )) if rng.random()<.63 else lesson(rng)
        off = (*distractor,None,None)
        turns.extend(pick(([off,right],[right,off],[off],[right])))
        yield tagged(turns,trace=True)


def prepare(path):
    path.mkdir(parents=True,exist_ok=True)
    buffers = {name:bytearray() for name in ("bin","mask","events","ends")}
    more = iter(practice())
    for i,regular in enumerate(examples()):
        for fields in ((regular,next(more)) if i%3==0 else (regular,)):
            for buf,part in zip(buffers.values(),fields,strict=True):
                buf.extend(part)
    info = {}
    for key,buf in buffers.items():
        (path/("lessons."+key)).write_bytes(buf)
        info[key] = dict(bytes=len(buf),sha256=sha256(buf).hexdigest())
    (path/"lessons.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    import sys
    prepare(Path(sys.argv[1]))
