"""Generate supervised memory exercises. Used only by the training data pipeline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import string

from .exercises import PAIRS,TOPICS
from .probe import CODES,NAMES


# A second set of values is reserved for unseen phrasing, updates and mixed fields.
RESERVED = ("Elowen","Arielle","Cyril","Tenzin","Mandel","Bianca","Esther","Aster","Jules","Nadine","Fleur",
            "Keiran","Priya","Quinn","Gemma","Yael","Mabel","Simran","Navin","Felix","Zelda","Grace","Ines","Cora")
RESERVED_CODES = ("ZX94","039165","PTY-11","22B7","017900","R601","31109","KX-91","40JP","844279","QG98","45L9")
EXCLUDED = frozenset(x.lower() for x in (*NAMES,*CODES,*RESERVED,*RESERVED_CODES))
LETTERS = string.ascii_lowercase
NAME_PARTS = ("an","el","ar","ia","la","rin","en","al","ev","jo","ro","ni","va","ish","or","l","ee",
              "da","on","in","mi","ka","ana","aj","ki","ma","na","ke","il","sa","te","un","ri","di","ti",
              "len","ni","ja","al","io","ke","per","ryn","ic","ey","ell","ri","yen","am","il","yen","or")
OPENERS = {
    1:("My name is ","I'm ","People call me ","You can call me ","Please call me ","By the way, my name is ",
       "I go by ","I am ","The name is ","I'm called ","Everyone calls me ","My friends call me ","Call me ",
       "Nice to meet you, I'm ","Let me introduce myself. I'm ","My name's ","I want you to call me ",
       "Actually, my name is ","I'd like you to call me ","Please remember my name is ","My nickname is "),
    2:("Remember the code ","My code is ","The number is ","I have a code: ","Please remember ",
       "The passcode is ","Can you remember this number: ","Code: ","Note this ID: ","The code is ",
       "The reference number is ","Remember this code for later: ","My number is ","The new code is "),
    3:("Repeat ","Say ","Copy ","Could you repeat ","Echo ","Repeat after me: ","Say this word: ",
       "Please say ","Repeat the word ","Please echo ","Copy this exactly: ","Can you repeat this: "),
}
ASK = {
    1:("What's my name","What is my name","How did I introduce myself","What do you call me",
       "Tell me my name","What name did I give you","What do my friends call me","What should you call me",
       "Please remind me of my name","What was I called","Say my name","What was my name",
       "Do you remember what I said my name was","Do you recall my name","Who am I","What am I called",
       "Can you tell me what my name is","What did I say you should call me","Do you know my name",
       "Have you remembered my name","Do you remember what to call me","How am I called",
       "What's the name I gave you","Could you tell me my name again","Which name did I tell you",
       "Did I tell you my name","What was the name I used","What did you call me earlier"),
    2:("What was the code","My code","What number did I give you","Tell me the number",
       "Repeat my code","What's my code","Do you remember my code","What's the number",
       "Please remind me of the code","Read back the code","Tell me what the code was",
       "What is my number","Which code did I tell you","Do you know the code","What was my reference number",
       "Which number did I ask you to remember","What is the code","Repeat the ID"),
}
MISSING = {1:"I don't know your name yet. What should I call you?",
           2:"I don't have a code yet. What should I remember?"}


def tagged(turns,*,trace=False):
    """Labels align to the observed frame. A read begins on the following bit."""
    raw,mask,events = bytearray(b"\1"),bytearray(b"\0"),bytearray(b"\0")
    ends = bytearray(b"\0")
    for q,a,write,read in turns:
        q,a = q.encode(),a.encode()
        if not q or not a or min(q+a)<5:
            raise ValueError("Invalid turn")
        user = len(raw)+1
        answer = user+len(q)+1
        raw.extend(b"\2"+q+b"\3"+a+b"\4")
        mask.extend(bytes(len(q)+2)+b"\1"*(len(a)+1))
        events.extend(bytes(len(raw)-len(events)))
        ends.extend(bytes(len(raw)-len(ends)))
        if write:
            slot,value = write
            value = value.encode()
            i = user+q.rindex(value)
            events[i] = slot
            if i+len(value)<answer-1:
                events[i+len(value)] = 4
        if read:
            slot,value = read
            offset = answer+a.rindex(value.encode())
            events[offset-1] = slot+4
            ends[offset+len(value.encode())-1] = 1
    result = bytes(raw),bytes(mask),bytes(events)
    return result+(bytes(ends),) if trace else result


def lessons(n=160000,seed=550,*,trace=False):
    rng = Random(seed)
    pick = rng.choice

    def value(slot):
        while True:
            if slot==1:
                if rng.random()<.48:
                    s = "".join(pick(LETTERS) for _ in range(rng.randint(2,11)))
                else:
                    s = "".join(pick(NAME_PARTS) for _ in range(pick((2,2,3,3,4))))
                s = s.capitalize()
                if rng.random()<.08 and len(s)>=4:
                    s = s[:2]+pick(("-","'"))+s[2:].capitalize()
                if rng.random()<.08:
                    s = s.lower()
            elif slot==2:
                digits = pick((string.digits,string.digits,string.digits,string.ascii_uppercase+string.digits))
                s = "".join(pick(digits) for _ in range(pick((3,4,4,4,5,6,7,8,9))))
                if rng.random()<.16:
                    s = s[:2]+"-"+s[2:]
            else:
                s = "".join(pick(string.ascii_letters+string.digits) for _ in range(rng.randint(2,15)))
            if s.lower() not in EXCLUDED:
                return s

    def style(q):
        return pick(("","","","","","Hey, ","Hi! ","Hi, ","Okay, ","So, "))+pick((q,q,q.lower()))
    def ask(slot):
        return style(pick(ASK[slot]))+pick(("?","?","?",""," please"," again?"))
    def phase(slot,v):
        intro = style(pick(OPENERS[slot]))
        q = intro+v+pick((".",".","","!","","","?"))
        if slot==1:
            a = pick((f"Hi {v}! How are you?",f"Nice to meet you, {v}!",f"Hello {v}! What's on your mind?",
                      f"Good to meet you, {v}.",f"Hi {v}!"))
        elif slot==2:
            a = pick(("I'll try to remember.","Got it.","I'll keep that in mind."))
        else:
            a = v
        return q,a,(slot,v),None if slot==2 else (slot,v)
    def get(slot,values):
        if slot not in values:
            return ask(slot),MISSING[slot],None,None
        v = values[slot]
        text = f"Your name is {v}." if slot==1 else f"The code is {v}."
        return ask(slot),text,None,(slot,v)
    def neutral():
        i = pick((0,2,4,6,8,12,14,18,20,22,24,26))
        return style(pick(PAIRS[i].split("|"))),pick(PAIRS[i+1].split("|")),None,None
    def topic():
        key,a = pick(TOPICS).split("|")
        q = (pick(("I want to try ","Do you have any advice for ","I'd love to learn ","Help me start ",
                   "I'm new to ","I'd like to improve my ","Are there any tips for ","I need help with ",
                   "I just started ","I have a question about ","Could you teach me a little about "))+key+
             pick((" as a beginner."," when I'm at home."," today!"," and I'm a beginner.","!","."))+
             pick((" How can I start?"," Do you have any tips?"," What should I try first?","",
                   " Can you suggest something?"," Any advice?"," How should I get started?"," Where can I start?")))
        return style(q),a,None,None

    for _ in range(n):
        kind = rng.random()
        turns = []
        if rng.random()<.17:
            turns.append(neutral())
        slots = {}
        if kind<.11:
            turns.append(get(pick((1,2)),slots))
        elif kind<.22:
            turns.append(phase(3,value(3)))
        elif kind<.37:
            turns.append(topic())
        else:
            first = pick((1,1,1,2,2))
            slots[first] = value(first)
            turns.append(phase(first,slots[first]))
            if rng.random()<.3:
                other = pick((first,3-first,3-first))
                slots[other] = value(other)
                turns.append(phase(other,slots[other]))
            if rng.random()<.23:
                turns.append(neutral())
            slot = pick((first,first,first,3-first))
            turns.append(get(slot,slots))
            if len(slots)==2 and rng.random()<.5:
                turns.append(get(3-slot,slots))
        if rng.random()<.12:
            turns.append(("Thanks!",pick(("You're welcome!","Glad I could help!")),None,None))
        yield tagged(turns,trace=trace)


def prepare(path,n=160000):
    path.mkdir(parents=True,exist_ok=True)
    with (path/"lessons.bin").open("wb") as raw,(path/"lessons.mask").open("wb") as mask,\
         (path/"lessons.events").open("wb") as events,(path/"lessons.ends").open("wb") as ends:
        for x,w,y,end in lessons(n,trace=True):
            raw.write(x)
            mask.write(w)
            events.write(y)
            ends.write(end)
    stats = {}
    for suffix in ("bin","mask","events","ends"):
        block = (path/f"lessons.{suffix}").read_bytes()
        stats[suffix] = dict(length=len(block),sha256=sha256(block).hexdigest())
    (path/"lessons.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    args = cli.parse_args()
    prepare(args.path)
