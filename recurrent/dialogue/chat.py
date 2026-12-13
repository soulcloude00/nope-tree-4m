"""Run a local conversation with the attention-free UTF-8 byte model."""
import argparse
import json
import math
from pathlib import Path

import torch

from ..generate import load
from .memory import Span
from .model import BINARY_MODELS, BinaryLM, load_binary


def prompt(text):
    if not isinstance(text,str) or not text.strip() or any(ord(x)<5 for x in text):
        raise ValueError("Provide a message without reserved control bytes")
    return b"\2"+text.strip().encode()+b"\3"


class Conversation:
    """Advance the recurrent state through role boundaries, user text and model replies."""
    def __init__(self,model,library=None,seed=37):
        from ..inference import Native
        self.net = model.eval()
        if not model.recurrent:
            if library:
                raise ValueError("The native backend needs a recurrent model")
            for block in model.blocks:
                block.mix.cached,block.mix.window = True,256
        self.native = Native(model,library) if library else None
        self.rng = torch.Generator().manual_seed(seed)
        self.reset()

    def reset(self):
        self.state = None

    @torch.inference_mode()
    def feed(self,data):
        for i in range(0,len(data),1024):
            block = data[i:i+1024]
            if self.native:
                zeros = torch.zeros(4,1,len(block),dtype=torch.uint8)
                out,self.state = self.native.segment(block,zeros,self.state,True)
            else:
                x = torch.tensor(list(block)).view(1,-1)
                out,self.state = self.net.segment(x,None,self.state)
        return out[0,-1]

    @torch.inference_mode()
    def reply(self,text,limit=192,temperature=.6):
        if type(limit)!=int or limit<1 or not math.isfinite(temperature) or temperature<0:
            raise ValueError("Use a positive byte limit and a finite nonnegative temperature")
        scores = self.feed((b"\1" if self.state is None else b"")+prompt(text))
        raw = bytearray()
        for _ in range(limit):
            if temperature:
                p = ((scores-scores.max())/temperature).softmax(0)
                byte = int(torch.multinomial(p,1,generator=self.rng))
            else:
                byte = int(scores.argmax())
            if byte<=4:
                break
            raw.append(byte)
            scores = self.feed(bytes([byte]))
        self.feed(b"\4")
        return bytes(raw)



class BinaryConversation:
    """Consume and emit single bits. Only the UTF-8 transport groups them into bytes."""
    def __init__(self,net,seed=37,*,memory=True):
        self.use_memory = memory and hasattr(net,"events")
        self.net = net.eval()
        self.rng = torch.Generator().manual_seed(seed)
        self.bits = [torch.tensor([i]) for i in (0,1)]
        self.reset()

    def reset(self):
        self.state = self.net.start()
        self.fresh = True
        self.needs_frame = False
        self.span = Span() if self.use_memory else None

    def _observe(self,byte):
        if self.span is not None:
            self.span.observe(byte,self.state[-1][0].softmax(0).tolist())

    @torch.inference_mode()
    def feed(self,data):
        for byte in data:
            available = None
            if byte==3 and self.span:
                available = torch.tensor([[self.span.availability()]],dtype=torch.float32)
            for i in reversed(range(8)):
                self.state = self.net.tick(self.bits[(byte>>i)&1],self.state,available)
            self._observe(byte)
            self.needs_frame = False

    @torch.inference_mode()
    def reply(self,text,limit=192,temperature=0.):
        if type(limit)!=int or limit<1 or not math.isfinite(temperature) or temperature<0:
            raise ValueError("Use a positive byte limit and a finite nonnegative temperature")
        self.feed((b"\1" if self.fresh else b"")+prompt(text))
        self.fresh = False
        return self.complete(limit,temperature)

    @torch.inference_mode()
    def complete(self,limit=192,temperature=0.):
        if self.needs_frame:
            raise ValueError("Consume a full input frame after restoring slow state")
        raw = bytearray()
        for _ in range(limit):
            byte = 0
            before = self.state
            for _ in range(8):
                z = self.net.log_odds(self.state)[0]
                if self.span is not None:
                    z = z.new_tensor(self.span.predict(float(z)))
                bit = int(torch.rand((),generator=self.rng)<torch.sigmoid(z/temperature)) if temperature else int(z>0)
                if self.span is not None:
                    self.span.accept(bit)
                byte = 2*byte+bit
                self.state = self.net.tick(self.bits[bit],self.state,closed=bool(self.span and self.span.completed))
            if byte<=4:
                if byte!=4:
                    self.state = before
                    self.feed(b"\4")
                else:
                    self._observe(byte)
                break
            self._observe(byte)
            raw.append(byte)
        else:
            self.feed(b"\4")
        return bytes(raw)

def open_model(checkpoint):
    recipe = json.loads(checkpoint.with_suffix(".json").read_text())
    if recipe.get("task")!="dialog" or recipe.get("memory") is not False:
        raise ValueError("Expected a dialogue checkpoint with phrase memory disabled")
    if recipe["model"] in BINARY_MODELS:
        return load_binary(checkpoint)
    if recipe["model"]=="transformer_tree":
        return load(checkpoint,kind="transformer_tree")
    return load(checkpoint)


def session(model,seed=37):
    return BinaryConversation(model,seed) if isinstance(model,BinaryLM) else Conversation(model,seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/l40/fresh.safetensors"))
    parser.add_argument("--library",type=Path)
    parser.add_argument("--seed",type=int,default=37)
    parser.add_argument("--bytes",type=int,default=192)
    parser.add_argument("--temperature",type=float,default=0.)
    parser.add_argument("--prompt",action="append")
    parser.add_argument("--no-span",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = open_model(args.checkpoint)
    convo = (BinaryConversation(model,args.seed,memory=not args.no_span) if isinstance(model,BinaryLM)
             else Conversation(model,args.library,args.seed))
    def send(message):
        raw = convo.reply(message,args.bytes,args.temperature)
        text = raw.decode(errors="replace")
        print("".join(c for c in text if c.isprintable() or c in "\t\n"),flush=True)
    if args.prompt:
        for question in args.prompt:
            send(question)
    else:
        print("Local byte model. Type /reset for a fresh conversation or /exit to quit.")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if line=="/exit":
                break
            if line=="/reset":
                convo.reset()
            elif line:
                send(line)
