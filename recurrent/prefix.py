"""Save enough state to reopen a history for independent marked cursor questions."""
import ctypes
from hashlib import sha256
import os
from pathlib import Path

import torch
from safetensors.torch import load, save

from .stream import Stream


def _tensor_bytes(tensor):
    return memoryview(tensor.detach().numpy()).cast("B")


def _tracking(cursor):
    values = torch.empty((24,10),dtype=torch.float64,device="cpu")
    encode = cursor._lib.continuation_tracking
    encode.argtypes = (ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t)
    encode.restype = ctypes.c_int
    if not encode(cursor._handle,values.data_ptr(),values.numel()):
        raise ValueError("Save only a complete, unwrapped history outside a question")
    return values


def _index(stream, data, banks):
    memory,cursor = stream.memory,stream.continuation
    build = memory._lib.reader_index
    recover = cursor._lib.continuation_index
    ptr,size = ctypes.c_void_p,ctypes.c_size_t
    build.argtypes = (ptr,ctypes.c_char_p,size)
    recover.argtypes = build.argtypes+(ptr,size)
    build.restype = recover.restype = ctypes.c_int
    if (banks.shape!=(24,10) or banks.dtype!=torch.float64 or banks.device.type!="cpu" or
            not banks.is_contiguous() or
            not recover(cursor._handle,data,len(data),banks.data_ptr(),banks.numel()) or
            not build(memory._handle,data,len(data))):
        raise ValueError("Invalid saved cursor calibration or history")
    memory.end = cursor.end = len(data)


class CursorPrefix:
    """Freeze one nonempty byte history and ask exclusive, independent greedy questions.

    Use the same frozen FP32 model, native build, platform and thread settings
    throughout. A saved state is private derived data. Retain the original
    history separately. The digest detects accidental corruption only.

    With neural_tail=k, build the literal indexes for all bytes but start the
    neural and calibration state from scratch k bytes before the end. This
    can change predictions and can never be saved as a full replay.
    """

    def __init__(self, model, library, data, *, saved=None, horizon=4_000_000, window=2048,
                 neural_tail=None):
        if not isinstance(data,bytes) or type(horizon) is not int or not 0<len(data)<=horizon:
            raise ValueError("Expected a nonempty byte history fitting in the horizon")
        if neural_tail is not None and (saved is not None or type(neural_tail) is not int or neural_tail<0):
            raise ValueError("A neural tail requires a fresh history and a nonnegative byte budget")
        self.skipped = 0 if neural_tail is None else max(0,len(data)-neural_tail)
        stream = self._stream = Stream(model,library=library,window=window,horizon=horizon,
                                       native=True,continuation="cursor")
        if not all(hasattr(stream.engine.lib,symbol) for symbol in (
                "reader_index","continuation_tracking","continuation_index","continuation_prompt_v2")):
            raise ValueError("Rebuild the native library for saved cursor histories")
        engine = stream.engine
        checksum = sha256(b"cursor-v1")
        checksum.update(repr((horizon,window,len(data),engine.width,engine.layers,engine.mode,
                              str(torch.__version__))).encode())
        checksum.update(sha256(Path(library).read_bytes()).digest())
        checksum.update(sha256(data).digest())
        for weight in engine.weights:
            checksum.update(_tensor_bytes(weight))
        self._identity = checksum.digest()
        self.bytes = len(data)
        self.index_bytes = stream.memory.storage + stream.continuation.storage
        if saved is None:
            if self.skipped:
                _index(stream,data[:self.skipped],_tracking(stream.continuation))
            for pos in range(self.skipped,len(data),2048):
                stream.feed(data[pos:pos+2048])
        else:
            self._restore(data,Path(saved))

    def _digest(self,state,banks):
        handle = sha256(self._identity)
        for t in (state,banks):
            if not torch.isfinite(t).all():
                raise ValueError("Nonfinite saved state")
            handle.update(_tensor_bytes(t))
        return torch.tensor(list(handle.digest()),dtype=torch.uint8,device="cpu")

    def _restore(self,data,path):
        dims = self._stream.engine.state_shape
        # Reject an oversized file before allocating or parsing its tensors.
        bound = 4*dims[0]*dims[1]+24*10*8+4096
        with path.open("rb") as f:
            raw = f.read(bound+1)
        if not 8<=len(raw)<=bound:
            raise ValueError("Unexpected saved state size")
        try:
            tensors = load(raw)
        except Exception as exc:
            raise ValueError("Invalid saved state") from exc
        if set(tensors)!={"state","banks","digest"}:
            raise ValueError("Unexpected saved state fields")
        state,banks,stored = (tensors[k] for k in ("state","banks","digest"))
        if (state.dtype!=torch.float32 or state.shape!=dims or banks.dtype!=torch.float64 or
                banks.shape!=(24,10) or stored.dtype!=torch.uint8 or stored.shape!=(32,) or
                not torch.equal(self._digest(state,banks),stored)):
            raise ValueError("Saved state does not match the history, weights, build or settings")
        _index(self._stream,data,banks)
        self._stream.states = state

    def save(self,path):
        """Create a private file exclusively. No text, model weights or index is serialized."""
        if self.skipped:
            raise ValueError("A partial replay cannot be saved as an exact history")
        state = self._stream.states
        banks = _tracking(self._stream.continuation)
        payload = save(dict(state=state,banks=banks,digest=self._digest(state,banks)))
        with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as out:
            out.write(payload)
        return len(payload)

    def ask(self,question,count,*,certify=True):
        """Ask a fresh question without changing the history. Return exactly count greedy bytes."""
        if (not isinstance(question,bytes) or not question or type(count) is not int or
                count<=0 or type(certify) is not bool):
            raise ValueError("Expected question bytes, a positive count and a boolean certify flag")
        return answer(self._stream,question,count,certify)[0]


@torch.inference_mode()
def answer(stream, question, count, certify):
    """Decode, then roll back every change to both indexes, the banks and the model."""
    result = bytearray()
    skipped = 0
    with stream.trial(len(question)+count-1):
        stream.continuation.start_prompt()
        scores = stream.feed(question)
        for i in range(count):
            x = int(scores.argmax())
            if certify and count-i>1:
                tail = stream.continuation.certified_tail(count-i)
                if tail and x==tail[0]:
                    result.extend(tail)
                    skipped = len(tail)-1
                    break
            result.append(x)
            if i+1<count:
                scores = stream.feed(bytes([x]))
    return bytes(result),skipped


if __name__=="__main__":
    import argparse
    import json
    import time
    from .generate import load as load_model
    from .latency import single_thread

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/wiki37.safetensors"))
    cli.add_argument("--library",type=Path,required=True)
    cli.add_argument("--history",type=Path,required=True)
    cli.add_argument("--prompt",required=True)
    cli.add_argument("--bytes",type=int,default=32)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--save",type=Path,help="Create a new private file after full processing")
    group.add_argument("--saved",type=Path,help="Reopen this exact history from a trusted local save")
    group.add_argument("--neural-tail",type=int,help="Approximate first opening, predictions may differ")
    args = cli.parse_args()
    if not args.prompt or args.bytes<1 or not 0<args.history.stat().st_size<=4_000_000:
        cli.error("Expected a prompt, a positive answer length and 1 to 4,000,000 history bytes")
    with single_thread(args.library):
        model = load_model(args.checkpoint)
        start = time.perf_counter()
        prefix = CursorPrefix(model,args.library,args.history.read_bytes(),
                              saved=args.saved,neural_tail=args.neural_tail)
        seconds = time.perf_counter()-start
        size = prefix.save(args.save) if args.save is not None else None
        result = prefix.ask(args.prompt.encode(),args.bytes)
        print(json.dumps(dict(continuation=result.decode(errors="replace"),sha256=sha256(result).hexdigest(),
                              open_seconds=seconds,saved_bytes=size,skipped_history_bytes=prefix.skipped,
                              approximate=bool(prefix.skipped))))
