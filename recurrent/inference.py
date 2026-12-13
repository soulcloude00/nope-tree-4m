"""Optional CPU FP32 evaluator for a frozen single-stream recurrent model."""
import ctypes
from pathlib import Path

import torch

from .model import ByteLM


class Native:
    """Dispatch one segment to inference.cpp, keeping the checkpoint storage alive."""

    READOUTS = ("silu","signed","boundary","normalized","lattice","sensitivity","retuned")

    def __init__(self, model, library):
        if not library or type(model) is not ByteLM or not model.recurrent or model.read is None:
            raise ValueError("Native inference requires a compiled library and a single-rate recurrent tree model")
        layers = self.layers = len(model.blocks)
        d = self.width = model.token.embedding_dim
        variant = model.blocks[0].mix.readout
        if (not 0<d<=8192 or not 0<layers<=256 or variant not in self.READOUTS or
                any(b.mix.readout!=variant for b in model.blocks)):
            raise ValueError("Unsupported native architecture")
        self.mode = self.READOUTS.index(variant)
        self.state_shape = (layers,2*d if variant in ("boundary","sensitivity","retuned") else d)
        r = model.read
        tensors = [(model.token.weight,(256,d)),(r.norm.weight,(d,)),(r.gate.weight,(d,d)),
                   (r.gate.bias,(d,)),(r.bias.weight,(4,d)),(r.value.weight,(256,d)),
                   (model.norm.weight,(d,)),(model.head.weight,(256,d))]
        for b in model.blocks:
            tensors.extend([(b.pre.weight,(d,)),(b.mix.input.weight,(3*d,d)),(b.mix.bias,(d,)),
                            (b.mix.output.weight,(d,d)),(b.post.weight,(d,)),(b.up.weight,(4*d,d)),
                            (b.down.weight,(d,2*d))])
        if any(t.shape!=shape or t.dtype!=torch.float32 or not t.is_contiguous()
               or t.device.type!="cpu" for t,shape in tensors):
            raise ValueError("Expected contiguous CPU FP32 parameters of the original shapes")
        self.weights = tuple(t.detach() for t,_ in tensors)
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.pointers = (ptr*len(tensors))(*(t.data_ptr() for t in self.weights))
        lib = self.lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        if not hasattr(lib,"byte_eval"):
            raise ValueError("Build the library with inference.cpp")
        lib.byte_eval.argtypes = (ctypes.POINTER(ptr),integer,integer,integer,integer,
                                  ctypes.c_char_p,ptr,integer,integer,ptr,ptr,ptr)
        lib.byte_eval.restype = integer

    def segment(self,data,packed,state,last):
        n = len(data)
        if (not isinstance(data,bytes) or not 1<=n<=4096 or type(last) is not bool or
                packed.shape!=(4,1,n) or packed.dtype!=torch.uint8 or
                packed.device.type!="cpu" or not packed.is_contiguous()):
            raise ValueError("Expected a valid byte segment and four contiguous CPU lookup rows")
        if state is None:
            state = torch.zeros(self.state_shape,dtype=torch.float32,device="cpu")
        elif (state.shape!=self.state_shape or state.device.type!="cpu" or
              state.dtype!=torch.float32 or not state.is_contiguous()):
            raise ValueError("Invalid native recurrent state")
        else:
            state = state.clone()
        output = torch.empty((1,1 if last else n,256),dtype=torch.float32,device="cpu")
        scratch = torch.empty((7,n,self.width),dtype=torch.float32,device="cpu")
        ok = self.lib.byte_eval(self.pointers,len(self.weights),self.width,self.layers,self.mode,
                                data,packed.data_ptr(),n,last,state.data_ptr(),scratch.data_ptr(),
                                output.data_ptr())
        if not ok:
            raise ValueError("Invalid packed reads for the native evaluator")
        return output,state
