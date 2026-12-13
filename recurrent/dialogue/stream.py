"""Bounded-state prefill for the inside of an ordinary user message."""
import torch


def replay_user(span,data,positions,actions):
    """Skip idle writes only while no provisional capture is active.

    The caller is inside a user turn, and the payload has no role controls.
    An overlong pending write is discarded after the 33rd byte.
    """
    if not span.user:
        raise ValueError("Only ordinary user data is allowed")
    offset = 0
    for end,action in zip([*positions,len(data)],[*actions,None],strict=True):
        if span.pending is not None:
            for b in data[offset:min(offset+span.LIMIT+1,end)]:
                span.observe(b,(1.,0.,0.,0.,0.,0.,0.,0.))
        if action is not None:
            span.observe(data[end],action)
        offset = end+1


class Prefill:
    """Compile the bit products once for an immutable network.

    Only controls 1..4 can change the question register. During a user turn
    ordinary text can be scanned with one parallel pass for each bounded tile.
    The memory controller still sees every byte. Replay changes in order.
    """
    @torch.inference_mode()
    def __init__(self,net,tile=512):
        if net.training or type(tile)!=int or tile<1:
            raise ValueError("Expected an evaluation network and a positive tile length")
        self.net,self.tile = net,tile
        self.table = net.encode(net.charts()[0])

    @torch.inference_mode()
    def __call__(self,chat,data):
        if (self.net is not chat.net or chat.state[0] or chat.state[3] is None or
                not chat.span or not chat.span.user or chat.span.offset is not None):
            raise ValueError("Start a user turn on the compiled model first")
        if not isinstance(data,bytes) or not data or min(data)<5:
            raise ValueError("Need ordinary text with no role controls")
        state = chat.state[3]
        count = 0
        for offset in range(0,len(data),self.tile):
            part = data[offset:offset+self.tile]
            x = torch.frombuffer(bytearray(part),dtype=torch.uint8).to(self.table.device,dtype=torch.long)[None]
            h,state = self.net.through(self.table[x],x,state)
            logits = self.net.events(h[0]).float()
            actions = logits.softmax(-1)
            chosen = torch.where((actions[:,1:5]>.5).any(-1))[0]
            count += len(chosen)
            replay_user(chat.span,part,chosen.tolist(),actions[chosen].tolist())
        last = self.net.predict(h[:,-1])
        chat.state = (0,torch.ones_like(last),last,state,chat.state[4]*0,logits[-1:].clone())
        chat.needs_frame = False
        return count
