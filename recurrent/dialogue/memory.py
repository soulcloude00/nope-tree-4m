"""A learned span writer and a binary mixture with a bounded worst-case penalty."""
import math


def softplus(x):
    return max(x,0.)+math.log1p(math.exp(-abs(x)))


class Span:
    """Three bounded registers and one provisional write, cleared on reset.

    Eight controller probabilities indicate idle, open 1..3, close or read 1..3.
    The runtime has no dictionary of questions, answers or field delimiters.
    """
    LIMIT = 32
    CAP = .95

    def __init__(self):
        self.saved = [b"",b"",b""]
        self.pending = None
        self.user = self.answer = False
        self.offset = None
        self.reads = self.writes = 0
        self.completed = False

    def availability(self):
        return [int(bool(record) or (self.pending is not None and self.dest==i))
                for i,record in enumerate(self.saved)]

    def observe(self,byte,action):
        self.completed = False
        if byte==1:
            self.__init__()
            return
        if byte==2 or byte==4:
            self.user = byte==2
            self.pending = self.offset = None
            self.answer = False
            return
        label = max(range(8),key=action.__getitem__)
        if action[label]<=.5:
            label = 0
        if byte==3 or self.user:
            if self.pending is not None and (byte==3 or label==4):
                self.saved[self.dest] = bytes(self.pending)
                self.writes += 1
                self.pending = None
            if byte==3:
                self.user,self.answer = False,True
            else:
                if 1<=label<=3:
                    self.pending,self.dest = bytearray(),label-1
                if self.pending is not None:
                    self.pending.append(byte)
                    if len(self.pending)>self.LIMIT:
                        self.pending = None
                return
        if self.answer and label>=5 and self.offset is None and self.saved[label-5]:
            p = min(self.CAP,action[label])
            self.odds = math.log(p/(1-p))
            self.source = self.saved[label-5]
            self.offset = 0
            self.reads += 1

    def predict(self,z):
        """Condition a whole-string mixture on the prefix already generated."""
        if self.offset is None:
            return z
        i = self.offset
        self.expected = (self.source[i//8]>>(7-i%8))&1
        sign = 2*self.expected-1
        self.if_match = self.odds+softplus(-sign*z)
        return z+sign*softplus(self.if_match)

    def accept(self,bit):
        if self.offset is not None:
            self.offset += 1
            if bit!=self.expected or self.offset==8*len(self.source):
                self.completed = bit==self.expected
                self.offset = None
            else:
                self.odds = self.if_match
