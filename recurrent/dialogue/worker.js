// Optional local SIMD kernel. Plain JavaScript remains usable without WebAssembly.
function accelerate(weights, encoded) {
  if (!encoded || typeof WebAssembly === "undefined") return false;
  let core;
  try {
    core = new WebAssembly.Instance(new WebAssembly.Module(binary(encoded))).exports;
  } catch { return false; }
  const first = weights.multiplier.buffer, base = Number(core.__heap_base.value);
  const room = 4*weights["norm.weight"].length;
  const input = base+first.byteLength, output = input+room*4;
  const pages = Math.ceil((output+room*4-core.memory.buffer.byteLength)/65536);
  try { if (pages>0) core.memory.grow(pages); } catch { return false; }
  const heap = core.memory.buffer;
  new Uint8Array(heap,base,first.byteLength).set(new Uint8Array(first));
  for (const [name,arr] of Object.entries(weights)) {
    if (arr.buffer === first) weights[name] = new Float32Array(heap,base+arr.byteOffset,arr.length);
  }
  const scratch = new Float32Array(heap,input,room), basic = linear;
  linear = function project(w,x) {
    const rows = w.length/x.length;
    if (w.buffer !== heap || !Number.isInteger(rows) || rows%4 || x.length%8 ||
        rows>room || x.length>room) return basic(w,x);
    scratch.set(x);
    core.project(w.byteOffset,input,output,rows,x.length);
    return new Float32Array(heap,output,rows).slice();
  };
  return true;
}

// A learned controller observes the current frame after all eight bits arrive.
// Slots only survive within this conversation. Their contents never leave the worker.
const softplus = x => Math.max(0,x) + Math.log1p(Math.exp(-Math.abs(x)));
class SpanMemory {
  constructor() {
    this.saved = [[],[],[]];
    this.reads = this.writes = 0;
    this.pending = this.source = null;
    this.user = this.answer = this.completed = false;
  }
  available(i) {
    return Boolean(this.saved[i].length || (this.pending && this.dest === i));
  }
  observe(byte, p) {
    this.completed = false;
    if (byte === 1) {
      Object.assign(this, new SpanMemory());
      return;
    }
    if (byte === 2 || byte === 4) {
      this.user = byte === 2;
      this.answer = false;
      this.pending = this.source = null;
      return;
    }
    const label = Math.max(0, p.findIndex(value => value > .5));
    if (byte === 3 || this.user) {
      if (this.pending && (byte === 3 || label === 4)) {
        this.saved[this.dest] = this.pending;
        this.pending = null;
        this.writes++;
      }
      if (byte === 3) {
        this.user = false;
        this.answer = true;
      } else {
        if (label >= 1 && label <= 3) {
          this.pending = [];
          this.dest = label - 1;
        }
        if (this.pending && this.pending.push(byte) > 32) this.pending = null;
        return;
      }
    }
    if (this.answer && label >= 5 && !this.source && this.saved[label-5].length) {
      const prior = Math.min(.95,p[label]);
      this.odds = Math.log(prior / (1-prior));
      this.source = this.saved[label-5];
      this.offset = 0;
      this.reads++;
    }
  }
  predict(z) {
    if (!this.source) return z;
    const i = this.offset;
    this.expected = (this.source[i >> 3] >> (7 - (i & 7))) & 1;
    const sign = 2*this.expected - 1;
    this.ifMatch = this.odds + softplus(-sign*z);
    return z + sign*softplus(this.ifMatch);
  }
  accept(bit) {
    if (!this.source) return;
    this.offset++;
    if (bit !== this.expected || this.offset === 8*this.source.length) {
      this.completed = bit === this.expected;
      this.source = null;
    } else this.odds = this.ifMatch;
  }
}

class BinaryChat {
  constructor(data) {
    this.data = data;
    this.reset();
  }
  reset(memory = true) {
    const w = this.data;
    w.readout = "retuned";
    this.net = new ByteModel(w, false);
    if (w["turn_norm.weight"]) this.net.turn = new Float32Array(this.net.width);
    this.span = this.net.span = memory && w.present ? new SpanMemory() : null;
    this.frame(1);
  }
  restore(packet, blend, memory) {
    this.reset(memory);
    const net = this.net, D = net.width, n = net.state.length;
    if (packet.slow.length !== n+1) throw Error("Snapshot dimensions differ.");
    const from64 = s => new Float32Array(binary(s).buffer);
    let key = 0;
    if (this.span) {
      this.span.saved = packet.saved.map(row => row.slice());
      this.span.writes = packet.writes;
      this.span.user = true;
      key = Number(this.span.available(0))+2*Number(this.span.available(1));
    }
    const centers = from64(packet.centers);
    let offset = key*(2*n+1)*D;
    for (let i=0; i<=n; i++) {
      const state = from64(packet.slow[i]);
      if (state.length !== (i===n?1:2)*D) throw Error("Unexpected state shape.");
      if (blend && key) {
        for (let j=0; j<state.length; j++) state[j] = .5*(state[j]+centers[offset+j]);
      }
      offset += state.length;
      if (i<n) {
        net.state[i].set(state.subarray(0,D));
        net.previous[i].set(state.subarray(D));
      } else net.turn.set(state);
    }
  }
  frame(byte) {
    const w = this.data;
    const feature = new Float32Array(256).fill(1);
    for (let phase = 0; phase < 8; phase++) {
      const offset = ((phase << 1) + ((byte >> (7 - phase)) & 1)) * 256;
      for (let i = 0; i < 256; i++) feature[i] *= w.multiplier[offset+i];
    }
    const h = this.net.advance(byte, linear(w["encode.weight"], feature), false, true);
    if (this.span) {
      if (this.span.completed) {
        for (let i = 0; i < h.length; i++) h[i] += w.finished[i];
      }
      const action = linear(w["events.weight"], h);
      for (let i = 0; i < action.length; i++) action[i] += w["events.bias"][i];
      this.span.observe(byte,probabilities(action,1));
    }
    this.fast = linear(w["predict.weight"], h);
    for (let i = 0; i < 256; i++) this.fast[i] += w["predict.bias"][i];
  }
  predict(temperature) {
    let byte = 0;
    const v = this.fast.slice(), w = this.data, odds = [];
    for (let phase = 0; phase < 8; phase++) {
      let z = 0;
      for (let i = 0; i < 256; i++) z += v[i]*w.probe[phase*256+i];
      if (this.span) z = this.span.predict(z);
      if (!Number.isFinite(z)) throw Error("The model produced an invalid bit probability.");
      const bit = Number(temperature ? Math.random() < sigmoid(z/temperature) : z > 0);
      if (this.span) this.span.accept(bit);
      odds.push(sigmoid(z));
      const offset = (2*phase+bit)*256;
      for (let i = 0; i < 256; i++) v[i] *= w.multiplier[offset+i];
      byte = byte*2+bit;
    }
    return {byte, odds};
  }
}

let chat, busy = false, cancelled = false;
const breathe = () => new Promise(done => setTimeout(done, 0));
self.onmessage = async ({data}) => {
  if (data.stop) { cancelled = true; return; }
  if (busy) return;
  try {
    if (data.init) {
      const weights = unpack(data.init);
      const simd = accelerate(weights,data.kernel);
      chat = new BinaryChat(weights);
      self.postMessage({ready:true,hasSlots:Boolean(chat.span),simd});
      return;
    }
    if (data.reset) {
      if (data.packet) chat.restore(data.packet,data.blend,data.memory);
      else chat.reset(data.memory);
      self.postMessage({ready:true});
      return;
    }
    const text = data.text.trim(), raw = new TextEncoder().encode(text);
    if (!raw.length || raw.length > 512 || raw.some(b => b < 5))
      throw Error("Use a message of 1 to 512 UTF-8 bytes without reserved controls.");
    if (![0,.5,.8].includes(data.temperature)) throw Error("Unknown sampling setting.");
    busy = true;
    cancelled = false;
    const start = performance.now();
    const decoder = new TextDecoder();
    chat.frame(2);
    for (let i = 0; i < raw.length; i++) {
      chat.frame(raw[i]);
      if ((i & 7) === 7) await breathe();
    }
    chat.frame(3);
    const after = performance.now();
    let count = 0, finish = "limit";
    for (; count < 192; count++) {
      if (cancelled) { finish = "stopped"; break; }
      const {byte, odds} = chat.predict(data.temperature);
      if (byte <= 4) { finish = byte === 4 ? "end" : "control"; break; }
      chat.frame(byte);
      const piece = decoder.decode(Uint8Array.of(byte), {stream:true});
      self.postMessage({piece, count:count+1, byte, odds});
      if ((count & 3) === 3) await breathe();
    }
    chat.frame(4);
    self.postMessage({done:true, finish, count, piece:decoder.decode(),
                      writes:chat.span?.writes, reads:chat.span?.reads,
                      promptMs:after-start, timeMs:performance.now()-after});
  } catch (e) {
    self.postMessage({failure:e.message});
  } finally {
    busy = false;
  }
};
