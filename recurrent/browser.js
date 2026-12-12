// FP32 weights from the local checkpoint. Only the shipped 3 x 96 configuration.
"use strict";
const D = 96;
const sigmoid = x => 1 / (1 + Math.exp(-x));
const silu = x => x * sigmoid(x);
function unpack(base64) {
  const raw = Uint8Array.from(atob(base64), c => c.charCodeAt(0));
  const view = new DataView(raw.buffer);
  const offset = 8 + view.getUint32(0, true);
  const spec = JSON.parse(new TextDecoder().decode(raw.subarray(8, offset)));
  const weights = {};
  for (const [name, info] of Object.entries(spec)) {
    if (name === "__metadata__") continue;
    const [lo, hi] = info.data_offsets;
    if (info.dtype !== "F32" || hi < lo) throw Error("Unexpected weight format");
    weights[name] = new Float32Array(raw.buffer, offset + lo, (hi - lo) / 4);
  }
  return weights;
}
function linear(w, x) {
  const y = new Float32Array(w.length / x.length);
  for (let i = 0, k = 0; i < y.length; i++) {
    let total = 0;
    for (let j = 0; j < x.length; j++) total += w[k++] * x[j];
    y[i] = total;
  }
  return y;
}
function norm(w, x) {
  let sum = 0;
  for (let i = 0; i < D; i++) sum += x[i] * x[i];
  const y = new Float32Array(D), scale = 1 / Math.sqrt(sum / D + 1e-5);
  for (let i = 0; i < D; i++) y[i] = x[i] * scale * w[i];
  return y;
}
class ByteModel {
  constructor(weights, memory) {
    this.w = weights;
    this.state = Array.from({length: 3}, () => new Float32Array(D));
    this.tables = memory ? [2, 4, 6, 8, 16].map(width => [width, new Map()]) : null;
    this.tail = "";
    this.end = 0;
  }
  remember(byte) {
    for (const [width, table] of this.tables) {
      if (this.tail.length >= width) table.set(this.tail.slice(-width), [this.end, byte]);
    }
    this.tail = (this.tail + String.fromCharCode(byte)).slice(-16);
    this.end++;
    let depth = 0, value = 0, remote = 0, weight = 0;
    for (const [width, table] of this.tables) {
      const hit = table.get(this.tail.slice(-width));
      if (!hit) continue;
      if (width <= 6) {
        if (hit[0] - width >= this.end - 2048) {
          depth = width / 2;
          value = hit[1];
        }
      } else if (depth < 3) {
        remote = hit[1];
        weight = width / 32;
      }
    }
    return {depth, value, remote, weight};
  }
  feed(byte, project = true, features = false) {
    const w = this.w, x = w["token.weight"].slice(byte * D, (byte + 1) * D);
    for (let j = 0; j < 3; j++) {
      if (j === 1 && this.tables) {
        const {depth, value, remote, weight} = this.remember(byte);
        const gate = linear(w["read.gate.weight"], norm(w["read.norm.weight"], x));
        const bias = w["read.bias.weight"], embedding = w["read.value.weight"];
        for (let i = 0; i < D; i++) {
          const g = gate[i] + w["read.gate.bias"][i];
          const local = depth ? sigmoid(g + bias[depth * D + i]) * embedding[value * D + i] : 0;
          const other = sigmoid(g + bias[3 * D + i]) * embedding[remote * D + i];
          x[i] += (1 - weight) * local + weight * other;
        }
      }
      const p = "blocks." + j + ".", state = this.state[j];
      const v = linear(w[p + "mix.input.weight"], norm(w[p + "pre.weight"], x));
      const hidden = new Float32Array(D);
      for (let i = 0; i < D; i++) {
        const f = .5 + .5 * sigmoid(v[D + i] + w[p + "mix.bias"][i]);
        state[i] = f * state[i] + (1 - f) * v[i];
        hidden[i] = state[i] * silu(v[2 * D + i]);
      }
      const out = linear(w[p + "mix.output.weight"], hidden);
      for (let i = 0; i < D; i++) x[i] += out[i];
      const up = linear(w[p + "up.weight"], norm(w[p + "post.weight"], x));
      const act = new Float32Array(2 * D);
      for (let i = 0; i < act.length; i++) act[i] = silu(up[i]) * up[act.length + i];
      const down = linear(w[p + "down.weight"], act);
      for (let i = 0; i < D; i++) x[i] += down[i];
    }
    if (features) return norm(w["norm.weight"], x);
    if (project) return linear(w["head.weight"], norm(w["norm.weight"], x));
  }
}
function probabilities(scores, temperature) {
  const peak = Math.max(...scores);
  const p = Float64Array.from(scores, v => Math.exp((v - peak) / temperature));
  const total = p.reduce((a, b) => a + b);
  return p.map(x => x / total);
}
function run(weights, options, report) {
  const {prompt, memory, count, temp} = options;
  let seed = options.seed >>> 0;
  const start = performance.now(), model = new ByteModel(weights, memory);
  const bytes = new TextEncoder().encode(prompt), out = new Uint8Array(count);
  let scores;
  for (let i = 0; i < bytes.length; i++) scores = model.feed(bytes[i], i + 1 === bytes.length);
  const first = probabilities(scores, 1);
  const top = Array.from(first, (p, b) => ({p, b})).sort((a, b) => b.p - a.p).slice(0, 5);
  for (let i = 0; i < count; i++) {
    let byte = 0;
    if (!temp) {
      byte = scores.indexOf(Math.max(...scores));
    } else {
      const p = probabilities(scores, temp);
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      let u = (seed + .5) / 4294967296;
      while (byte < 255 && u > p[byte]) u -= p[byte++];
    }
    out[i] = byte;
    const done = i + 1 === count;
    if (i === 0 || i % 32 === 31 || done) {
      report({top, done, bytes: i + 1, ms: performance.now() - start,
              text: new TextDecoder().decode(out.slice(0, i + 1), {stream: !done})});
    }
    if (!done) scores = model.feed(byte);
  }
}
function classify(reader, line, query) {
  const nums = line.match(/[0-9]+/g) || [];
  if (nums.length !== (query ? 1 : 2)) {
    throw Error(query ? "Include exactly one station number in the question." :
                        "Write two numbers on each line, a station ID and a code.");
  }
  const text = line.trim().toLowerCase().replace(/[0-9]+/g, "0");
  const bytes = new TextEncoder().encode(text);
  if (bytes.length > 256) throw Error("Use at most 256 bytes per line.");
  const model = new ByteModel(reader, false);
  const features = new Float32Array(5 * D), counts = [0, 0, 0];
  let segment = 0;
  for (const byte of bytes) {
    const hidden = model.feed(byte, false, true);
    for (let j = 0; j < D; j++) features[segment * D + j] += hidden[j];
    counts[segment]++;
    if (byte === 48) {
      features.set(hidden, (3 + segment) * D);
      segment++;
    }
  }
  for (let k = 0; k < 3; k++) {
    for (let j = 0; j < D; j++) features[k * D + j] /= counts[k] || 1;
  }
  const scores = linear(reader["roles.weight"], features);
  const field = ["Registry", "Dispatch", "Access"][scores.indexOf(Math.max(...scores.slice(0, 3)))];
  const which = !query && scores[3] < 0 ? 1 : 0;
  return {id:nums[which], field, code:nums[1 - which]};
}
function lookup(reader, statements, question) {
  const lines = statements.split(/\r?\n/).filter(s => s.trim());
  if (!lines.length || lines.length > 24) throw Error("Use between 1 and 24 records.");
  const entries = lines.map(s => classify(reader, s, false));
  const query = classify(reader, question, true);
  let found = -1;
  entries.forEach(({id, field}, i) => {
    if (id === query.id && field === query.field) found = i;
  });
  return {query, entries, found};
}
let weights, reader;
self.onmessage = event => {
  try {
    if (event.data.weights) {
      weights = unpack(event.data.weights);
      if (event.data.reader) reader = unpack(event.data.reader);
      self.postMessage({ready: true});
    } else if (event.data.question !== undefined) {
      try {
        self.postMessage({lookup:lookup(reader, event.data.records, event.data.question)});
      } catch (error) {
        self.postMessage({invalid:error.message});
      }
    } else {
      run(weights, event.data, message => self.postMessage(message));
    }
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
