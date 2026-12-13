// FP32 byte models. The language model and record reader can have different widths.
"use strict";
const sigmoid = x => 1 / (1 + Math.exp(-x));
const silu = x => x * sigmoid(x);
function binary(base64) {
  const data = atob(base64), raw = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) raw[i] = data.charCodeAt(i);
  return raw;
}
function unpack(base64) {
  const raw = binary(base64);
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
  const D = x.length;
  let sum = 0;
  for (let i = 0; i < D; i++) sum += x[i] * x[i];
  const y = new Float32Array(D), scale = 1 / Math.sqrt(sum / D + 1e-5);
  for (let i = 0; i < D; i++) y[i] = x[i] * scale * w[i];
  return y;
}
class ByteModel {
  constructor(weights, memory, calibration) {
    this.w = weights;
    this.width = weights["norm.weight"].length;
    this.posterior = memory && calibration && !calibration.multiple ? new CopyPosterior(calibration) : null;
    this.continuations = memory && calibration?.multiple ? new Continuations(calibration.masses, calibration.cursor) : null;
    const length = Object.keys(weights).filter(name => name.endsWith(".mix.bias")).length;
    this.state = Array.from({length}, () => new Float32Array(this.width));
    this.readout = weights.readout || "silu";
    if (["boundary","sensitivity","retuned"].includes(this.readout)) this.previous = this.state.map(s=>s.slice());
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
    const D = this.width;
    return this.advance(byte, this.w["token.weight"].slice(byte * D, (byte + 1) * D), project, features);
  }
  advance(byte, x, project, features) {
    let read;
    const D = this.width, w = this.w;
    for (let j = 0; j < this.state.length; j++) {
      if (j === Math.floor(this.state.length/2) && this.tables) {
        read = this.remember(byte);
        const {depth, value, remote, weight} = read;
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
        const g = v[2*D+i], normalized = this.readout === "normalized" ||
          this.readout === "lattice" || this.readout === "sensitivity";
        if (this.readout === "retuned") {
          const a = .3563939586926006, z = .5*Math.tanh(g);
          const drive = Math.sqrt((1-f*f)*(1-a*a))*v[i];
          const left = state[i] = ((f+a)*state[i]+drive)/(1+a*f);
          const right = this.previous[j][i] = ((f-a)*this.previous[j][i]+drive)/(1-a*f);
          const scale = (1+a*a)*Math.sqrt((1-a*a)*(1-z*z))/(1-a*a*z*z);
          hidden[i] = silu(g)*scale*(.5*(left+right)+.5/a*z*(right-left));
          continue;
        }
        const scale = normalized ? Math.sqrt(1-f*f) : 1-f;
        state[i] = f*state[i]+scale*v[i];
        hidden[i] = state[i]*(this.readout === "signed" ? g : silu(g));
        if (this.readout === "boundary") {
          hidden[i] -= silu(-g)*(f*this.previous[j][i] + (1-f)*v[i]);
          this.previous[j][i] = v[i];
        } else if (this.readout === "lattice" || this.readout === "sensitivity") {
          let residual = (v[i]-scale*state[i])/f;
          if (this.readout === "sensitivity")
            residual = this.previous[j][i] = f*this.previous[j][i]+scale*residual;
          hidden[i] -= silu(-g)*residual;
        }
      }
      const out = linear(w[p + "mix.output.weight"], hidden);
      for (let i = 0; i < D; i++) x[i] += out[i];
      const up = linear(w[p + "up.weight"], norm(w[p + "post.weight"], x));
      const act = new Float32Array(2 * D);
      for (let i = 0; i < act.length; i++) act[i] = silu(up[i]) * up[act.length + i];
      const down = linear(w[p + "down.weight"], act);
      for (let i = 0; i < D; i++) x[i] += down[i];
      if (this.turn && j + 1 === Math.floor(this.state.length / 2)) {
        if (byte === 3) {
          this.turn = linear(w["turn_value.weight"], norm(w["turn_norm.weight"], x));
          if (this.span) {
            for (let k = 0; k < 3; k++) {
              if (this.span.available(k))
                for (let i = 0; i < D; i++) this.turn[i] += w.present[k*D+i];
            }
          }
        } else if (byte === 1 || byte === 2 || byte === 4) this.turn.fill(0);
        for (let i = 0; i < D; i++) x[i] += this.turn[i];
      }
    }
    if (features) return norm(w["norm.weight"], x);
    if (project || this.posterior || this.continuations) {
      const scores = linear(w["head.weight"], norm(w["norm.weight"], x));
      if (this.continuations) return this.continuations.adjust(scores,byte);
      return this.posterior ? this.posterior.adjust(scores, read, byte) : scores;
    }
  }
}
function probabilities(scores, temperature) {
  const peak = Math.max(...scores);
  const p = Float64Array.from(scores, v => Math.exp((v - peak) / temperature));
  const total = p.reduce((a, b) => a + b);
  return p.map(x => x / total);
}
// One causal filter per sample. Only a later observed byte can update trust.
class CopyPosterior {
  constructor({tilts, masses}) {
    this.tilts = tilts;
    this.masses = masses;
    this.bins = new Map();
  }
  adjust(scores, read, observed) {
    if (this.pending) {
      const {w, hit, miss, candidate} = this.pending;
      const add = candidate === observed ? hit : miss;
      const peak = Math.max(...w.map((v,i) => v + add[i]));
      for (let i = 0; i < w.length; i++) w[i] += add[i] - peak;
      this.pending = null;
    }
    const {remote, weight, depth, value} = read;
    if (!weight && !depth) return scores;
    const candidate = weight ? remote : value;
    const p = probabilities(scores, 1)[candidate];
    const band = weight ? (weight === .5 ? 5 : 4) : depth;
    const key = [band, p >= 1/4 ? 2 : p >= 1/64 ? 1 : 0, candidate >= 48 && candidate <= 57].join("/");
    const hit = [], miss = [];
    for (const a of this.tilts) {
      const base = -Math.log1p(p * Math.expm1(a));
      hit.push(base + a);
      miss.push(base);
    }
    for (const a of this.masses) {
      hit.push(Math.log(1-a + a/p));
      miss.push(Math.log1p(-a));
    }
    if (!this.bins.has(key)) {
      const prior = Array(hit.length).fill(-Math.log(hit.length-1));
      prior[0] = 0;
      this.bins.set(key, prior);
    }
    const w = this.bins.get(key);
    const mix = evidence => w.reduce((s,v,i) => s + Math.exp(v + evidence[i]), 0);
    scores[candidate] += Math.log(mix(hit)) - Math.log(mix(miss));
    this.pending = {w, hit, miss, candidate};
    return scores;
  }
}

// The browser limit is 4,608 bytes. Keep only occupied buckets and mirror
// the native predictor's 4M-byte indexing, probe count and posterior weights.
class Continuations {
  constructor(masses, cursor = false) {
    this.mass = masses;
    this.cursor = cursor;
    this.leader = this.span = this.origin = 0;
    this.bytes = [];
    this.factors = [];
    this.head = new Map();
    this.key = 0;
    this.banks = [new Map(), new Map()];
    this.difference = new Float64Array(8);
    this.gain = 0;
  }
  bucket() {
    return Number(BigInt.asUintN(64, BigInt(this.key)*0x9e3779b97f4a7c15n) >> 32n) % 1000000;
  }
  bank(i, depth, q, p) {
    let best = -1, peak = -1;
    for (const [c,w] of q) if (w > peak) {best = c; peak = w;}
    const conf = Number(p[best] >= 1/64) + Number(p[best] >= 1/4);
    const k = (3*depth+conf)*2 + Number(peak >= .75);
    if (!this.banks[i].has(k)) this.banks[i].set(k,this.fresh());
    return this.banks[i].get(k);
  }
  fresh() {
    return {odds:this.mass.map(() => -Math.log(this.mass.length)),
            mean:.5*this.mass.reduce((a,b) => a+b,0)/this.mass.length};
  }
  update(bank, ratio) {
    const {odds,mean} = bank;
    for (let j=0; j<odds.length; j++) odds[j] += Math.log1p(this.mass[j]*(ratio-1));
    const peak = Math.max(0,...odds);
    let total = Math.exp(-peak), numerator = 0;
    for (let j=0; j<odds.length; j++) {
      const w = Math.exp(odds[j]-peak);
      numerator += w*this.mass[j]; total += w;
    }
    bank.mean = numerator/total;
    return Math.log1p(mean*(ratio-1));
  }
  startPrompt() {
    this.leader = this.span = 0;
    this.origin = this.bytes.length;
    this.local = this.fresh();
  }
  covers() {
    return this.leader && this.leader < this.origin && this.span === this.bytes.length-this.origin;
  }
  observe(byte) {
    if (this.cursor && this.leader) {
      const hit = this.bytes[this.leader] === byte;
      const ratio = hit ? 1/this.previous[byte] : 0;
      const gain = this.update(this.active,ratio);
      if (this.covers()) this.update(this.local,ratio*Math.exp(-gain));
      if (hit) {
        this.leader++;
        this.span = Math.min(this.origin ? Infinity : 64,this.span+1);
      } else {
        this.leader = this.span = 0;
      }
    }
    if (!this.pending) return;
    const {depth,banks,q} = this.pending;
    const gain = banks.map((bank,i) =>
      this.update(bank,(q[i].get(byte) || 0)/this.previous[byte]));
    this.gain += gain[0];
    this.difference[depth] += gain[1]-gain[0];
    this.pending = null;
  }
  adjust(scores, byte) {
    this.observe(byte);
    const data = this.bytes, j = data.length;
    if (j >= 4) {
      const key = this.bucket(), index = this.head.get(key) || [];
      index.unshift(j);
      if (index.length > 24) index.pop();
      this.head.set(key,index);
    }
    this.key = ((this.key << 8) | byte) >>> 0;
    data.push(byte);
    this.factors.push(.875/Math.max(1/256,this.previous ? this.previous[byte] : 1/256));
    const p = this.previous = probabilities(scores,1);
    const q = [new Map(),new Map()], n = j+1;
    let longest=0, matches=0;
    for (const at of n>4 && this.head.get(this.bucket()) || []) {
      let k=0, product=1, evidence=0;
      while (k < Math.min(at,64) && data[n-1-k] === data[at-1-k]) {
        product *= this.factors[n-1-k];
        if (++k>=4) evidence += product;
      }
      if (this.cursor) k = Math.min(k,n-this.origin);
      if (k < 4) continue;
      longest = Math.max(longest,k); matches++;
      if (this.cursor) {
        if (k > this.span || (k === this.span && at > this.leader)) {
          this.span = k;
          this.leader = at;
        }
        continue;
      }
      const c = data[at];
      for (const [i,z] of [2**(k+1)-16,evidence].entries())
        q[i].set(c, (q[i].get(c)||0) + Math.sqrt(z/(n-at)));
    }
    if (this.cursor) {
      const full = Boolean(this.covers());
      this.summary = {longest:this.span, matches, mass:0, cursor:true, full};
      if (this.leader) {
        const c = data[this.leader];
        const d = [4,5,6,8,12,16,24].filter(x=>this.span>x).length;
        this.active = this.bank(0,d,new Map([[c,1]]),p);
        let m = this.active.mean;
        if (full) m += (1-m)*this.local.mean;
        scores[c] += Math.log1p(m/((1-m)*p[c]));
        this.summary.mass = m;
      }
      return scores;
    }
    this.summary = {longest,matches,mass:0};
    if (!matches) return scores;
    const depth = [4,5,6,8,12,16,24].filter(x=>longest>x).length;
    const banks = q.map((values,i)=>{
      let sum=0;
      for (const v of values.values()) sum += v;
      for (const [b,v] of values) values.set(b,v/sum);
      return this.bank(i,depth,values,p);
    });
    const softplus = x => Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)));
    const d = this.difference;
    const joint = d.reduce((a,b)=>a+b,0);
    const tied = softplus(joint)-Math.LN2;
    const split = d.reduce((a,b)=>a+softplus(b)-Math.LN2,0);
    const same = sigmoid(tied-split);
    const info = same*sigmoid(joint)+(1-same)*sigmoid(d[depth]);
    const use = sigmoid(this.gain+split+softplus(tied-split)-Math.LN2);
    const a = use*(1-info)*banks[0].mean, b = use*info*banks[1].mean;
    for (const [c,v] of q[0])
      scores[c] += Math.log1p((a*v+b*q[1].get(c))/((1-a-b)*p[c]));
    this.pending = {depth,banks,q};
    this.summary.mass = a+b;
    return scores;
  }
}

function wordScores(weights, schema, word) {
  const net = new ByteModel(weights, false);
  const sum = new Float64Array(net.width);
  let first;
  const bytes = new TextEncoder().encode(" " + word);
  for (let i = 0; i < bytes.length; i++) {
    const h = net.feed(bytes[i], false, true);
    if (i === 1) first = h;
    for (let j = 0; j < sum.length; j++) sum[j] += h[j];
  }
  const unit = a => {
    const scale = Math.SQRT1_2 / Math.max(1e-12, Math.hypot(...a));
    return Array.from(a, v => v * scale);
  };
  const v = unit(first).concat(unit(sum));
  return schema.directions.map(row=>row.reduce((s,w,j)=>s+w*v[j],0));
}

// Three known fields, 256 recent frames, one independent replay per lookup.
// Earlier questions contain no labels or answers. Preserve the original reader on uncertainty.
function linkedField(weights, schema, question, previous, lines, entries, original) {
  const prior = previous.split(/\r?\n/).filter(s=>s.trim());
  if (prior.length>24) throw Error("Use up to 24 earlier questions.");
  const frames = new Map();
  let current;
  for (const raw of [...prior,question]) {
    current = [];
    if ((raw.match(/[0-9]+/g)||[]).length!==1) throw Error("Use one station number per earlier question.");
    const q = raw.trim().toLowerCase().replace(/[0-9]+/g,"0");
    if (new TextEncoder().encode(q).length>256) throw Error("Use at most 256 bytes per question.");
    const terms = [...q.matchAll(/[a-z]+/g)];
    if (terms.some(t=>schema.names.includes(t[0]))) continue;
    for (const t of terms) {
      if (schema.shared.includes(t[0])) continue;
      const key = JSON.stringify([q.slice(0,t.index),q.slice(t.index+t[0].length)]);
      const words = frames.get(key) || new Set();
      frames.delete(key);
      frames.set(key,words);
      if (frames.size>256) frames.delete(frames.keys().next().value);
      if (words.size<4) words.add(t[0]);
      if (words.size<=3) current.push(t[0]);
    }
  }
  const edges = Array.from(frames.values()).filter(set=>set.size>1);
  const options = [];
  for (const word of current) {
    const component = new Set([word]);
    const touches = edge=>Array.from(edge).some(w=>component.has(w));
    for (let k=0;k<3;k++) {
      const size = component.size;
      for (const edge of edges.filter(touches)) for (const member of edge) component.add(member);
      if (component.size===size || component.size>3) break;
    }
    if (component.size===3 && edges.filter(touches).length>=2) options.push([word,[...component].sort()]);
  }
  if (options.length!==1) return;
  const [[word,words]] = options, i = words.indexOf(word);
  const maps = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
  function mapping(matrix) {
    const values = maps.map(p=>p.reduce((v,c,j)=>v+matrix[j][c],0));
    const best = Math.max(...values), pick = values.indexOf(best);
    return pick===values.lastIndexOf(best) ? pick : -1;
  }
  const letters = w=>{
    const counts = new Float64Array(128);
    for (const c of " "+w) counts[c.charCodeAt(0)]++;
    const norm = Math.hypot(...counts);
    return counts.map(x=>x/norm);
  };
  const spelling = words.map(w=>schema.names.map(f=>{
    const a=letters(w), b=letters(f);
    return .5*((w[0]===f[0] ? 1 : 0)+a.reduce((r,x,j)=>r+x*b[j],0));
  }));
  const neural = words.map(w=>wordScores(weights,schema,w));
  const pick = mapping(neural);
  if (pick<0 || pick!==mapping(spelling)) return;
  const slot = maps[pick][i], field = schema.fields[slot];
  if (![neural,spelling].some(m=>m[i][slot]===Math.max(...m[i]) &&
        m[i].indexOf(m[i][slot])===m[i].lastIndexOf(m[i][slot]))) return;
  let expected, stored;
  lines.forEach((line,j)=>{
    const keys = new Set((line.toLowerCase().match(/[a-z]+/g)||[]).filter(w=>schema.names.includes(w)));
    const [a,b] = line.match(/[0-9]+/g);
    if (keys.size===1 && keys.has(schema.names[slot])) {
      if (a===original.id) expected=b;
      if (b===original.id) expected=a;
    }
    if (entries[j].id===original.id && entries[j].field===field) stored=entries[j].code;
  });
  if (stored && stored===expected) return {word, field};
}

function transferField(weights, schema, line, external) {
  const words = line.toLowerCase().match(/[a-z]+/g) || [];
  if (words.some(w => schema.names.includes(w))) return;
  let best = -Infinity, match;
  for (const word of words) {
    if (schema.shared.includes(word)) continue;
    if (external) {
      const index = external.index.get(word);
      if (index !== undefined) {
        schema.fields.forEach((field, i) => {
          const score = external.scores[index*schema.fields.length+i];
          if (score > best) {best = score; match = {word, field};}
        });
      }
      continue;
    }
    wordScores(weights,schema,word).forEach((similarity, i) => {
      if (similarity > best) {
        best = similarity;
        match = {word, field:schema.fields[i]};
      }
    });
  }
  return match;
}

function run(weights, options, report) {
  const {prompt, memory, count, temp} = options;
  let seed = options.seed >>> 0;
  const start = performance.now(), model = new ByteModel(weights, memory, options.calibration);
  const bytes = new TextEncoder().encode(prompt), out = new Uint8Array(count);
  if (options.history) {
    for (const b of new TextEncoder().encode(options.history)) model.feed(b);
    model.continuations.startPrompt();
  }
  let scores;
  for (let i = 0; i < bytes.length; i++) scores = model.feed(bytes[i], i + 1 === bytes.length);
  const first = probabilities(scores, 1), evidence = model.continuations?.summary;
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
      report({top, evidence, done, bytes: i + 1, ms: performance.now() - start,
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
  const model = new ByteModel(reader, false), D = model.width;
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
function lookup(reader, statements, question, schema, encoder, external, method, previous="") {
  const lines = statements.split(/\r?\n/).filter(s => s.trim());
  if (!lines.length || lines.length > 24) throw Error("Use between 1 and 24 records.");
  const entries = lines.map(s => classify(reader, s, false));
  const original = classify(reader, question, true);
  const results = {reader:original};
  if (schema) {
    results.byte = transferField(encoder, schema, question) || original;
    if (method==="linked" && schema.names.length===3)
      results.linked = linkedField(encoder,schema,question,previous,lines,entries,original) || original;
    if (external) results.glove = transferField(encoder, schema, question, external) || original;
  }
  const choices = {};
  for (const [key, result] of Object.entries(results)) {
    let found = -1;
    entries.forEach(({id, field}, i) => {
      if (id === original.id && field === result.field) found = i;
    });
    choices[key] = {id:original.id, field:result.field, found, word:result.word};
  }
  const query = choices[method] || choices.reader;
  return {query, entries, choices, found:query.found};
}
let weights, reader, schema, external;
self.onmessage = event => {
  try {
    if (event.data.weights) {
      weights = unpack(event.data.weights);
      weights.readout = event.data.readout;
      if (event.data.reader) reader = unpack(event.data.reader);
      schema = event.data.schema;
      if (event.data.vectors) {
        const data = JSON.parse(event.data.vectors);
        const index = new Map();
        data.words.split(" ").forEach((w,i) => index.set(w,i));
        external = {index, scores:new Float32Array(binary(data.scores).buffer)};
      }
      self.postMessage({ready: true});
    } else if (event.data.question !== undefined) {
      try {
        self.postMessage({lookup:lookup(reader, event.data.records, event.data.question, schema, weights, external, event.data.method, event.data.previous)});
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
