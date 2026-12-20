"use strict";
// MoZo runtime. Runs the exported model in a web worker, so typing never freezes the page.
// No libraries: a byte-level BPE tokenizer plus the same GPT that train.py defines, in plain JS.
// build_page.py pastes this file into the page. In a worker it listens for messages (bottom of file).

const RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;   // same split as GPT-2 / train.py

// ---- tokenizer ------------------------------------------------------------------------------------
// Byte-level BPE shows every byte as a printable character. These tables translate both ways.
const B2U = [], U2B = new Map();
{
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  for (let b = 0, n = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++) }
  bs.forEach((b, i) => { B2U[b] = String.fromCharCode(cs[i]); U2B.set(cs[i], b) });
}

let M = null;   // the loaded model: weights, tokenizer tables, and the running cache

function bpe(chars) {
  // Merge the best-ranked neighbouring pair again and again until none of the pairs is a known merge.
  let w = chars;
  while (w.length > 1) {
    let best = -1, rank = Infinity;
    for (let i = 0; i < w.length - 1; i++) {
      const r = M.rank.get(w[i] + " " + w[i + 1]);
      if (r !== undefined && r < rank) { rank = r; best = i }
    }
    if (best < 0) break;
    const a = w[best], b = w[best + 1], n = [];
    for (let i = 0; i < w.length; i++) {
      if (i < w.length - 1 && w[i] === a && w[i + 1] === b) { n.push(a + b); i++ } else n.push(w[i]);
    }
    w = n;
  }
  return w;
}

function encode(text) {
  const ids = [], enc = new TextEncoder();
  for (const m of text.matchAll(RE)) {
    const key = m[0];
    let got = M.cache.get(key);
    if (!got) {
      got = bpe([...enc.encode(key)].map(b => B2U[b])).map(t => M.vocab.get(t)).filter(i => i !== undefined);
      if (M.cache.size < 5000) M.cache.set(key, got);
    }
    for (const i of got) ids.push(i);
  }
  return ids;
}

// ---- the network ----------------------------------------------------------------------------------
function ln(x, w, b, out, n) {
  let m = 0, v = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d }
  const r = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) * r * w[i] + b[i];
}

// out = W x, where W is stored as 8-bit rows and each row has its own scale.
function matvec(W, x, out) {
  const q = W.q, s = W.s, rows = W.r, cols = W.c;
  for (let o = 0, p = 0; o < rows; o++) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < cols; i += 4, p += 4) { a += q[p] * x[i]; b += q[p + 1] * x[i + 1]; c += q[p + 2] * x[i + 2]; d += q[p + 3] * x[i + 3] }
    out[o] = (a + b + c + d) * s[o];
  }
}

function erf(x) {   // 1.5e-7 accurate, plenty for GELU
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + .3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x));
}

// Feed one token at one position, using the saved keys and values for everything before it.
// Only the token we need a prediction for pays for the 8192-way output layer.
function step(tokId, pos, wantLogits) {
  const { dim: C, heads: H, layers: NL } = M.cfg, hd = C / H, inv = 1 / Math.sqrt(hd), S = M.s;
  const te = M.tok, pe = M.pos, x = S.x;
  for (let i = 0; i < C; i++) x[i] = te.q[tokId * C + i] * te.s[tokId] + pe.q[pos * C + i] * pe.s[pos];
  for (let l = 0; l < NL; l++) {
    const B = M.blocks[l], kc = S.kc[l], vc = S.vc[l];
    ln(x, B.n1w, B.n1b, S.h, C);
    matvec(B.qkv, S.h, S.qkv);
    for (let i = 0; i < C; i++) { kc[pos * C + i] = S.qkv[C + i]; vc[pos * C + i] = S.qkv[2 * C + i] }
    for (let h = 0; h < H; h++) {
      const o = h * hd; let mx = -Infinity;
      for (let j = 0; j <= pos; j++) {
        let d = 0; const ko = j * C + o;
        for (let i = 0; i < hd; i++) d += S.qkv[o + i] * kc[ko + i];
        S.sc[j] = d * inv; if (S.sc[j] > mx) mx = S.sc[j];
      }
      let sum = 0;
      for (let j = 0; j <= pos; j++) { S.sc[j] = Math.exp(S.sc[j] - mx); sum += S.sc[j] }
      for (let i = 0; i < hd; i++) S.att[o + i] = 0;
      for (let j = 0; j <= pos; j++) {
        const p = S.sc[j] / sum, vo = j * C + o;
        for (let i = 0; i < hd; i++) S.att[o + i] += p * vc[vo + i];
      }
    }
    matvec(B.proj, S.att, S.h);
    for (let i = 0; i < C; i++) x[i] += S.h[i];
    ln(x, B.n2w, B.n2b, S.h, C);
    matvec(B.up, S.h, S.u);
    for (let i = 0; i < 4 * C; i++) S.u[i] = .5 * S.u[i] * (1 + erf(S.u[i] / Math.SQRT2));
    matvec(B.down, S.u, S.h);
    for (let i = 0; i < C; i++) x[i] += S.h[i];
  }
  if (!wantLogits) return null;
  ln(x, M.nw, M.nb, S.h, C);
  matvec(M.tok, S.h, S.logits);       // the output layer shares its weights with the token table
  return S.logits;
}

// ---- setup ----------------------------------------------------------------------------------------
function init(man, buf) {
  const c = man.cfg, T = {};
  for (const [k, v] of Object.entries(man.tensors)) {
    const n = v.s.reduce((a, b) => a * b, 1);
    T[k] = v.t === "i8" ? new Int8Array(buf, v.o, n) : new Float32Array(buf, v.o, n);
  }
  const mat = name => ({ q: T[name], s: T[name + ".s"], r: man.tensors[name].s[0], c: man.tensors[name].s[1] });
  M = { cfg: c, gen: man.gen, end: man.end, name: man.name, tok: mat("tok.weight"), pos: mat("pos.weight"),
        nw: T["norm.weight"], nb: T["norm.bias"], blocks: [], cache: new Map(), ids: [],
        vocab: new Map(man.vocab.map((t, i) => [t, i])), rank: new Map(man.merges.map((m, i) => [m, i])) };
  for (let l = 0; l < c.layers; l++) {
    const p = `blocks.${l}.`;
    M.blocks.push({ n1w: T[p + "n1.weight"], n1b: T[p + "n1.bias"], n2w: T[p + "n2.weight"], n2b: T[p + "n2.bias"],
                    qkv: mat(p + "qkv.weight"), proj: mat(p + "proj.weight"), up: mat(p + "up.weight"), down: mat(p + "down.weight") });
  }
  // Bytes behind each token, so generated ids can be turned back into text.
  M.bytes = man.vocab.map(t => { const b = []; for (const ch of t) { const v = U2B.get(ch.charCodeAt(0)); if (v === undefined) return []; b.push(v) } return b });
  const C = c.dim;
  M.s = { x: new Float32Array(C), h: new Float32Array(C), qkv: new Float32Array(3 * C), att: new Float32Array(C), u: new Float32Array(4 * C),
          sc: new Float32Array(c.ctx), logits: new Float32Array(c.vocab),
          kc: Array.from({ length: c.layers }, () => new Float32Array(c.ctx * C)), vc: Array.from({ length: c.layers }, () => new Float32Array(c.ctx * C)) };
}

// ---- talking --------------------------------------------------------------------------------------
// lines is the whole chat so far: [{ who: "user" | "bot", text }]. The model's saved keys and values are
// reused for whatever part of the chat it has already read, so each turn only pays for the new words.
function prompt(lines) {
  const { ctx } = M.cfg, room = ctx - M.gen.max_new - 8;
  const enc = lines.map(l => l.who === "user" ? encode(`User: ${l.text}\n`) : [...encode(`${M.name}:`), ...encode(` ${l.text}\n`)]);
  const tail = encode(`${M.name}:`);
  // Forget the oldest lines, four exchanges at a time, so the start of the prompt stays put between turns.
  let from = 0;
  const size = f => enc.slice(f).reduce((a, e) => a + e.length, 0) + tail.length;
  while (from < enc.length - 1 && size(from) > room) from += 8;
  return enc.slice(Math.min(from, enc.length - 1)).flat().concat(tail);
}

function generate(lines, opt = {}) {
  const ids = prompt(lines), g = { ...M.gen, ...opt }, { ctx } = M.cfg;
  let p = 0;
  while (p < ids.length && p < M.ids.length && M.ids[p] === ids[p]) p++;
  p = Math.min(p, ids.length - 1);                 // always re-run the last token, it gives the first prediction
  M.ids = ids.slice(0, p);
  let logits = null;
  for (let i = p; i < ids.length; i++) { logits = step(ids[i], i, i === ids.length - 1); M.ids.push(ids[i]) }
  const out = [];
  for (let n = 0; n < g.max_new; n++) {
    const next = sample(logits, g.temp, g.topk);
    M.ids.push(next);
    if (next === M.end) break;
    for (const b of M.bytes[next]) out.push(b);
    if (out.includes(10) || M.ids.length >= ctx) break;
    logits = step(next, M.ids.length - 1, true);
  }
  return new TextDecoder().decode(new Uint8Array(out)).split("\n")[0].trim();
}

function sample(logits, temp, k) {
  // Keep the k biggest scores in a small sorted list (much cheaper than sorting all 8192).
  k = Math.min(k, logits.length);
  const ti = new Int32Array(k), tv = new Float32Array(k).fill(-Infinity);
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (v <= tv[k - 1]) continue;
    let j = k - 1;
    while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j-- }
    tv[j] = v; ti[j] = i;
  }
  const w = Array.from(tv, v => Math.exp((v - tv[0]) / temp));
  let r = Math.random() * w.reduce((a, b) => a + b, 0);
  for (let i = 0; i < k; i++) if ((r -= w[i]) <= 0) return ti[i];
  return ti[0];
}

// For checking against PyTorch: the prediction after these ids, with nothing cached.
function logitsFor(ids) {
  M.ids = [];
  let l = null;
  ids.forEach((t, i) => { l = step(t, i, i === ids.length - 1) });
  return Float32Array.from(l);
}

// ---- worker wiring --------------------------------------------------------------------------------
async function load(base, progress) {
  const r = await fetch(base + "mozo.json", { cache: "no-cache" });
  if (!r.ok) throw new Error("no model files");
  const man = await r.json(), buf = new ArrayBuffer(man.size), u8 = new Uint8Array(buf);
  let off = 0, last = 0;
  for (const f of man.shards) {
    const s = await fetch(base + f);
    if (!s.ok) throw new Error("missing " + f);
    const rd = s.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      u8.set(value, off); off += value.length;
      if (off / man.size - last > .01) { last = off / man.size; progress(last) }
    }
  }
  if (off !== man.size) throw new Error("model download was cut short");
  init(man, buf);
}

if (typeof module !== "undefined") module.exports = { init, encode, generate, logitsFor, step, prompt, get M() { return M } };
else if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = async e => {
    const m = e.data;
    if (m.t === "init") {
      try { await load(m.base, p => self.postMessage({ t: "progress", p })); self.postMessage({ t: "ready" }) }
      catch (err) { self.postMessage({ t: "fail", msg: String(err) }) }
    } else if (m.t === "reply") {
      let text = null;
      try { text = generate(m.lines, m.opt) } catch (err) { text = null }
      self.postMessage({ t: "reply", id: m.id, text });
    }
  };
}
