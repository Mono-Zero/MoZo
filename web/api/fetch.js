// MoZoBot: reads one web page as plain text, only when a person asks for it in the MoZo chat.
//
// What it does: takes one link, checks robots.txt, downloads that single page, strips it down to
// text and sends the text back. The chat page then picks the sentences that match the question.
// What it never does: follow links, crawl, log, store, log in, solve CAPTCHAs, or keep anything.
// Deploy: this file lives in web/api/ and Vercel turns it into POST /api/fetch.

"use strict";
const http = require("http"), https = require("https"), dns = require("dns"), net = require("net");

// The user agent names the bot and points at a page that explains it (web/bot.html).
const SITE = process.env.VERCEL_PROJECT_PRODUCTION_URL || "localhost";
const UA = `MoZoBot/1.0 (+https://${SITE}/bot.html)`;
const TOKEN = "mozobot";            // the name site owners put in robots.txt
const LIMITS = { bytes: 1_000_000, robotsBytes: 500_000, ms: 8000, redirects: 3, text: 40_000 };

// A failure the chat page knows how to put into words. Anything unexpected becomes "error".
class Fail extends Error { constructor(why) { super(why); this.why = why } }

// ---- keeping the fetcher away from private networks ---------------------------------------------
// A "fetch any link" endpoint can be tricked into reading internal addresses (SSRF). So every address
// a name resolves to is checked, and the check happens inside the connection itself (see safeLookup)
// so a name can't show a public address first and a private one when we actually connect.
function v4Private(a) {
  const [p, q] = a.split(".").map(Number);
  return p === 0 || p === 10 || p === 127 || p >= 224
    || (p === 100 && q >= 64 && q <= 127)       // carrier-grade NAT
    || (p === 169 && q === 254)                 // link-local, includes cloud metadata services
    || (p === 172 && q >= 16 && q <= 31)
    || (p === 192 && (q === 168 || q === 0))
    || (p === 198 && (q === 18 || q === 19));
}
function isPrivate(ip) {
  if (net.isIPv4(ip)) return v4Private(ip);
  if (!net.isIPv6(ip)) return true;             // not an address we understand, so refuse
  ip = ip.toLowerCase();
  if (ip === "::" || ip === "::1") return true;
  let m = /^(?:::ffff:|::)(\d+\.\d+\.\d+\.\d+)$/.exec(ip);       // IPv4 hiding inside IPv6
  if (m) return v4Private(m[1]);
  m = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(ip);
  if (m) { const h = parseInt(m[1], 16), l = parseInt(m[2], 16); return v4Private(`${h >> 8}.${h & 255}.${l >> 8}.${l & 255}`) }
  return /^(f[cd]|fe[89ab]|ff|64:ff9b|2002:|100:|2001:0?:|2001:db8)/.test(ip);
}

// Used by the HTTP client in place of its normal name lookup. Refuses if ANY address is private.
function safeLookup(host, opts, cb) {
  dns.lookup(host, { all: true }, (err, addrs) => {
    if (err) return cb(err);
    if (!addrs.length || addrs.some(a => isPrivate(a.address))) return cb(Object.assign(new Error("blocked"), { code: "BLOCKED" }));
    if (opts && opts.all) return cb(null, addrs);
    cb(null, addrs[0].address, addrs[0].family);
  });
}
const DEFAULT = { lookup: safeLookup, ports: [80, 443], isPrivate };

// Only plain web links to ordinary public host names on the normal ports.
function checkUrl(raw, cfg) {
  let u;
  try { u = new URL(raw) } catch { throw new Fail("bad") }
  if (u.protocol !== "http:" && u.protocol !== "https:") throw new Fail("bad");
  if (u.username || u.password) throw new Fail("bad");
  const port = u.port ? Number(u.port) : u.protocol === "https:" ? 443 : 80;
  if (!cfg.ports.includes(port)) throw new Fail("bad");
  const host = u.hostname.replace(/^\[|\]$/g, "");
  if (net.isIP(host)) { if (cfg.isPrivate(host)) throw new Fail("bad") }     // address typed straight in
  else if (!host.includes(".")) throw new Fail("bad");                       // "localhost", "intranet"
  return u;
}

// ---- one HTTP request, with size and time limits --------------------------------------------------
function getOnce(u, cfg, maxBytes, deadline) {
  return new Promise((resolve, reject) => {
    const left = deadline - Date.now();
    if (left <= 0) return reject(new Fail("error"));
    const chunks = []; let size = 0, truncated = false, settled = false, req;
    const settle = (err, val) => {
      if (settled) return; settled = true; clearTimeout(timer);
      if (err) { try { req.destroy() } catch {} reject(err instanceof Fail ? err : new Fail(err.code === "BLOCKED" ? "bad" : "error")) } else resolve(val);
    };
    const timer = setTimeout(() => settle(new Fail("error")), left);       // covers slow trickling servers too
    req = (u.protocol === "https:" ? https : http).request(u, {
      method: "GET", lookup: cfg.lookup, timeout: left,
      headers: { "User-Agent": UA, "Accept": "text/html,text/plain;q=0.9", "Accept-Encoding": "identity" },
    }, res => {
      res.on("data", c => {
        if (settled) return;
        size += c.length;
        if (size > maxBytes) {                  // a huge page: keep the first part and stop downloading
          chunks.push(c.subarray(0, c.length - (size - maxBytes))); truncated = true; res.destroy();
          settle(null, { status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) });
        } else chunks.push(c);
      });
      res.on("end", () => settle(null, { status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) }));
      res.on("close", () => { if (!res.complete && !truncated) settle(new Fail("error")) });
      res.on("error", e => settle(e));
    });
    req.on("timeout", () => settle(new Fail("error")));
    req.on("error", e => settle(e));
    req.end();
  });
}

// Follows redirects by hand so each new address goes through the same checks. onHop runs before
// every page request, which is where the robots.txt check happens.
async function getFollowing(start, cfg, maxBytes, deadline, onHop) {
  let u = checkUrl(start, cfg);
  for (let hop = 0; hop <= LIMITS.redirects; hop++) {
    if (onHop) await onHop(u);
    const r = await getOnce(u, cfg, maxBytes, deadline);
    if ([301, 302, 303, 307, 308].includes(r.status) && r.headers.location) { u = checkUrl(new URL(r.headers.location, u).href, cfg); continue }
    return { ...r, url: u };
  }
  throw new Fail("error");
}

// ---- robots.txt -------------------------------------------------------------------------------------
// Rules for MoZoBot win. If there are none, rules for * apply. The longest matching rule decides, and
// Allow beats Disallow when they are the same length (this is how the robots.txt standard works).
function robotsRx(pat) {
  const end = pat.endsWith("$");
  const body = (end ? pat.slice(0, -1) : pat).replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*");
  return new RegExp("^" + body + (end ? "$" : ""));
}
function allowed(txt, path) {
  const groups = []; let cur = null, lastUA = false;
  for (let line of txt.split(/\r?\n/)) {
    line = line.replace(/#.*/, "").trim();
    const i = line.indexOf(":"); if (i < 0) continue;
    const key = line.slice(0, i).trim().toLowerCase(), val = line.slice(i + 1).trim();
    if (key === "user-agent") {
      if (!cur || !lastUA) { cur = { agents: [], rules: [] }; groups.push(cur) }    // consecutive agent lines share rules
      cur.agents.push(val.toLowerCase()); lastUA = true;
    } else if ((key === "allow" || key === "disallow") && cur) {
      lastUA = false;
      if (val) cur.rules.push({ allow: key === "allow", pat: val });               // an empty Disallow allows everything
    } else if (key !== "user-agent") lastUA = false;
  }
  let mine = groups.filter(g => g.agents.includes(TOKEN));
  if (!mine.length) mine = groups.filter(g => g.agents.includes("*"));
  let best = null;
  for (const g of mine) for (const r of g.rules) {
    if (!robotsRx(r.pat).test(path)) continue;
    if (!best || r.pat.length > best.pat.length || (r.pat.length === best.pat.length && r.allow)) best = r;
  }
  return !best || best.allow;
}
async function robotsGate(u, cfg, deadline) {
  let r;
  try { r = await getFollowing(new URL("/robots.txt", u.origin).href, cfg, LIMITS.robotsBytes, deadline) }
  catch (e) { throw e instanceof Fail && e.why === "bad" ? e : new Fail("error") }      // can't read the rules, so don't fetch
  if (r.status === 429) throw new Fail("rate");
  if (r.status >= 500) throw new Fail("error");
  if (r.status >= 200 && r.status < 300 && !allowed(r.body.toString("utf8"), u.pathname + u.search)) throw new Fail("robots");
  // Other 4xx means the site has no robots.txt, which the standard treats as "everything is allowed".
}

// ---- turning a page into text -----------------------------------------------------------------------
// A single pass over the HTML (no heavy regexes, so a hostile page can't make this slow). Menus,
// scripts, forms and footers are dropped, and block tags become line breaks so sentences stay apart.
const SKIP = new Set(["script", "style", "noscript", "svg", "template", "nav", "footer", "header", "aside", "form", "iframe", "head"]);
const BLOCK = new Set(["p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "section", "article", "blockquote", "pre", "main"]);
const NAMED = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ", ndash: "-", mdash: "-", rsquo: "'", lsquo: "'", ldquo: '"', rdquo: '"', hellip: "..." };
const decode = s => s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
  if (e[0] === "#") { const n = e[1].toLowerCase() === "x" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10); return n > 0 && n < 0x110000 ? String.fromCodePoint(n) : " " }
  return NAMED[e.toLowerCase()] ?? m;
});
const tidy = s => s.replace(/\[(?:\d{1,3}|edit|citation needed|note \d+)\]/gi, "").split("\n")
  .map(l => l.replace(/\s+/g, " ").trim().replace(/:$/, "").trim()).filter(Boolean).join("\n");

// Finds the ">" that really ends a tag. A ">" inside a quoted attribute value doesn't count: Wikipedia, for
// one, stores whole templates in attributes, and ending the tag early dumps that junk into the page text.
// A quote only opens a value right after "=", and one that never closes falls back to the first ">".
const SPECIAL = /["'>]/g;
function tagEnd(html, lt, gone) {
  let p = lt + 1;
  for (;;) {
    SPECIAL.lastIndex = p;
    const m = SPECIAL.exec(html);
    if (!m) return -1;
    if (m[0] === ">") return m.index;
    if (html[m.index - 1] !== "=" || gone[m[0]]) { p = m.index + 1; continue }
    const close = html.indexOf(m[0], m.index + 1);
    if (close < 0) { gone[m[0]] = true; return html.indexOf(">", lt) }       // remembered, so this never rescans the page
    p = close + 1;
  }
}

function toText(html) {
  let i = 0, skip = null, depth = 0, title = "", inTitle = false, buf = "";
  const n = html.length, gone = {};
  while (i < n) {
    const lt = html.indexOf("<", i), end = lt < 0 ? n : lt;
    if (end > i) { const t = html.slice(i, end); if (inTitle) title += t; else if (!skip) buf += t }     // the title lives inside <head>, which is otherwise skipped
    if (lt < 0) break;
    if (html.startsWith("<!--", lt)) { const e = html.indexOf("-->", lt + 4); i = e < 0 ? n : e + 3; continue }
    const gt = tagEnd(html, lt, gone);
    if (gt < 0) break;
    const m = /^<(\/?)([a-zA-Z][a-zA-Z0-9]*)/.exec(html.slice(lt, lt + 24));
    i = gt + 1;
    if (!m) continue;                              // <!doctype>, stray "<" and similar
    const closing = m[1] === "/", name = m[2].toLowerCase();
    if (name === "title") { inTitle = !closing; continue }
    if (skip) {
      if (skip === "head" && !closing && name === "body") skip = null;      // some pages never close </head>
      else if (name === skip) { depth += closing ? -1 : 1; if (depth <= 0) skip = null }
      continue;
    }
    if (!closing && SKIP.has(name) && html[gt - 1] !== "/") { skip = name; depth = 1; continue }
    if (BLOCK.has(name)) buf += "\n";
    else if (closing && name === "th") buf += ": ";          // keeps an infobox label with its value ("Developer: ...")
    else if (closing && name === "td") buf += " ";
  }
  return { title: tidy(decode(title)).replace(/\n/g, " "), text: tidy(decode(buf)) };
}

// Pages that are really a CAPTCHA, a bot check or a login wall. They are reported as blocked, not read.
const looksBlocked = t => t.length < 1500 && /(captcha|verify you are (a )?human|just a moment|checking your browser|access denied|enable javascript|are you a robot|sign in to continue|log in to continue)/i.test(t);

// ---- the whole job ------------------------------------------------------------------------------------
async function fetchPage(raw, cfg = DEFAULT, deadline = Date.now() + LIMITS.ms) {
  const r = await getFollowing(raw, cfg, LIMITS.bytes, deadline, u => robotsGate(u, cfg, deadline));
  if (r.status === 429) throw new Fail("rate");
  if ([401, 403, 407, 451].includes(r.status)) throw new Fail("blocked");
  if (r.status === 404 || r.status === 410) throw new Fail("missing");
  if (r.status < 200 || r.status >= 300) throw new Fail("error");
  const ct = String(r.headers["content-type"] || "").toLowerCase();
  if (!/^(text\/html|text\/plain|application\/xhtml\+xml)/.test(ct)) throw new Fail("type");
  let s;
  try { s = new TextDecoder((/charset=["']?([\w-]+)/.exec(ct) || [])[1] || "utf-8").decode(r.body) } catch { s = r.body.toString("utf8") }
  const page = ct.startsWith("text/plain") ? { title: "", text: tidy(s) } : toText(s);
  if (looksBlocked(page.text)) throw new Fail("blocked");
  if (page.text.length < 40) throw new Fail("error");
  return { ok: true, title: page.title.slice(0, 200), text: page.text.slice(0, LIMITS.text), url: r.url.href };
}

// ---- the endpoint ----------------------------------------------------------------------------------------
// POST with a JSON body {"u": "https://..."}. The link travels in the body, not the URL, so it stays
// out of request logs. Requiring JSON means other websites can't trigger it from a browser (the
// browser would need CORS permission first, and this never grants any).
module.exports = async (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("X-Content-Type-Options", "nosniff");
  const send = (code, obj) => { res.statusCode = code; res.end(JSON.stringify(obj)) };
  const site = req.headers["sec-fetch-site"];
  if (req.method !== "POST") return send(405, { ok: false, why: "bad" });
  if (site && site !== "same-origin" && site !== "none") return send(403, { ok: false, why: "bad" });
  if (!/^application\/json/i.test(req.headers["content-type"] || "")) return send(415, { ok: false, why: "bad" });
  let body = req.body;
  if (typeof body === "string") { try { body = JSON.parse(body) } catch { body = null } }
  const u = body && typeof body.u === "string" ? body.u.trim() : "";
  if (!u || u.length > 2000) return send(400, { ok: false, why: "bad" });
  try { send(200, await fetchPage(u)) }
  catch (e) { send(200, { ok: false, why: e instanceof Fail ? e.why : "error" }) }
};
module.exports._t = { isPrivate, allowed, toText, fetchPage, checkUrl, getFollowing, Fail, safeLookup, LIMITS, UA };
