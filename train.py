#!/usr/bin/env python3
"""Trains MoZo from scratch: a small GPT sized for an 8 GB card.

Needs:  pip install torch "tokenizers<1" numpy   (inside your venv; tokenizers 1.0 removed training)

Run these in order, in the folder with your text files:
  python3 train.py tok        trains the tokenizer on pretrain.txt and train.txt, writes tok.json
  python3 train.py pretrain   learns English from pretrain.txt, writes pre.pt (safe to stop and rerun, it resumes)
  python3 train.py chat       learns to talk like MoZo from train.txt, writes mozo.pt
  python3 train.py talk       chat with it in the terminal

Add --tiny to any step for a quick CPU smoke test with a toy model, and --steps N to change how long it trains.
"""
import math, random, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

TINY = "--tiny" in sys.argv
# Model size. About 30M parameters at the full setting.
VOCAB, CTX, N_LAYER, N_HEAD, N_EMBD = (512, 64, 2, 2, 64) if TINY else (8192, 512, 8, 8, 512)
BATCH, ACCUM = (8, 1) if TINY else (32, 2)       # tokens per step = BATCH * ACCUM * CTX
PRE_STEPS, CHAT_STEPS = (30, 20) if TINY else (6000, 600)
if "--steps" in sys.argv: PRE_STEPS = CHAT_STEPS = int(sys.argv[sys.argv.index("--steps") + 1])   # override the step count
PRE_LR, CHAT_LR = 6e-4, 1e-4
NAME, END = "MoZo", "<|end|>"
here = Path(__file__).parent
TOKF = here / ("tok.tiny.json" if TINY else "tok.json")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(7); random.seed(7)

# ---------------------------------------------------------------- tokenizer
def tok_train():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[END], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train([str(here / "pretrain.txt"), str(here / "train.txt")], tr)
    tok.save(str(TOKF)); print("tokenizer saved, vocab", tok.get_vocab_size())

def load_tok(): return Tokenizer.from_file(str(TOKF))

# ---------------------------------------------------------------- data
# Pretraining reads one long stream of tokens. Chat training also carries a mask, so the model
# is graded only on MoZo's replies and never learns to write the user's lines.
def encode_file(path, tok):
    """Encode a big text file in pieces and cache it as uint16 (the vocab is under 65k).
    The cache is reused, so delete the .bin files if you rebuild the text."""
    cache = here / (Path(path).stem + (".tiny" if TINY else "") + ".bin")
    if cache.exists(): return np.fromfile(cache, dtype=np.uint16)
    text, parts, step = Path(path).read_text(), [], 2_000_000
    for i in range(0, len(text), step):
        parts.append(np.array(tok.encode(text[i:i + step]).ids, dtype=np.uint16))
    arr = np.concatenate(parts); arr.tofile(cache); return arr

def enc_line(tok, role, text):
    """One chat line as (ids, mask). Only MoZo's words and the newline count toward the loss."""
    if role == "User": ids = tok.encode(f"User: {text}\n").ids; return ids, [0] * len(ids)
    a, b = tok.encode(f"{NAME}:").ids, tok.encode(f" {text}\n").ids
    return a + b, [0] * len(a) + [1] * len(b)

def chat_data(tok, path):
    ids, mask, end = [], [], tok.token_to_id(END)
    for convo in Path(path).read_text().strip().split("\n\n")[:300 if TINY else None]:
        for line in convo.split("\n"):
            role, _, text = line.partition(": ")
            i, m = enc_line(tok, role, text); ids += i; mask += m
        ids.append(end); mask.append(0)
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)

def batch(data, mask=None):
    # Random windows of CTX tokens. y is x shifted by one, because the model predicts the next token.
    ix = np.random.randint(0, len(data) - CTX - 1, BATCH)
    x = torch.from_numpy(np.stack([data[i:i + CTX] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + CTX] for i in ix]).astype(np.int64))
    if mask is not None:                         # ignore targets that are not MoZo's words
        m = torch.from_numpy(np.stack([mask[i + 1:i + 1 + CTX] for i in ix]))
        y = y.masked_fill(m == 0, -100)
    return x.to(dev), y.to(dev)

# ---------------------------------------------------------------- model
# One transformer block: attention lets each token look at earlier ones, then a small feed-forward
# net processes each token on its own. LayerNorm comes before each part (pre-LN), which trains
# more steadily at this size than putting it after.
class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        s.qkv, s.proj = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False), nn.Linear(N_EMBD, N_EMBD, bias=False)
        s.up, s.down = nn.Linear(N_EMBD, 4 * N_EMBD, bias=False), nn.Linear(4 * N_EMBD, N_EMBD, bias=False)
        s.drop = nn.Dropout(0.1)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, N_HEAD, C // N_HEAD).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + s.drop(s.proj(a))
        return x + s.drop(s.down(F.gelu(s.up(s.n2(x)))))

# Token and position embeddings, a stack of blocks, then a final layer turns each position into
# scores over the vocabulary. The output layer shares weights with the token embedding (tied).
class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok, s.pos = nn.Embedding(VOCAB, N_EMBD), nn.Embedding(CTX, N_EMBD)
        s.blocks, s.norm = nn.ModuleList(Block() for _ in range(N_LAYER)), nn.LayerNorm(N_EMBD)
        s.head = nn.Linear(N_EMBD, VOCAB, bias=False); s.head.weight = s.tok.weight   # tied, saves 4M parameters
        s.apply(s._init)
    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, 0, 0.02)
    def forward(s, x, y=None):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks: h = b(h)
        logits = s.head(s.norm(h))
        return logits, (F.cross_entropy(logits.view(-1, VOCAB), y.view(-1), ignore_index=-100) if y is not None else None)

# ---------------------------------------------------------------- training
def lr_at(step, total, peak):
    """Short warmup, then cosine down to a tenth of the peak."""
    warm = max(1, total // 50)
    if step < warm: return peak * (step + 1) / warm
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))

# Pretraining and chat tuning share this loop. Gradients are added up over ACCUM small batches so a
# 8 GB card can train with a bigger effective batch. bf16 halves memory use, and clipping the
# gradient norm to 1.0 stops one bad batch from wrecking the weights.
def run(name, train, val, steps, peak, start=None):
    """Shared loop. train/val are (data, mask) pairs. Saves name.pt every eval and resumes from it."""
    model, ckpt, step = GPT().to(dev), here / f"{name}{'.tiny' if TINY else ''}.pt", 0
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(.9, .95), weight_decay=0.1)
    if ckpt.exists():
        c = torch.load(ckpt, map_location=dev); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step = c["step"]
        print(f"resuming {ckpt.name} at step {step}")
    elif start:
        model.load_state_dict(torch.load(start, map_location=dev)["model"]); print(f"starting from {Path(start).name}")
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda"))
    t0, s0 = time.time(), step
    while step < steps:
        for g in opt.param_groups: g["lr"] = lr_at(step, steps, peak)
        model.train()
        for _ in range(ACCUM):
            x, y = batch(*train)
            with amp: loss = model(x, y)[1] / ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % (10 if TINY else 250) == 0 or step == steps:
            model.eval()
            with torch.no_grad(), amp: vl = sum(model(*batch(*val))[1].item() for _ in range(10)) / 10
            rate = (step - s0) * BATCH * ACCUM * CTX / (time.time() - t0 + 1e-9)
            print(f"step {step}/{steps}  val loss {vl:.3f}  {rate / 1e3:.0f}k tokens/s  {time.time() - t0:.0f}s")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt)
    return ckpt

def pretrain():
    tok = load_tok()
    tr, va = encode_file(here / "pretrain.txt", tok), encode_file(here / "pretrain_val.txt", tok)
    print(f"{len(tr) / 1e6:.1f}M training tokens")
    run("pre", (tr, None), (va, None), PRE_STEPS, PRE_LR)

def chat():
    tok = load_tok()
    tr, va = chat_data(tok, here / "train.txt"), chat_data(tok, here / "val.txt")
    run("mozo", tr, va, CHAT_STEPS, CHAT_LR, start=here / f"pre{'.tiny' if TINY else ''}.pt")

# ---------------------------------------------------------------- talking
@torch.no_grad()
def reply(model, tok, lines, user_text, temp=0.8, top_k=40, max_new=80):
    # Generates one line token by token. Lower temp is safer and more repetitive, top_k keeps only
    # the 40 likeliest next tokens so rare nonsense can't be picked.
    max_new = min(max_new, CTX // 2)
    lines.append(enc_line(tok, "User", user_text)[0])
    while len(lines) > 1 and sum(map(len, lines)) > CTX - max_new - 8: lines.pop(0)   # forget the oldest lines
    ids = [i for l in lines for i in l] + tok.encode(f"{NAME}:").ids
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids[-CTX:]], device=dev)
        logits = model(x)[0][0, -1] / temp
        v, _ = torch.topk(logits, top_k); logits[logits < v[-1]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1).item()
        ids.append(nxt); out.append(nxt)
        if "\n" in tok.decode(out) or nxt == tok.token_to_id(END): break
    text = tok.decode(out).split("\n")[0].strip()
    lines.append(enc_line(tok, NAME, text)[0])
    return text

def talk():
    tok, model = load_tok(), GPT().to(dev)
    model.load_state_dict(torch.load(here / f"mozo{'.tiny' if TINY else ''}.pt", map_location=dev)["model"]); model.eval()
    lines = []
    print("type something, empty line to quit")
    while (t := input("you: ").strip()):
        print(f"{NAME}: {reply(model, tok, lines, t)}")

if __name__ == "__main__":
    steps = {"tok": tok_train, "pretrain": pretrain, "chat": chat, "talk": talk}
    cmd = next((a for a in sys.argv[1:] if a in steps), None)
    if not cmd: sys.exit(__doc__)
    steps[cmd]()
