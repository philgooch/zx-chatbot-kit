"""Step 3 (48K): train the looped model in full precision (fp48.pt): one transformer block run four times with
the same weights (the MacroStories design), with a value residual, rotary positions, RMS norm, SwiGLU, and a
whole-word vocabulary whose matrix doubles as the output layer.
Usage: python3 train48.py MINUTES [MAXWORDS]
MAXWORDS caps the vocabulary to fit in memory: every word the answers use is kept, then the commonest
question words. Words that are left out become the "unknown" token."""
import sys, json, re, time, collections, math, random, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
mins = float(sys.argv[1]); maxw = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9; name = 'fp'; D, H = 32, 48
LOOPS, HD, NQ = 4, 16, D // 16
L = [json.loads(l) for l in open('corpus.jsonl')]
random.Random(0).shuffle(L); val = L[:300]; L = L[300:]
tok = lambda s: re.findall(r"[a-z0-9']+|[^\sa-z0-9']", s.lower())
cnt = collections.Counter(w for q, a in L[:100000] for w in tok(q) + tok(a))
inans = set(w for q, a in L[:100000] for w in tok(a))
ws = sorted((w for w, n in cnt.items() if n >= 20), key=lambda w: (w not in inans, -cnt[w], w))   # words seen at least 20 times,
vocab = ['<pad>', '<s>', '</s>', '<sep>', '<unk>'] + sorted(ws[:maxw - 5])                         # answer words first
ix = {w: i for i, w in enumerate(vocab)}
enc = lambda s: [ix.get(w, 4) for w in tok(s)]
SEP = 3
V = len(vocab)
def seq(q, a): return [1] + enc(q) + [SEP] + enc(a) + [2]

class Loop(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Parameter(torch.randn(V, D) * .02)
        s.q = nn.Linear(D, NQ * HD, bias=False); s.k = nn.Linear(D, HD, bias=False); s.v = nn.Linear(D, HD, bias=False)
        s.o = nn.Linear(NQ * HD, D, bias=False); s.w1 = nn.Linear(D, H, bias=False); s.w3 = nn.Linear(D, H, bias=False)
        s.w2 = nn.Linear(H, D, bias=False); s.an = nn.Parameter(torch.ones(D)); s.fn = nn.Parameter(torch.ones(D)); s.nn_ = nn.Parameter(torch.ones(D))
        s.lam = nn.Parameter(torch.full((LOOPS,), .5))
        for m in (s.o, s.w2): nn.init.normal_(m.weight, 0, .02 / math.sqrt(2 * LOOPS))
    def forward(s, t):
        B, T = t.shape; x = s.emb[t]
        fr = 1 / (10000 ** (torch.arange(0, HD, 2).float() / HD)); an = torch.outer(torch.arange(T).float(), fr)[:, None, :]; c, si = an.cos(), an.sin()
        def rope(z): a, b = z[..., 0::2], z[..., 1::2]; return torch.stack((a * c - b * si, a * si + b * c), -1).flatten(-2)
        nrm = lambda z, g: z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-5) * g
        v1 = None
        for p in range(LOOPS):
            h = nrm(x, s.an)
            q = rope(s.q(h).view(B, T, NQ, HD)).transpose(1, 2); k = rope(s.k(h).view(B, T, 1, HD)).transpose(1, 2); v = s.v(h).view(B, T, 1, HD).transpose(1, 2)
            if v1 is None: v1 = v
            else: v = s.lam[p] * v + (1 - s.lam[p]) * v1          # value residual on passes 2 to 4
            a = F.scaled_dot_product_attention(q, k.expand(-1, NQ, -1, -1), v.expand(-1, NQ, -1, -1), is_causal=True)
            x = x + s.o(a.transpose(1, 2).reshape(B, T, NQ * HD))
            h = nrm(x, s.fn); x = x + s.w2(F.silu(s.w1(h)) * s.w3(h))
        return nrm(x, s.nn_) @ s.emb.T

m = Loop(); P = sum(p.numel() for p in m.parameters())
print(f'{name}: vocab {V}, dim {D}, ffn {H}, params {P:,} (embeddings {V*D:,}); 4-bit weights {P//2:,} bytes', flush=True)
S = [seq(q, a) for q, a in L if len(seq(q, a)) <= 64]
X = torch.zeros(len(S), 64, dtype=torch.long)
for i, t in enumerate(S): X[i, :len(t)] = torch.tensor(t)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(.9, .95), weight_decay=.01)
t0 = time.time(); step = 0; g = torch.Generator().manual_seed(1)
while time.time() - t0 < mins * 60:
    f = min(1, (step + 1) / 200) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (mins * 60)))))
    for gr in opt.param_groups: gr['lr'] = 3e-3 * f
    b = X[torch.randint(len(X), (64,), generator=g)]; b = b[:, :int((b != 0).sum(1).max())]
    lo = m(b[:, :-1]); y = b[:, 1:]; sep = (b[:, :-1] == SEP).long().cumsum(1) > 0; w = (y != 0).float() * (.2 + .8 * sep.float())
    loss = (F.cross_entropy(lo.flatten(0, 1), y.flatten(), reduction='none') * w.flatten()).sum() / w.sum()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1
    if step % 500 == 0: print(name, step, int(time.time() - t0), 'loss %.3f' % loss.item(), flush=True)

torch.save(dict(sd=m.state_dict(), vocab=vocab, D=D, H=H), 'fp48.pt'); print('saved fp48.pt after', step, 'steps')
