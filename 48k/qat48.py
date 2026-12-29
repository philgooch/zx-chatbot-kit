"""Step 5 (48K): measure the number ranges, then retrain with 4-bit weights, copying the full-precision model.
Usage: python3 qat48.py ROUND MINUTES      (round 1 starts from fp48.pt; later rounds continue from q48_ROUND-1.pt)"""
import sys, json, os, time, random, numpy as np, torch, torch.nn.functional as F
from model48 import *
torch.set_num_threads(2)
P, VOC, D, H = load_fp(); W = ['emb', 'q', 'k', 'v', 'o', 'w1', 'w3', 'w2']
def rnd(x): return x + (x.round() - x).detach()
def gs(s, g): return s * g + (s * (1 - g)).detach()
def wq(x, s):  # 4-bit: odd levels -15..15 times half the row scale
    g = 1 / (x.shape[-1] * 8) ** .5; s = gs(s.abs() + 1e-6, g); y = (x / s - .5).clamp(-8, 7); return (rnd(y) + .5) * s
def aq(x, u): return rnd((x / u).clamp(-127, 127)) * u
def kq(x, u):   # as the Z80 does it: round to the 8-bit grid (u/16), then drop the low 4 bits (rounding down)
    y = rnd((x / (u / 16)).clamp(-128, 127)) / 16
    n = y + (y.floor() - y).detach()
    return (n.clamp(-8, 7) + .5) * u
def init_s(x):
    best = None
    for f in np.linspace(.2, 1, 40):
        s = x.abs().amax(-1, keepdim=True) * f / 7.5; y = ((x / s - .5).round().clamp(-8, 7) + .5) * s; e = ((y - x) ** 2).sum(-1, keepdim=True)
        best = (s, e) if best is None else (torch.where(e < best[1], s, best[0]), torch.minimum(e, best[1]))
    return best[0]
L = [json.loads(l) for l in open('corpus.jsonl')]; random.Random(0).shuffle(L)
def seqs(rows):
    S = [[1] + VOC.enc(q) + [3] + VOC.enc(a) + [2] for q, a in rows]; X = torch.zeros(len(S), 64, dtype=torch.long)
    for i, t in enumerate(S): X[i, :len(t)] = torch.tensor(t[:64])
    return X
val = seqs(L[:300]); data = seqs(L[300:120300])

def calibrate():  # units: 8-bit values get 127 steps, remembered keys and values 4-bit (16 levels)
    st = {}
    def hook(n, x, i=0): st.setdefault(n, {}).setdefault(i, []).append(x.detach().abs().flatten()); return x
    with torch.no_grad(): fwd(P, data[:256, :48], qz=hook)
    U = {}
    for n, d in st.items():
        U[n] = []
        for i in sorted(d):
            t = torch.cat(d[i]); t = t[t > 0][::7]
            U[n].append(float(torch.quantile(t, .9995)) / 8 if n in ('k', 'vc') else float(torch.quantile(t, .99995)) / 127)
    U['vc'] = [max(U['vc'])] * LOOPS          # one unit for remembered values on every pass: the residual mixes them
    U['v'] = [U['vc'][0] / 16] * LOOPS         # 8-bit values in units of a sixteenth of that
    U['ai'] = [U['vc'][0] / 16] * LOOPS        # attention output comes out in the same units
    return U
if not os.path.exists('units48.json'): json.dump(calibrate(), open('units48.json', 'w'))
U = json.load(open('units48.json'))
class Qz:
    def __init__(s, lu): s.lu = lu
    def __call__(s, n, x, i=0):
        u = U[n][i] * (s.lu[n][i].exp() if n in s.lu and n not in ('v', 'vc', 'ai') else 1)
        if n in ('v', 'ai'): u = U['vc'][0] * s.lu['vc'][0].exp() / 16
        if n == 'vc': u = U['vc'][0] * s.lu['vc'][0].exp()
        return kq(x, u) if n in ('k', 'vc') else aq(x, u)
def lamq(l): return rnd(l * 64) / 64                        # the mixing weights as multiples of 1/64
def qp(p, sc): return {k: (wq(p[k], sc[k]) if k in sc else p[k]) for k in p}
def ans_ce(lo, b):
    y = b[:, 1:]; m = ((b[:, :-1] == 3).long().cumsum(1) > 0) & (y != 0)
    return (F.cross_entropy(lo.flatten(0, 1), y.flatten(), reduction='none') * m.flatten()).sum().item() / m.sum().item()
def weights(b): sep = (b == 3).long().cumsum(1) > 0; return ((b != 0) & (b != 2)).float() * (.3 + .7 * sep.float())
LR = {1: 2e-3, 2: 1e-3, 3: 8e-4, 4: 5e-4}
if __name__ == '__main__':
    r, mins = int(sys.argv[1]), float(sys.argv[2])
    p = {k: v.clone().requires_grad_() for k, v in P.items()}; sc = {k: init_s(P[k]).requires_grad_() for k in W}
    lu = {k: torch.zeros(len(U[k]), requires_grad=True) for k in U}
    if r > 1:
        ck = torch.load(f'q48_{r-1}.pt')
        for d, e in ((p, ck['p']), (sc, ck['sc']), (lu, ck['lu'])):
            for k in d: d[k].data.copy_(e[k])
    lr = LR.get(r, 5e-4)
    opt = torch.optim.AdamW([{'params': list(p.values()), 'lr': lr}, {'params': list(sc.values()), 'lr': lr * .6}, {'params': list(lu.values()), 'lr': 1e-3}], weight_decay=0, betas=(.9, .98))
    base = [g['lr'] for g in opt.param_groups]
    def ev():
        with torch.no_grad(): q = qp(p, sc); return ans_ce(fwd(q, val[:, :-1], Qz(lu), lamq(p['lam'])), val)
    with torch.no_grad(): print('round', r, 'answer loss: full precision %.3f, 4-bit start %.3f' % (ans_ce(fwd(P, val[:, :-1]), val), ev()), flush=True)
    t0 = time.time(); i = 0; g = torch.Generator().manual_seed(r)
    while time.time() - t0 < mins * 60:
        el = time.time() - t0; f = min(1, (i + 1) / 100) * (.5 * (1 + np.cos(np.pi * min(1, el / (mins * 60)))) * .98 + .02)
        for gr, b0 in zip(opt.param_groups, base): gr['lr'] = b0 * f
        b = data[torch.randint(len(data), (64,), generator=g)]; b = b[:, :int((b != 0).sum(1).max())]
        with torch.no_grad(): tp = fwd(P, b).log_softmax(-1)
        q = qp(p, sc); lo = fwd(q, b, Qz(lu), lamq(p['lam'])).log_softmax(-1); m = weights(b)
        loss = ((tp.exp() * (tp - lo)).sum(-1) * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(p.values()), 1.0); opt.step(); i += 1
        if i % 300 == 0: print('round', r, 'step', i, '%ds' % el, 'answer loss %.3f' % ev(), flush=True)
    torch.save(dict(p={k: v.detach() for k, v in p.items()}, sc={k: v.detach() for k, v in sc.items()}, lu={k: v.detach() for k, v in lu.items()}), f'q48_{r}.pt')
    print('round', r, 'done, answer loss %.3f' % ev())
