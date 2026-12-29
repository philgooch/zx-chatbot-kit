"""Step 6 (48K): exact integer version of the looped model. Every operation is one the Z80 does, bit for bit.
Usage: python3 int48.py q48_4.pt     (reports the answer loss, the largest 16-bit values, and how many of 50
   held-out questions get one of the character's own lines back word for word)"""
import numpy as np, torch, json, sys
from model48 import LOOPS, HD, load_fp, Vocab
UX = 1 / 1024; EM = 15; CTX = 64; i64 = np.int64
def mul168(a, m): a = np.asarray(a).astype(i64); return np.sign(a) * ((np.abs(a) * m) >> 8)
def rshr(p, c): return (p >> c) + ((p >> (c - 1)) & 1) if c > 0 else p
def sat8(x): return np.clip(x, -128, 127)
ST = np.round(127 * np.sin(2 * np.pi * np.arange(256) / 256)).astype(i64)
PF = np.round(65536 / (10000 ** (np.arange(0, HD, 2) / HD)) / (2 * np.pi)).astype(i64)
RS = np.minimum(255, np.round(255 * 8 / np.sqrt(np.maximum(np.arange(256), 64) + .5))).astype(i64)
def mc(scale, cmax=12):  # scale = m/256/2^c ; negative c means shift the total left first
    mx = scale.max(); c = 0
    while mx * 256 * 2.0 ** c >= 255.5: c -= 1
    while mx * 256 * 2.0 ** (c + 1) < 255.5 and c < cmax: c += 1
    return np.round(scale * 256 * 2.0 ** c).astype(i64), c

class LI:
    def __init__(s, ck, U, temp=.3):
        p, sc, lu = ck['p'], ck['sc'], ck['lu']
        def wi(k):
            x, q = p[k], sc[k].abs() + 1e-6
            return ((x / q - .5).clamp(-8, 7).round() * 2 + 1).numpy().astype(i64), (q[..., 0] / 2).numpy().astype(float)
        def u(n, i):
            if n in ('v', 'ai'): return float(U['vc'][0] * lu['vc'][0].exp() / 16)
            if n == 'vc': return float(U['vc'][0] * lu['vc'][0].exp())
            return float(U[n][i] * (lu[n][i].exp() if n in lu else 1))
        D = p['emb'].shape[1]; k_ = D ** .5 / 2     # the norm's constants were made for width 64, where this is 4
        def nrm(g, uh):
            n = 0
            while (g.max() * k_ / (255 * uh)) * 2.0 ** (n + 1) <= 255: n += 1
            return np.round(g * k_ / (255 * uh) * 2.0 ** n).astype(i64), n
        s.E, es = wi('emb'); s.me = np.round(es / UX).astype(i64); assert s.me.max() < 256, s.me.max()
        W = {k: wi(k) for k in ('q', 'k', 'v', 'o', 'w1', 'w3', 'w2')}
        s.W = {k: v[0] for k, v in W.items()}
        s.lam = [int(round(64 * float(x))) for x in p['lam']]
        uvc = u('vc', 0); s.passes = []
        for i in range(LOOPS):
            y = {}; uh = u('an', i); uq, uk = u('q', i), u('k', i)
            y['ga'] = nrm(p['an'].numpy(), uh)
            y['q'] = mc(W['q'][1] * uh / uq); y['k'] = mc(W['k'][1] * uh / (uk / 16)); y['v'] = mc(W['v'][1] * uh / (uvc / 16))
            su = uq * uk / 2 / HD ** .5; es_ = next(k for k in range(8) if EM * np.exp(-(127 << k) * su) < .49)
            y['es'] = es_; y['ex'] = np.round(EM * np.exp(-((np.arange(128) << es_) + (1 << es_) / 2 - .5) * su)).astype(i64)
            y['o'] = mc(W['o'][1] * uvc / 16 / UX, 0)
            uf = u('fn', i); y['gf'] = nrm(p['fn'].numpy(), uf); u1, u3 = u('w1', i), u('w3', i)
            y['w1'] = mc(W['w1'][1] * uf / u1); y['w3'] = mc(W['w3'][1] * uf / u3)
            a = np.arange(-128, 128) * u1; y['silu'] = np.clip(np.round(a / (1 + np.exp(-a)) / u1), -128, 127).astype(i64)
            gc = max(1, round(np.log2(u('g', i) / (u1 * u3)))); y['gc'] = gc; ug = u1 * u3 * 2 ** gc
            y['w2'] = mc(W['w2'][1] * ug / UX, 0); s.passes.append(y)
        s.un = u('n', 0); s.gn = nrm(p['n'].numpy(), s.un); s.lu = UX * s.un * 256
        r = (np.arange(256) + .5) / 256; s.GN = np.round(-temp * np.log(-np.log(r)) / s.lu).astype(i64); s.mx = {}
    def chk(s, n, a): m = int(np.abs(a).max()); s.mx[n] = max(s.mx.get(n, 0), m); return a
    def norm(s, x, gn):
        g, n = gn; mx = np.abs(x).max(-1, keepdims=True); mx = np.maximum(mx, 1); sh = np.zeros_like(mx)
        for _ in range(15): sh += ((mx << sh) < 16384)
        X = x << sh; y = X >> 8; ss = (y * y).sum(-1, keepdims=True); j = np.zeros_like(ss)
        for _ in range(6): j += ((ss << (2 * j)) < 2 ** 18)
        r = RS[np.minimum(255, (ss << (2 * j)) >> 12)]; M = (g * r) >> 8; P = mul168(X, M); c = n - j
        assert (c >= 1).all(), 'norm shift'; return sat8((P >> c) + ((P >> (c - 1)) & 1))
    def mat(s, n, h, W, mc_):
        m, c = mc_; a = s.chk(n, h @ W.T)
        if c < 0: a = s.chk(n + '<<', a << -c)
        R = mul168(a, m); return rshr(R, c) if c > 0 else R
    def rope(s, x, pos):
        ph = ((pos[:, None] * PF + 128) >> 8) & 255; si = ST[ph][:, None]; co = ST[(ph + 64) & 255][:, None]; a, b = x[..., 0::2], x[..., 1::2]
        o = np.empty_like(x); o[..., 0::2] = sat8((a * co - b * si + 64) >> 7); o[..., 1::2] = sat8((a * si + b * co + 64) >> 7); return o
    def fwd(s, tok, st=None, pos=0, tr=None):
        B_, T = tok.shape; x = s.E[tok] * s.me[tok][..., None]; ps = np.arange(pos, pos + T)
        st = [] if st is None else st; t = tr.append if tr is not None else (lambda z: 0); W = s.W; NQ = W['q'].shape[0] // HD
        v1 = None
        for i, y in enumerate(s.passes):
            h = s.norm(x, y['ga']); t(('h', h))
            q = s.rope(sat8(s.mat('q', h, W['q'], y['q'])).reshape(B_, T, NQ, HD), ps)
            k = s.rope(sat8(s.mat('k', h, W['k'], y['k'])).reshape(B_, T, 1, HD), ps)
            v = sat8(s.mat('v', h, W['v'], y['v'])).reshape(B_, T, 1, HD)
            if v1 is None: v1 = v
            else: a_ = s.lam[i]; v = sat8((a_ * v + (64 - a_) * v1 + 32) >> 6)
            K = (k >> 4) + 8; Vn = (v >> 4) + 8; t(('q', q)); t(('K', K)); t(('V', Vn))
            if len(st) > i: K = np.concatenate((st[i][0], K), 1); Vn = np.concatenate((st[i][1], Vn), 1); st[i] = (K, Vn)
            else: st.append((K, Vn))
            KK = np.repeat(K, NQ, 2).transpose(0, 2, 1, 3); VV = np.repeat(Vn, NQ, 2).transpose(0, 2, 1, 3)
            S = s.chk('score', q.transpose(0, 2, 1, 3) @ (2 * KK - 15).transpose(0, 1, 3, 2)); Tk = K.shape[1]
            mask = np.arange(Tk)[None, :] <= ps[:, None]; S2 = np.where(mask, S, -10 ** 6); d = S2.max(-1, keepdims=True) - S2
            d = d >> y['es']; e = np.where(d < 128, y['ex'][np.minimum(d, 127)], 0)
            es_ = e.sum(-1, keepdims=True); ac = s.chk('vacc', e @ VV); a = (16 * ac) // es_ - 120
            a = a.transpose(0, 2, 1, 3).reshape(B_, T, NQ * HD); t(('a', a))
            x = s.chk('x', x + s.mat('o', a, W['o'], y['o'])); t(('x', x))
            h = s.norm(x, y['gf']); t(('hf', h)); a1 = sat8(s.mat('w1', h, W['w1'], y['w1'])); b = sat8(s.mat('w3', h, W['w3'], y['w3']))
            g = sat8(rshr(y['silu'][a1 + 128] * b, y['gc'])); t(('g', g)); x = s.chk('x', x + s.mat('w2', g, W['w2'], y['w2'])); t(('x', x))
        h = s.norm(x, s.gn); t(('hn', h)); a = s.chk('logit', h @ s.E.T); return mul168(a, s.me)

class Rng:   # the Z80's 16-bit xorshift
    def __init__(s, x): s.x = x
    def __call__(s): x = s.x; x ^= (x << 7) & 65535; x ^= x >> 9; x ^= (x << 8) & 65535; s.x = x; return x >> 8
def pygen(m, prompt, seed, V):
    r = Rng(seed); out = list(prompt); st = []; pos = 0
    while pos < CTX:
        lo = m.fwd(np.array([[out[pos]]]), st, pos)[0, 0]; pos += 1
        if pos == CTX: break
        if pos < len(prompt): continue
        t = int((lo + m.GN[[r() for _ in range(V)]]).argmax()); out.append(t)
        if t < 3: break
    return out

if __name__ == '__main__':
    from qat48 import val, ans_ce, U
    m = LI(torch.load(sys.argv[1]), U)
    tok = val[:96].numpy().astype(i64)
    lo = torch.tensor(m.fwd(tok[:, :-1]) * m.lu).float(); print('integer model answer loss %.3f' % ans_ce(lo, val[:96]))
    big = {k: v for k, v in m.mx.items()}; print('largest values:', big)
    assert max(v for k, v in big.items() if k != 'score') < 30000, 'too close to overflowing 16 bits'
    assert big['score'] < 16000, 'scores too big'
    import collections; from qat48 import L, VOC; ans = collections.defaultdict(set); ok = 0
    for q, a in L: ans[q].add(tuple(VOC.enc(a)))
    for i, (q, a) in enumerate(L[:50]):
        p = [1] + VOC.enc(q) + [3]; o = pygen(m, p, 1000 + i, len(VOC.v)); ok += tuple(t for t in o[len(p):] if t != 2) in ans[q]
    print('word-perfect answers: %d of 50' % ok)
