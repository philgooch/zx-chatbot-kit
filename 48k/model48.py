"""The looped model (MacroStories design): one block run LOOPS times with shared weights, value residual,
RoPE, RMSNorm, SwiGLU, tied whole-word embeddings. qz is an optional hook for simulating quantisation."""
import re, math, torch, torch.nn.functional as F
LOOPS, HD = 4, 16
TOKRE = r"[a-z0-9']+|[^\sa-z0-9']"
def words(s): return re.findall(TOKRE, s.lower())
class Vocab:
    def __init__(s, vocab): s.v = vocab; s.ix = {w: i for i, w in enumerate(vocab)}
    def enc(s, text): return [s.ix.get(w, 4) for w in words(text)]
    def dec(s, ids): return ' '.join(s.v[i] for i in ids)

def load_fp(path='fp48.pt'):
    ck = torch.load(path); sd = ck['sd']
    P = {'emb': sd['emb'], 'q': sd['q.weight'], 'k': sd['k.weight'], 'v': sd['v.weight'], 'o': sd['o.weight'],
         'w1': sd['w1.weight'], 'w3': sd['w3.weight'], 'w2': sd['w2.weight'], 'an': sd['an'], 'fn': sd['fn'], 'n': sd['nn_'], 'lam': sd['lam']}
    return P, Vocab(ck['vocab']), ck['D'], ck['H']

def fwd(p, t, qz=None, lam=None):
    q_ = qz or (lambda n, x, i=0: x)
    B, T = t.shape; D = p['emb'].shape[1]; NQ = p['q'].shape[0] // HD
    fr = 1 / (10000 ** (torch.arange(0, HD, 2).float() / HD)); an = torch.outer(torch.arange(T).float(), fr)[:, None, :]; c, si = an.cos(), an.sin()
    def rope(z): a, b = z[..., 0::2], z[..., 1::2]; return torch.stack((a * c - b * si, a * si + b * c), -1).flatten(-2)
    nrm = lambda z, g: z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-5) * g
    x = p['emb'][t]; v1 = None; lam = p['lam'] if lam is None else lam
    for i in range(LOOPS):
        h = q_('an', nrm(x, p['an']), i)
        q = q_('q', rope((h @ p['q'].T).view(B, T, NQ, HD)), i).transpose(1, 2)
        k = q_('k', rope((h @ p['k'].T).view(B, T, 1, HD)), i).transpose(1, 2)
        v = q_('v', (h @ p['v'].T).view(B, T, 1, HD), i).transpose(1, 2)
        if v1 is None: v1 = v
        else: v = lam[i] * v + (1 - lam[i]) * v1
        v = q_('vc', v, i)                                     # what goes into the remembered values
        a = F.scaled_dot_product_attention(q, k.expand(-1, NQ, -1, -1), v.expand(-1, NQ, -1, -1), is_causal=True)
        a = q_('ai', a.transpose(1, 2).reshape(B, T, NQ * HD), i)
        x = x + a @ p['o'].T
        h = q_('fn', nrm(x, p['fn']), i)
        g = q_('g', F.silu(q_('w1', h @ p['w1'].T, i)) * q_('w3', h @ p['w3'].T, i), i)
        x = x + g @ p['w2'].T
    return q_('n', nrm(x, p['n']), 0) @ p['emb'].T

@torch.no_grad()
def answer(p, vocab, q, temp=.3, seed=0, qz=None, lam=None):
    g = torch.Generator().manual_seed(seed); t = [1] + vocab.enc(q) + [3]
    while len(t) < 64:
        lo = fwd(p, torch.tensor([t]), qz, lam)[0, -1]
        nt = int(lo.argmax()) if temp == 0 else int(torch.multinomial((lo / temp).softmax(-1), 1, generator=g))
        if nt == 2: break
        t.append(nt)
    return t
