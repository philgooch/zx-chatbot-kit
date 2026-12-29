"""Step 7 (48K): pack the looped model into one 48K Spectrum's memory, assemble the engine, write the tape.
Usage: python3 build48.py CHECKPOINT CONFIG       e.g. python3 build48.py q48_4.pt ../configs/zadok.json
Writes NAME48.tap, NAME48.asm (the complete engine source) and full48.sym."""
import sys, re, json, struct, subprocess, collections, numpy as np, torch
from int48 import LI, ST, PF, RS
from model48 import load_fp, LOOPS
ck = sys.argv[1]; cfg = json.load(open(sys.argv[2])); NAME = cfg['name'] + '48'
U = json.load(open('units48.json'))
m = LI(torch.load(ck), U, temp=cfg.get('temperature', .3)); _, VOC, D, H = load_fp(); V = len(VOC.v)
assert D == 32 and H == 48 and m.E.shape == (V, 32)
b8 = lambda a: (np.asarray(a).astype(int) & 255).astype(np.uint8).tobytes()

# --- the words, each as it is usually written in the middle of a sentence
cnt = collections.defaultdict(collections.Counter)
for l in open('corpus.jsonl'):
    q, a = json.loads(l); start = True
    for w in re.findall(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']", a):
        if not start: cnt[w.lower()][w] += 1
        start = w in '.?!'
def shown(w):
    c = cnt.get(w)
    if not c: return w
    best = max(c.values()); return w if c.get(w, 0) == best else c.most_common(1)[0][0]
STR = b''
for i, w in enumerate(VOC.v):
    if i < 5: STR += b'\x80'; continue                  # <pad> <s> </s> <sep> <unk> print nothing
    s = shown(w).encode('ascii'); assert s.lower() == w.encode(), (w, s)
    STR += s[:-1] + bytes([s[-1] | 128])

# --- weights: two 4-bit weights to a byte, the even input in the low half
def p4(W):
    n = (W + 15) // 2; assert n.min() >= 0 and n.max() <= 15; n = n.reshape(W.shape[0], -1, 2); return b8(n[..., 0] | n[..., 1] << 4)
W = m.W
EMB = p4(m.E); WQ, WK, WV, WO, W1, W3 = (p4(W[k]) for k in ('q', 'k', 'v', 'o', 'w1', 'w3'))
W2A = p4(W['w2'][:, :32]); W2B = p4(W['w2'][:, 32:])
PAR = b''; EXT = b''; SIL = b''
for i, y in enumerate(m.passes):
    blk = b''
    for k, n in (('q', 32), ('k', 16), ('v', 16), ('o', 32), ('w1', 48), ('w3', 48), ('w2', 32)):
        a = y[k][0]; assert len(a) == n and a.min() >= 0 and a.max() < 256, k; blk += b8(a)
    for k in ('ga', 'gf'): assert y[k][0].max() < 256; blk += b8(y[k][0])
    sh = [y[k][1] for k in ('q', 'k', 'v', 'o', 'w1', 'w3', 'w2')] + [y['ga'][1], y['gf'][1], y['gc'], y['es'], m.lam[i]]
    assert all(-128 <= v < 128 for v in sh) and 0 <= m.lam[i] <= 64, sh
    blk += b8(sh); assert len(blk) == 300; PAR += blk
    EXT += b8(y['ex']); assert len(y['ex']) == 128 and y['ex'].max() <= 15
    SIL += b8(np.roll(y['silu'], 128))
assert m.gn[0].max() < 256 and m.me.max() < 256

# --- where everything goes
CODE = 0x5CD0
A = dict(ACC=0x5B00, X=0x5B80, XN=0x5BC0,                       # the printer buffer
         KV=0xE200, SILU=0xF200, GUM=0xF600, RS=0xF800, ST=0xF900, PT=0xFA00, TAB=0xFB00)   # stack FF00-FFFF
low = [('STR', STR), ('ME', b8(m.me)), ('EMB', EMB), ('W_Q', WQ), ('W_K', WK), ('W_V', WV), ('W_O', WO), ('W_1', W1), ('W_3', W3),
       ('W_2A', W2A), ('W_2B', W2B), ('PARS', PAR), ('EXS', EXT), ('PF', np.array(PF, '<u2').tobytes()), ('GN', b8(m.gn[0]))]
bufs = [('CUR', 300), ('PTAB', 10 * LOOPS), ('HV', 32), ('Q', 32), ('HA', 32), ('KB', 16), ('VB', 16), ('V1', 16), ('G', 48), ('G3', 48),
        ('VACC', 32), ('ESUM', 2), ('ANG', 8), ('LINE', 32), ('TEXT', 64), ('TOKS', 128)]
def layout(codelen, check=True):
    o = CODE + codelen; L = dict(A); data = {}
    for n, b in low: L[n] = o; data[n] = b; o += len(b)
    for n, s in bufs: L[n] = o; o += s
    assert not check or o <= A['KV'], 'out of memory by %d bytes' % (o - A['KV'])
    return L, data, o
def asm(L):
    inc = ''.join(f'{k:7} equ 0{v:04X}h\n' for k, v in L.items()) + f'GNSH    equ {m.gn[1]}\nNWORDS  equ {V}\nCODE    equ 0{CODE:04X}h\n'
    rows = ''
    for k in range(16):
        if k == 0: rows += 'rowb0:\n'
        if k == 8: rows += 'rowb8:\n'
        if k % 2 == 0: rows += '        pop  bc\n'
        r = 'c' if k % 2 == 0 else 'b'
        for half, page, extra in (('15', 'TL', k * 16), ('0F0h', 'TH', k)):
            rows += f'        ld   a,{r}\n        and  {half}\n' + (f'        or   {extra}\n' if extra else '') + \
                    f'        ld   l,a\n        ld   h,{page}\n        ld   e,(hl)\n        inc  h\n        ld   d,(hl)\n        add  ix,de\n'
    ui = open('engine/ui48.asm').read(); pad = lambda t: t[:32].ljust(32)
    for k, v in {'TITLE': pad(cfg['title'][:13].ljust(15) + '{:,} parameters'.format(V * 32 + 7780)), 'ASK1': pad(cfg['ask'][0]), 'ASK2': pad(cfg['ask'][1]),
                 'DEFAULT': cfg['default'][:62]}.items(): ui = ui.replace('{{' + k + '}}', v)
    s = open('engine/llama48.asm').read().replace('        include "layout48.inc"\n', inc).replace('        include "rows48.inc"\n', rows).replace('        include "ui48.asm"\n', ui)
    open('full48.asm', 'w').write(s); subprocess.run('pasmo full48.asm code48.bin full48.sym', shell=True, check=True)
    return open('code48.bin', 'rb').read()
L, data, end = layout(0x800, False); code = asm(L)                  # once to measure the code, then for real
L, data, end = layout(len(code)); code = asm(L); assert len(code) == L['STR'] - CODE
lowblk = code + b''.join(data[n] for n, _ in low); lowblk += bytes(end - CODE - len(lowblk))
pt = b''.join(struct.pack('<HBBHHH', L['PARS'] + 300 * i, (L['SILU'] >> 8) + i, 0, L['EXS'] + 128 * i, L['KV'] + 1024 * i, L['KV'] + 1024 * i + 512) for i in range(LOOPS))
o = L['PTAB'] - CODE; lowblk = lowblk[:o] + pt + lowblk[o + len(pt):]
GN = np.asarray(m.GN).astype(int); assert -32768 <= GN.min() and GN.max() < 32768
hiblk = SIL + b8(GN) + b8(GN >> 8) + b8(RS) + b8(ST) + b8([(i >> 4) * (i & 15) for i in range(256)])
assert len(hiblk) == 0xFB00 - 0xF200
start = re.search(r'^START\s+EQU 0?(\w+)H', open('full48.sym').read(), re.M | re.I); start = int(start.group(1), 16)
print('code %d bytes, data ends %04X (%d bytes spare), start %04X' % (len(code), end, L['KV'] - end, start))

# --- the tape: BASIC, a tiny loader in the printer buffer, then two blocks without headers
open('ld48.asm', 'w').write(f'''        org 5B00h
        di
        ld   sp,5C00h
        ld   ix,0{CODE:04X}h
        ld   de,{len(lowblk)}
        ld   a,0FFh
        scf
        call 0556h
        jr   nc,bad
        ld   ix,0F200h
        ld   de,{len(hiblk)}
        ld   a,0FFh
        scf
        call 0556h
        jr   nc,bad
        jp   0{start:04X}h
bad:    rst  0
        end
''')
subprocess.run('pasmo ld48.asm ld48.bin', shell=True, check=True); ldr = open('ld48.bin', 'rb').read()
def blk(f, d):
    d = bytes([f]) + d; x = 0
    for c in d: x ^= c
    return struct.pack('<H', len(d) + 1) + d + bytes([x])
TK = {'LOAD': 0xEF, 'CODE': 0xAF, 'RANDOMIZE': 0xF9, 'USR': 0xC0, 'BORDER': 0xE7, 'PAPER': 0xDA, 'INK': 0xD9, 'CLS': 0xFB, 'PRINT': 0xF5}
def basic(ls):
    p = b''
    for l in ls:
        n, r = l.split(' ', 1); o = b''
        for t in re.findall(r'"[^"]*"|[A-Z]+|\d+|[^\s]', r):
            o += bytes([TK[t]]) if t in TK else t.encode() + (bytes([14, 0, 0]) + struct.pack('<H', int(t)) + b'\0' if t.isdigit() else b'')
        p += struct.pack('>H', int(n)) + struct.pack('<H', len(o) + 1) + o + b'\r'
    return p
B = basic(['10 BORDER 0: PAPER 0: INK 7: CLS: PRINT "' + cfg.get('loading', 'Loading...') + '"', '20 LOAD ""CODE: RANDOMIZE USR 23296'])
tap = blk(0, b'\0' + cfg['name'][:10].ljust(10).encode() + struct.pack('<HHH', len(B), 10, len(B))) + blk(255, B)
tap += blk(0, b'\3' + 'loader'.ljust(10).encode() + struct.pack('<HHH', len(ldr), 0x5B00, 32768)) + blk(255, ldr)
tap += blk(255, lowblk) + blk(255, hiblk)
open(NAME + '.tap', 'wb').write(tap); import shutil; shutil.copy('full48.asm', NAME + '.asm')
json.dump(dict(start=start, vocab=VOC.v), open(NAME + '.json', 'w'))
print('wrote', NAME + '.tap', len(tap), 'bytes; snapshot: tap2sna.py -c finish-tape=0 --start %d %s.tap %s.z80' % (start, NAME, NAME))
