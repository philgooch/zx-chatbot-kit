"""Optional: film the emulated 48K Spectrum answering questions, as a time-lapse GIF (one frame per word).
Usage: python3 test/gif48.py CONFIG '[["question", seed], ...]' OUT.gif"""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], sys.argv[1], '[]'] + sys.argv[2:]
from chk48 import *; from PIL import Image
P = np.array([[(i >> 1 & 1) * v, (i >> 2 & 1) * v, (i & 1) * v] for v in (215, 255) for i in range(8)], np.uint8)
def shot(m):
    mem = np.frombuffer(m.rd(0x4000, 6912), np.uint8); o = np.zeros((192, 256, 3), np.uint8)
    for y in range(192):
        b = np.unpackbits(mem[(y & 0xC0) << 5 | (y & 7) << 8 | (y & 0x38) << 2:][:32]); a = np.repeat(mem[6144 + (y >> 3) * 32:][:32], 8).astype(int); br = (a >> 6 & 1) * 8
        o[y] = P[np.where(b, (a & 7) + br, (a >> 3 & 7) + br)]
    return o
pal = [0, 0, 0, 215, 215, 215, 0, 0, 255, 0, 215, 0, 0, 0, 215, 255, 255, 255, 215, 0, 0, 0, 215, 215, 0, 255, 255]
PP = np.array(pal).reshape(-1, 3); ims = []
def add(m, n=1):
    c = np.zeros((208, 272, 3), np.uint8); c[8:200, 8:264] = shot(m)
    i = Image.fromarray(np.abs(c[:, :, None, :].astype(int) - PP).sum(3).argmin(2).astype(np.uint8), 'P'); i.putpalette(pal); ims.extend([i] * n)
for q, sd in json.loads(sys.argv[3]):
    m = M(SNAP); m.wr(sym['auto'], [1]); m.wr(sym['seed'], [sd & 255, sd >> 8]); b = q.encode(); m.wr(sym['dfln'], [len(b)]); m.wr(sym['dflt'], b)
    m.to('gen', 20); add(m, 10); n = m.rd(sym['ntoks'])[0]
    while True:
        m.step()
        if not m.go(sym['gen'], 30): break
        if m.rd(sym['pos'])[0] > n: add(m)
    m.go(sym['done1'], 30); add(m, 40)
ims[0].save(sys.argv[4], save_all=True, append_images=ims[1:], duration=60, loop=0, optimize=False)
print(len(ims), 'frames', os.path.getsize(sys.argv[4]), 'bytes')
