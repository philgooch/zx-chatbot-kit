"""Optional: film the emulated Spectrum answering questions, as a time-lapse GIF (one frame per token)."""
import sys,json,numpy as np
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from chk import *; from shot import shot; from PIL import Image
pal=[0,0,0, 215,215,215, 0,0,255, 0,215,0, 0,0,215, 255,255,255, 215,0,0, 0,215,215, 0,255,255]
PP=np.array(pal).reshape(-1,3); ims=[]
def add(m,n=1):
    c=np.zeros((208,272,3),np.uint8); c[8:200,8:264]=shot(m)
    i=Image.fromarray(np.abs(c[:,:,None,:].astype(int)-PP).sum(3).argmin(2).astype(np.uint8),'P'); i.putpalette(pal); ims.extend([i]*n)
for q,sd in json.loads(sys.argv[1]):
    m=M(SNAP); m.wr(sym['auto'],[1]); m.wr(sym['seed'],[sd&255,sd>>8]); b=q.encode(); m.wr(sym['dfln'],[len(b)]); m.wr(sym['dflt'],b)
    m.to('gen',20); add(m,10); n=m.rd(sym['ntoks'])[0]
    while True:
        m.step()
        if not m.go(sym['gen'],15): break
        if m.rd(sym['pos'])[0]>n: add(m)
    m.go(sym['done1'],30); add(m,40)
ims[0].save(sys.argv[2],save_all=True,append_images=ims[1:],duration=60,loop=0,optimize=False)
import os; print(len(ims),'frames',os.path.getsize(sys.argv[2]),'bytes')
