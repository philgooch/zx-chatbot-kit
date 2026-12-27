"""Step 8 (optional): ask the emulated 128K Spectrum questions and check it gives exactly the
answers the Python integer model gives, token for token.
Usage: python3 test/chk.py '["who are you?", "hello"]'      (needs SkoolKit and NAME.z80)"""
import sys,os,json,glob; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np,torch
from emu import *; from intm import IM; from qat import U; from tok import Enc; from model import voc
cfg=json.load(open('config.json')); SNAP=cfg['name']+'.z80'
E=Enc([x[0].decode() for x in voc])
class Rng:   # the same 16-bit xorshift as the Z80
    def __init__(s,x): s.x=x
    def __call__(s): x=s.x; x^=(x<<7)&65535; x^=x>>9; x^=(x<<8)&65535; s.x=x; return x>>8
def pygen(im,prompt,seed):
    r=Rng(seed); out=list(prompt); st=[]; pos=0
    while pos<128:
        lo=im.fwd(np.array([[out[pos]]]),st,pos)[0,0]; pos+=1
        if pos==128: break
        if pos<len(prompt): continue
        t=int((lo+im.GN[[r() for _ in range(512)]]).argmax()); out.append(t)
        if t<3: break
    return out
def ask(q,seed):
    m=M(SNAP); m.wr(sym['auto'],[1]); m.wr(sym['seed'],[seed&255,seed>>8]); b=q.encode(); m.wr(sym['dfln'],[len(b)]); m.wr(sym['dflt'],b)
    m.to('gen',20); n=m.rd(sym['ntoks'])[0]; out=list(np.frombuffer(m.rd(sym['TOKS'],2*n),'<u2').astype(int)); t=0
    while True:
        m.step(); T1=m.r[T]
        if not m.go(sym['gen'],15): break
        t+=(m.r[T]-T1)/3546900
        if m.rd(sym['pos'])[0]>=n: out.append(int.from_bytes(m.rd(sym['tok'],2),'little'))
    m.go(sym['done1'],30); return m,out,n,t
if __name__=='__main__':
    im=IM(torch.load(sorted(glob.glob('q*.pt'))[-1]),U,temp=cfg.get('temperature',.3)); ok=True
    for i,q in enumerate(json.loads(sys.argv[1])):
        sd=1000+97*i; m,z,n,t=ask(q,sd); p=pygen(im,z[:n],sd); k=min(len(z),len(p))
        same=z[:n]==[1]+E.enc(q)+[3] and z[:k]==p[:k]; ok&=same
        print('Q:',q,'| matches Python:',same,'| %.1f minutes on a real Spectrum'%(t/60)); print('A:',E.dec(z[n:]).strip())
    print('ALL MATCH' if ok else 'MISMATCH')
