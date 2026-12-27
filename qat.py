"""Step 5: retrain the model with 2-bit weights, copying the full-precision model.
Usage: python3 qat.py ROUND MINUTES [THREADS]    (round 1 starts from model.bin; later rounds continue)"""
import sys,time,os,json,numpy as np,torch
from model import *
BITS={k:(4 if k=='emb' else 2) for k in('q','k','v','o','w1','w2','w3','emb')}   # 4-bit vocabulary, 2-bit everything else
W=list(BITS)
def rnd(x): return x+(x.round()-x).detach()
def gs(s,g): return s*g+(s*(1-g)).detach()
def wq(x,s,b): # levels ±.5,±1.5..  s>0 per row
    g=1/(x.shape[-1]*2**(b-1))**.5; s=gs(s.abs()+1e-6,g); m=2**(b-1); y=(x/s-.5).clamp(-m,m-1); return (rnd(y)+.5)*s
def aq(x,u,m=127): return rnd((x/u).clamp(-m,m))*u
def kq(x,u): return (rnd((x/u-.5).clamp(-8,7))+.5)*u  # 4 bit, 16 levels
def init_s(x,b):
    best=None;m=2**(b-1)-.5
    for f in np.linspace(.2,1,40):
        s=x.abs().amax(-1,keepdim=True)*f/m; y=((x/s-.5).round().clamp(-m-.5,m-.5)+.5)*s; e=((y-x)**2).sum(-1,keepdim=True)
        best=(s,e) if best is None else (torch.where(e<best[1],s,best[0]),torch.minimum(e,best[1]))
    return best[0]
U=json.load(open('units.json')) if os.path.exists('units.json') else {}
class Qz:
    def __init__(s,lu): s.c={}; s.lu=lu
    def __call__(s,n,x):
        i=s.c.get(n,0); s.c[n]=i+1
        if n in('ao','fo'): return x
        if n=='ai': return aq(x,U['v'][i]*s.lu['v'][i].exp()/16)   # in units of v/16, as on the Z80
        u=U[n][i]*s.lu[n][i].exp() if n in s.lu else U[n][i]
        return kq(x,u) if n in('k','v') else aq(x,u)
def weights(b):   # answer positions count fully, the question a little, padding not at all
    sep=(b==3).long().cumsum(1)>0
    return ((b!=0)&(b!=2)).float()*(0.3+0.7*sep.float())
def ans_ce(lo,b):
    y=b[:,1:]; m=((b[:,:-1]==3).long().cumsum(1)>0)&(y!=0)
    return (F.cross_entropy(lo.flatten(0,1),y.flatten(),reduction='none')*m.flatten()).sum().item()/m.sum().item()
def qp(p,sc): return {k:(wq(p[k],sc[k],BITS[k]) if k in BITS else p[k]) for k in p}
LR={1:1.5e-3,2:9e-4,3:7e-4,4:5e-4}
if __name__=='__main__':
    rnd_,mins=int(sys.argv[1]),float(sys.argv[2]); torch.set_num_threads(int(sys.argv[3]) if len(sys.argv)>3 else 2)
    data=torch.load('data.pt').long(); val=data[:256,:100]; data=data[512:]
    p={k:v.clone().requires_grad_() for k,v in P.items()}; sc={k:init_s(P[k],BITS[k]).clone().requires_grad_() for k in W}
    lu={k:torch.zeros(len(U[k]),requires_grad=True) for k in U}
    if rnd_>1:
        ck=torch.load(f'q{rnd_-1}.pt')
        for d,e in((p,ck['p']),(sc,ck['sc']),(lu,ck['lu'])):
            for k in d: d[k].data.copy_(e[k])
    lr=LR.get(rnd_,4e-4)
    opt=torch.optim.AdamW([{'params':list(p.values()),'lr':lr},{'params':list(sc.values()),'lr':lr*.6},{'params':list(lu.values()),'lr':1e-3}],weight_decay=0,betas=(.9,.98)); base=[g['lr'] for g in opt.param_groups]
    def ev():
        with torch.no_grad(): return ans_ce(fwd(qp(p,sc),val[:,:-1],qz=Qz(lu)),val)
    with torch.no_grad(): print('round',rnd_,'answer loss: full precision %.3f, 2-bit start %.3f'%(ans_ce(fwd(P,val[:,:-1]),val),ev()),flush=True)
    t0=time.time(); i=0; g=torch.Generator().manual_seed(rnd_); el=0; tl=0
    while el<mins*60:
        el=time.time()-t0; f=min(1,(i+1)/100)*(.5*(1+np.cos(np.pi*min(1,el/(mins*60))))*.98+.02)
        for gr,b in zip(opt.param_groups,base): gr['lr']=b*f
        b=data[torch.randint(len(data),(32,),generator=g)]; b=b[:,:int((b!=0).sum(1).max())]
        with torch.no_grad(): tp=fwd(P,b).log_softmax(-1)
        lo=fwd(qp(p,sc),b,qz=Qz(lu)).log_softmax(-1); m=weights(b)
        loss=((tp.exp()*(tp-lo)).sum(-1)*m).sum()/m.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(p.values()),1.0); opt.step(); tl+=loss.item(); i+=1
        if i%200==0: print('round',rnd_,'step',i,'%ds'%el,'answer loss %.3f'%ev(),flush=True); tl=0
    torch.save(dict(p={k:v.detach() for k,v in p.items()},sc={k:v.detach() for k,v in sc.items()},lu={k:v.detach() for k,v in lu.items()},bits=BITS),f'q{rnd_}.pt')
    print('round',rnd_,'done, answer loss %.3f'%ev())
