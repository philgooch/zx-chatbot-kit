"""Step 3: train the full-precision model from scratch. Resumable: run it again to carry on.
Usage: python3 train.py MINUTES [THREADS] [TOTAL_STEPS]"""
import os,sys,time,struct,numpy as np,torch
if not os.path.exists('model.bin') and not os.path.exists('fp.pt'):   # a random starting model, same shape as stories260K
    D,H,L,NH,NK,V=64,172,5,8,4,512; g=torch.Generator().manual_seed(0)
    def r(*s,std=.02): return (torch.randn(*s,generator=g)*std).numpy().ravel()
    sp=.02/np.sqrt(2*L); HD=D//NH
    parts=[r(V,D),np.ones(L*D),r(L,D,D),r(L,NK*HD,D),r(L,NK*HD,D),r(L,D,D,std=sp),np.ones(L*D),r(L,H,D),r(L,D,H,std=sp),r(L,H,D),np.ones(D)]
    open('model_init.bin','wb').write(struct.pack('7i',D,H,L,NH,NK,V,512)+np.concatenate(parts).astype(np.float32).tobytes())
    os.environ['MODEL']='model_init.bin'
elif os.path.exists('fp.pt'): os.environ['MODEL']='model_init.bin' if os.path.exists('model_init.bin') else 'model.bin'
import model
from model import fwd,F,D,H,L,NH,NK,V
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 2)
mins=float(sys.argv[1]); X=torch.load('data.pt').long(); val=X[:512]; X=X[512:]
ORDER=['emb','an','q','k','v','o','fn','w1','w2','w3','n']
if os.path.exists('fp.pt'): ck=torch.load('fp.pt'); p={k:v.requires_grad_() for k,v in ck['p'].items()}; step=ck['step']; st=ck['opt']
else: p={k:v.clone().requires_grad_() for k,v in model.P.items()}; step=0; st=None
opt=torch.optim.AdamW(list(p.values()),lr=3e-3,betas=(.9,.95),weight_decay=.05)
if st: opt.load_state_dict(st)
TOTAL=int(sys.argv[3]) if len(sys.argv)>3 else 9000
def lossf(b):
    lo=fwd(p,b[:,:-1]); y=b[:,1:]; sep=(b==3).float().cumsum(1)[:,:-1]>0   # past the separator: the answer
    w=(y!=0).float()*(0.2+0.8*sep.float()); l=F.cross_entropy(lo.flatten(0,1),y.flatten(),reduction='none')
    return (l*w.flatten()).sum()/w.sum(), (l*(w.flatten()>.5)).sum()/(w>.5).sum()
g=torch.Generator().manual_seed(step); t0=time.time()
while time.time()-t0<mins*60 and step<TOTAL:
    lr=3e-3*min(1,(step+1)/300)*(.1+.9*.5*(1+np.cos(np.pi*step/TOTAL)))
    for gr in opt.param_groups: gr['lr']=lr
    b=X[torch.randint(len(X),(64,),generator=g)]; n=int((b!=0).sum(1).max()); b=b[:,:n]
    l,_=lossf(b); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(list(p.values()),1.0); opt.step(); step+=1
    if step%250==0:
        with torch.no_grad(): _,va=lossf(val[:,:100])
        print(step,int(time.time()-t0),'train %.3f'%l.item(),'answer val %.3f'%va.item(),flush=True)
torch.save(dict(p={k:v.detach() for k,v in p.items()},step=step,opt=opt.state_dict()),'fp.pt')
w=np.concatenate([p[k].detach().numpy().ravel() for k in ORDER]).astype(np.float32)
open('model.bin','wb').write(struct.pack('7i',D,H,L,NH,NK,V,512)+w.tobytes()); print('saved step',step)
