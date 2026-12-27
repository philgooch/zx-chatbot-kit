"""Step 6: exact integer model: every operation here is one the Z80 does, bit for bit."""
import numpy as np, torch
from model import P as FP, C, D,H,L,NH,NK,V,HD,dec,voc,F
CTX=128; UX=1/1024; EM=15
i64=np.int64
def mul168(a,m): # sign(a)*((|a|*m)>>8)
    a=a.astype(i64); return np.sign(a)*((np.abs(a)*m)>>8)
def rshr(p,c): return (p>>c)+((p>>(c-1))&1) if c>0 else p
def sat8(x): return np.clip(x,-128,127)
ST=np.round(127*np.sin(2*np.pi*np.arange(256)/256)).astype(i64)
PF=np.round(65536/(10000**(np.arange(0,HD,2)/HD))/(2*np.pi)).astype(i64)
RS=np.minimum(255,np.round(255*8/np.sqrt(np.maximum(np.arange(256),64)+.5))).astype(i64)
def mc(scale,cmax=12): # scale = m/256/2^c ; c negative means shift acc left first
    mx=scale.max(); c=0
    while mx*256*2.0**c>=255.5: c-=1
    while mx*256*2.0**(c+1)<255.5 and c<cmax: c+=1
    return np.round(scale*256*2.0**c).astype(i64),c
class IM:
    def __init__(s,ck,U,temp=.7):
        p,sc,lu,B=ck['p'],ck['sc'],ck['lu'],ck['bits']; s.B=B
        def wi(k,l=None):
            x,q=(p[k],sc[k]) if l is None else (p[k][l],sc[k][l]); q=q.abs()+1e-6; m=2**(B[k]-1)
            return ((x/q-.5).clamp(-m,m-1).round()*2+1).numpy().astype(i64),(q[...,0]/2).numpy().astype(float)
        u=lambda n,l:float(U[n][l]*(lu[n][l].exp() if n in lu else 1))
        s.E,es=wi('emb'); s.me=np.round(es/UX).astype(i64); assert s.me.max()<256
        s.lay=[]; s.un=u('n',0)
        def nrm(g,uh):
            n=0
            while 4*255/ (255*uh) *0+ (g.max()*4/(255*uh))*2.0**(n+1)<=255: n+=1   # g8=g/gq, gq=2^-n*255*uh/4
            return np.round(g*4/(255*uh)*2.0**n).astype(i64),n
        for l in range(L):
            y={}; uh=u('an',l); uk,uv,uq=u('k',l),u('v',l),u('q',l)
            y['ga']=nrm(p['an'][l].numpy(),uh)
            for k,uo in(('q',uq),('k',uk/16),('v',uv/16)):
                w,q=wi(k,l); y[k]=(w,)+mc(q*uh/uo)
            su=uq*uk/2/HD**.5; es=next(k for k in range(8) if EM*np.exp(-(127<<k)*su)<.49); y['su']=su; y['es']=es; e=np.round(EM*np.exp(-((np.arange(128)<<es)+(1<<es)/2-.5)*su)).astype(i64); y['ex']=e; assert e[-1]==0,(l,su)
            w,q=wi('o',l); y['o']=(w,)+mc(q*uv/16/UX,0)
            uf=u('fn',l); y['gf']=nrm(p['fn'][l].numpy(),uf); u1,u3=u('w1',l),u('w3',l)
            for k,uo in(('w1',u1),('w3',u3)): w,q=wi(k,l); y[k]=(w,)+mc(q*uf/uo)
            a=np.arange(-128,128)*u1; y['silu']=np.clip(np.round(a/(1+np.exp(-a))/u1),-128,127).astype(i64)
            gc=max(1,round(np.log2(u('g',l)/(u1*u3)))); y['gc']=gc; ug=u1*u3*2**gc
            w,q=wi('w2',l); y['w2']=(w,)+mc(q*ug/UX,0); s.lay.append(y)
        s.gn=nrm(p['n'].numpy(),s.un)
        s.lu=UX*s.un*256   # one logit unit in nats: acc*me/256 -> acc*E*un real = acc*(me*UX)*un
        r=(np.arange(256)+.5)/256; s.GN=np.round(-temp*np.log(-np.log(r))/s.lu).astype(i64); s.mx={}
    def chk(s,n,a): m=int(np.abs(a).max()); s.mx[n]=max(s.mx.get(n,0),m); return a
    def norm(s,x,gn):
        g,n=gn; mx=np.abs(x).max(-1,keepdims=True); mx=np.maximum(mx,1); sh=np.zeros_like(mx)
        for _ in range(15): sh+=((mx<<sh)<16384)
        X=x<<sh; y=X>>8; ss=(y*y).sum(-1,keepdims=True); j=np.zeros_like(ss)
        for _ in range(6): j+=((ss<<(2*j))<2**18)
        r=RS[np.minimum(255,(ss<<(2*j))>>12)]; M=(g*r)>>8; P=mul168(X,M); c=n-j; s.chk('minus c',-c)
        assert (c>=1).all(); return sat8((P>>c)+((P>>(c-1))&1))
    def mat(s,n,h,w): # w=(W,m,c)
        a=s.chk(n,h@w[0].T)
        if w[2]<0: a=s.chk(n+'<<',a<<-w[2])
        R=mul168(a,w[1]); return rshr(R,w[2]) if w[2]>0 else R
    def rope(s,x,pos): # x [...,T,heads,8]
        ph=((pos[:,None]*PF+128)>>8)&255; si=ST[ph][:,None]; co=ST[(ph+64)&255][:,None]; a,b=x[...,0::2],x[...,1::2]
        o=np.empty_like(x); o[...,0::2]=sat8((a*co-b*si+64)>>7); o[...,1::2]=sat8((a*si+b*co+64)>>7); return o
    def fwd(s,tok,st=None,pos=0,tr=None):
        B_,T=tok.shape; x=s.E[tok]*s.me[tok][...,None]; ps=np.arange(pos,pos+T); st=[] if st is None else st; t=tr.append if tr is not None else (lambda z:0)
        for l,y in enumerate(s.lay):
            h=s.norm(x,y['ga']); t(('h',h))
            q=s.rope(sat8(s.mat('q',h,y['q'])).reshape(B_,T,NH,HD),ps); k=s.rope(sat8(s.mat('k',h,y['k'])).reshape(B_,T,NK,HD),ps)
            v=sat8(s.mat('v',h,y['v'])).reshape(B_,T,NK,HD); K=(k>>4)+8; W=(v>>4)+8; t(('q',q));t(('K',K));t(('V',W))
            if len(st)>l: K=np.concatenate((st[l][0],K),1); W=np.concatenate((st[l][1],W),1); st[l]=(K,W)
            else: st.append((K,W))
            KK=np.repeat(K,NH//NK,2).transpose(0,2,1,3); WW=np.repeat(W,NH//NK,2).transpose(0,2,1,3)
            S=s.chk('score',q.transpose(0,2,1,3)@(2*KK-15).transpose(0,1,3,2)); Tk=K.shape[1]
            mask=np.arange(Tk)[None,:]<=ps[:,None]; S2=np.where(mask,S,-10**6); d=S2.max(-1,keepdims=True)-S2; d=d>>y['es']; e=np.where(d<128,y['ex'][np.minimum(d,127)],0)
            s.act=getattr(s,'act',[]); s.act.append((e>0).sum()/mask.sum()/B_/NH)
            es=e.sum(-1,keepdims=True); ac=s.chk('vacc',e@WW); a=(16*ac)//es-120; a=a.transpose(0,2,1,3).reshape(B_,T,D); t(('a',a))
            x=s.chk('x',x+s.mat('o',a,y['o'])); t(('x',x))
            h=s.norm(x,y['gf']); a1=sat8(s.mat('w1',h,y['w1'])); b=sat8(s.mat('w3',h,y['w3'])); t(('hf',h))
            g=sat8(rshr(y['silu'][a1+128]*b,y['gc'])); t(('g',g)); x=s.chk('x',x+s.mat('w2',g,y['w2'])); t(('x',x))
        h=s.norm(x,s.gn); t(('hn',h)); a=s.chk('logit',h@s.E.T); return mul168(a,s.me)
    def nll(s,tok):
        lo=torch.tensor(s.fwd(tok[:,:-1])*s.lu).float(); return F.cross_entropy(lo.flatten(0,1),torch.tensor(tok[:,1:]).flatten()).item()
    def gen(s,n,seed=0,prompt=(1,),greedy=False,B=1):
        r=np.random.RandomState(seed); t=np.array([list(prompt)]*B); out=t; st=[]; pos=0
        while out.shape[1]<n:
            lo=s.fwd(t,st,pos)[:,-1]; pos+=t.shape[1]; t=(lo+(0 if greedy else s.GN[r.randint(0,256,lo.shape)])).argmax(-1)[:,None]; out=np.concatenate((out,t),1)
        return out
if __name__=='__main__':   # usage: python3 intm.py q4.pt  - checks the integer model loses nothing
    import sys; from qat import U,ans_ce
    m=IM(torch.load(sys.argv[1]),U); tok=torch.load('data.pt')[:96,:100].long()
    lo=torch.tensor(m.fwd(tok[:,:-1].numpy().astype(i64))*m.lu).float()
    print('integer model answer loss %.3f'%ans_ce(lo,tok))
    big={k:v for k,v in m.mx.items() if k!='minus c'}; worst=max(big,key=big.get)
    print('largest 16-bit value: %s %d of 32767'%(worst,big[worst])); assert big[worst]<30000,'too close to overflowing'
