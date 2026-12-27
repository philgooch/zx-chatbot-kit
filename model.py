import torch,struct,os,numpy as np,torch.nn.functional as F
torch.set_num_threads(2)
raw=open(os.environ.get('MODEL','model.bin'),'rb').read(); C=struct.unpack('7i',raw[:28]); D,H,L,NH,NK,V,S=C; V=abs(V); HD=D//NH
w=np.frombuffer(raw,np.float32,offset=28).copy(); o=0
def take(*s):
    global o; n=int(np.prod(s)); r=torch.from_numpy(w[o:o+n].reshape(s)); o+=n; return r
P={}
P['emb']=take(V,D); P['an']=take(L,D); P['q']=take(L,D,D); P['k']=take(L,NK*HD,D); P['v']=take(L,NK*HD,D); P['o']=take(L,D,D)
P['fn']=take(L,D); P['w1']=take(L,H,D); P['w2']=take(L,D,H); P['w3']=take(L,H,D); P['n']=take(D)
def vocab():
    b=open(os.environ.get('TOK','vocab.bin'),'rb').read(); m,=struct.unpack('i',b[:4]); p=4; r=[]
    for i in range(V):
        sc,n=struct.unpack('fi',b[p:p+8]); p+=8; r.append((b[p:p+n],sc)); p+=n
    return r
voc=vocab()
def dec(t):
    out=b''
    for i,x in enumerate(t):
        s=voc[x][0]
        if x<3: out+=b' | ' if i else b''; continue
        if s.startswith(b'<0x') : s=bytes([int(s[3:5],16)])
        out+=s
    return out.decode('utf8','replace')
fr=1.0/(10000**(torch.arange(0,HD,2).float()/HD))
an=torch.outer(torch.arange(S).float(),fr); COS,SIN=an.cos(),an.sin()
def rope(x,c,s): # x [...,T,heads,HD]
    a,b=x[...,0::2],x[...,1::2]; return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)
def norm(x,g): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)*g
def fwd(p,tok,cache=None,pos=0,qz=None):
    q_=qz or (lambda n,x:x)
    B,T=tok.shape; x=p['emb'][tok]; c=COS[pos:pos+T,None]; s=SIN[pos:pos+T,None]
    for l in range(L):
        h=q_('an',norm(x,p['an'][l]))
        q=(h@p['q'][l].T).view(B,T,NH,HD); k=(h@p['k'][l].T).view(B,T,NK,HD); v=(h@p['v'][l].T).view(B,T,NK,HD)
        q,k=q_('q',rope(q,c,s)),q_('k',rope(k,c,s)); v=q_('v',v)
        if cache is not None:
            if len(cache)>l: k=torch.cat((cache[l][0],k),1); v=torch.cat((cache[l][1],v),1); cache[l]=(k,v)
            else: cache.append((k,v))
        r=NH//NK; K=k.repeat_interleave(r,2).transpose(1,2); W=v.repeat_interleave(r,2).transpose(1,2)
        a=q.transpose(1,2)@K.transpose(2,3)/HD**.5
        if T>1: a=a+torch.full((T,K.shape[2]),float('-inf')).triu(1+K.shape[2]-T)
        a=(a.softmax(-1)@W).transpose(1,2).reshape(B,T,D)
        x=x+q_('ao',q_('ai',a)@p['o'][l].T)
        h=q_('fn',norm(x,p['fn'][l])); g=q_('g',F.silu(q_('w1',h@p['w1'][l].T))*q_('w3',h@p['w3'][l].T))
        x=x+q_('fo',g@p['w2'][l].T)
    return q_('n',norm(x,p['n']))@p.get('head',p['emb']).T
@torch.no_grad()
def gen(p,B,n,temp=1.0,seed=0,prompt=(1,),qz=None):
    g=torch.Generator().manual_seed(seed); t=torch.tensor([list(prompt)]*B); c=[]; out=t; pos=0
    while out.shape[1]<n:
        lo=fwd(p,t,c,pos,qz)[:,-1]; pos+=t.shape[1]
        t=lo.argmax(-1,keepdim=True) if temp==0 else torch.multinomial((lo/temp).softmax(-1),1,generator=g); out=torch.cat((out,t),1)
    return out
