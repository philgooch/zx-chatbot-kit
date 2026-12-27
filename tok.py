"""Step 2: 512-piece vocabulary, and an encoder that does exactly what the Z80 does:
start from single characters, then for each piece in order, join any neighbouring pair that spells it."""
import json,re,struct,collections,sys,numpy as np,torch
SEP=3
def chunks(t): return re.findall(r" ?[A-Za-z']+| ?[0-9]+| ?[^A-Za-z0-9\s]+| +",t)
def train(texts,size=512):
    cnt=collections.Counter(c for t in texts for c in chunks(t))
    chars=sorted({ch for w in cnt for ch in w})
    pieces=['<unk>','<s>','</s>','\n']+chars
    words={tuple(w):n for w,n in cnt.items()}
    while len(pieces)<size:
        pc=collections.Counter()
        for w,n in words.items():
            for a,b in zip(w,w[1:]): pc[a,b]+=n
        (a,b),_=pc.most_common(1)[0]; m=a+b
        if m in pieces: raise SystemExit('dup '+m)
        pieces.append(m); nw={}
        for w,n in words.items():
            o=[];i=0
            while i<len(w):
                if i<len(w)-1 and w[i]==a and w[i+1]==b: o.append(m); i+=2
                else: o.append(w[i]); i+=1
            nw[tuple(o)]=nw.get(tuple(o),0)+n
        words=nw
    return pieces
class Enc:
    def __init__(s,pieces):
        s.p=pieces; s.ch={x:i for i,x in enumerate(pieces) if i>=3 and len(x)==1}; s.idx={x:i for i,x in enumerate(pieces)}
        s.multi=[x for i,x in enumerate(pieces) if i>=3 and len(x)>1]; s.cache={}
    def seg(s,w):  # the Z80 algorithm, on one space-led segment
        if w in s.cache: return s.cache[w]
        t=[c for c in w if c in s.ch]
        for m in s.multi:
            if len(t)<2: break
            if m not in w: continue
            i=0
            while i<len(t)-1:
                if t[i]+t[i+1]==m: t[i]=m; del t[i+1]
                i+=1
        r=[s.idx[x] for x in t]; s.cache[w]=r; return r
    def enc(s,text):  # text gets a space in front, as on the Spectrum
        return [i for w in re.findall(r' ?[^ ]+| ',' '+text) for i in s.seg(w)]
    def dec(s,ids): return ''.join(s.p[i] for i in ids if i>=3)
def save(pieces,f):
    b=struct.pack('i',max(len(x.encode()) for x in pieces))
    for x in pieces: e=x.encode(); b+=struct.pack('fi',0.0,len(e))+e
    open(f,'wb').write(b)
if __name__=='__main__':
    L=[json.loads(l) for l in open('corpus.jsonl')]
    P=train([' '+q for q,a in L[:60000]]+[' '+a for q,a in L[:60000]])
    save(P,'vocab.bin'); E=Enc(P); print('pieces',len(P),'string bytes',sum(len(x)+1 for x in P)); print(P[60:140])
    seqs=[]; drop=0
    for q,a in L:
        t=[1]+E.enc(q)+[SEP]+E.enc(a)+[2]
        if len(t)>128: drop+=1; continue
        seqs.append(t)
    ln=np.array([len(t) for t in seqs]); print('kept',len(seqs),'dropped',drop,'len mean %.1f max %d p99 %d'%(ln.mean(),ln.max(),np.percentile(ln,99)))
    qn=np.array([t.index(SEP) for t in seqs]); print('prompt tokens mean %.1f max %d'%(qn.mean(),qn.max()))
    X=torch.zeros(len(seqs),128,dtype=torch.int16)
    for i,t in enumerate(seqs): X[i,:len(t)]=torch.tensor(t)
    torch.save(X,'data.pt'); print(E.dec(seqs[0]))
