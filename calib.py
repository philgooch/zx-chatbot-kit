"""Step 4: measure the number ranges inside the trained model, to choose fixed-point units."""
import torch,numpy as np,json
from model import P,fwd,L
X=torch.load('data.pt').long()[:256,:100]; st={}
def qz(n,x): st.setdefault(n,[]).append(x.detach().abs().flatten()); return x
with torch.no_grad(): fwd(P,X,qz=qz)
U={}
for n,v in st.items():
    U[n]=[]
    for t in v:
        t=t[t>0] if (t>0).any() else t
        if n in('k','v'): U[n].append(round(float(torch.quantile(t[::max(1,len(t)//200000)],.9995))/8,5))
        elif n in('ao','fo'): continue
        else: U[n].append(round(float(torch.quantile(t[::max(1,len(t)//200000)],.99995))/127,5))
    if not U[n]: del U[n]
U['ai']=[v/16 for v in U['v']]
x=P['emb'][X]; mx=[]
def qx(n,y):
    return y
print(json.dumps(U)); json.dump(U,open('units.json','w'))
