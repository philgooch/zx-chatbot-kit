import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'.')
from shot import *; from PIL import Image
m=M('zadok.z80'); m.go(1,1); a=shot(m)
for c in 'what about devil reef': press(m,c)
b=shot(m,1); m.tr.keys={6:1}; m.go(sym['gen'],3); m.tr.keys={}
m.go(1,40); c=shot(m); m.go(sym['done1'],900); d=shot(m)
Image.fromarray(np.concatenate([np.concatenate([a,b],1),np.concatenate([c,d],1)],0)).resize((1024,768),0).save('scr.png')
