from emu import *; import numpy as np; from PIL import Image
P=np.array([[(i>>1&1)*v,(i>>2&1)*v,(i&1)*v] for v in(215,255) for i in range(8)],np.uint8)
def shot(m,flash=0):
    mem=np.frombuffer(m.rd(0x4000,6912),np.uint8); o=np.zeros((192,256,3),np.uint8)
    for y in range(192):
        b=np.unpackbits(mem[(y&0xC0)<<5|(y&7)<<8|(y&0x38)<<2:][:32]); a=np.repeat(mem[6144+(y>>3)*32:][:32],8).astype(int); br=(a>>6&1)*8
        b=np.where((a>>7)&flash,1-b,b); o[y]=P[np.where(b,(a&7)+br,(a>>3&7)+br)]
    return o
KEYS={c:(r,1<<b) for r,row in enumerate(['\1zxcv','asdfg','qwert','12345','09876','poiuy','\rlkjh',' \2mnb']) for b,c in enumerate(row)}
def press(m,ch,fr=5):
    k={}
    for c in ([ch.lower()]+(['\1'] if ch.isupper() else [])): r,b=KEYS[c]; k[r]=k.get(r,0)|b
    m.tr.keys=k; m.go(1,fr/50); m.tr.keys={}; m.go(1,fr/50)
