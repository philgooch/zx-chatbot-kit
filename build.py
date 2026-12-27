"""Step 7: pack the weights and tables into Spectrum memory banks, assemble the engine, write the tape.
Usage: python3 build.py [CHECKPOINT]      (default: the last q*.pt). Settings come from config.json."""
import sys,subprocess,struct,numpy as np,torch,re,json,glob
from intm import IM,ST,PF,RS,voc,L,V; from qat import U
cfg=json.load(open('config.json')); NAME=cfg['name']
ckf=sys.argv[1] if len(sys.argv)>1 else sorted(glob.glob('q*.pt'))[-1]; print('using',ckf)
m=IM(torch.load(ckf),U,temp=cfg.get('temperature',.3))
b8=lambda a:(np.asarray(a).astype(int)&255).astype(np.uint8).tobytes(); w16=lambda a:np.asarray(a).astype('<i2').tobytes()
def p2(W): # rows x inputs, odd values -3..3 -> bytes, 4 to a byte
    d=((W+3)//2).reshape(W.shape[0],-1,4); return (d[...,0]|d[...,1]<<2|d[...,2]<<4|d[...,3]<<6)
# addresses
A=dict(ACC=0x9800,X=0x9960,XN=0x99E0,HV=0x9A60,Q=0x9AA0,HA=0x9AE0,KV=0x9B20,G=0x9B40,G3=0x9BF0,VACC=0x9C9C,ESUM=0x9CAC,ANG=0x9CB0,LINE=0x9CC0,TEXT=0x9CE0,
 QS=0x9000,PT=0x9400,ST=0x9500,RS=0x9600,SCORE=0x9700, SILU=0x6000,GUM=0x6500,ME=0x6700,TIX=0x6900,STR=0x6D00,LOGIT=0x7C00,TOKS=0x7A00)
lay=[];o=0xD000
for n,s in(('L_Q',1024),('L_K',512),('L_V',512),('L_O',1024),('L_W1',2752),('L_W3',2752),('L_W2',2816),('L_MQ',64),('L_MK',32),('L_MV',32),('L_MO',64),('L_M1',172),('L_M3',172),('L_M2',64),('L_GA',64),('L_GF',64),('L_SH',11)): A[n]=o; lay.append((n,o,s)); o+=s
A['L_EX']=0xFF80; assert o<=0xFF80,hex(o)
banks={}
em=m.E+15>>1; em=em.reshape(V,32,2); em=(em[...,0]|em[...,1]<<4); banks[0]=b8(em[:,:16])+b8(em[:,16:]); assert len(banks[0])==16384
for l,(y,bk) in enumerate(zip(m.lay,(1,3,4,6,7))):
    buf=bytearray(16384)
    def put(n,b,size=None): a=A[n]-0xC000; buf[a:a+len(b)]=b; assert size is None or len(b)==size,(n,len(b))
    sz={n:s for n,_,s in lay}
    for n,k in(('L_Q','q'),('L_K','k'),('L_V','v'),('L_O','o'),('L_W1','w1'),('L_W3','w3')): put(n,b8(p2(y[k][0])),sz[n])
    W=np.concatenate((y['w2'][0],np.full((64,4),-3)),1); W=p2(W); put('L_W2',b8(W[:,:16])+b8(W[:,16:32])+b8(W[:,32:]),sz['L_W2'])
    for n,k in(('L_MQ','q'),('L_MK','k'),('L_MV','v'),('L_MO','o'),('L_M1','w1'),('L_M3','w3'),('L_M2','w2')): assert 0<=y[k][1].min() and y[k][1].max()<256; put(n,b8(y[k][1]),sz[n])
    put('L_GA',b8(y['ga'][0])); put('L_GF',b8(y['gf'][0])); put('L_EX',b8(y['ex']),128)
    put('L_SH',b8([y[k][2] for k in('q','k','v','o','w1','w3','w2')]+[y['ga'][1],y['gf'][1],y['gc'],y['es']]),11); banks[bk]=bytes(buf)
f=np.arange(512)**2//4; qs=b8(f)+b8(f>>8)
lowc=qs+b8([(i>>4)*(i&15) for i in range(256)])+b8(ST)+b8(RS)                    # 9000-96FF
hi=b''.join(b8(np.roll(y['silu'],128)) for y in m.lay)+b8(m.GN)+b8(m.GN>>8)+b8(m.me)    # 6000-68FF
st=b'';ix=[]
for s,_ in voc:
    if re.fullmatch(rb'<0x..>',s): s=bytes([int(s[3:5],16)])
    ix.append(A['STR']+len(st)); st+=bytes([len(s)])+s
hi+=np.array(ix,'<u2').tobytes()+st; assert 0x6000+len(hi)<=A['TOKS'],hex(0x6000+len(hi))
open('layout.inc','w').write(''.join(f'{k:7} equ 0{v:04X}h\n' for k,v in A.items() if k!='STR')+f'GNSH    equ {m.gn[1]}\n')
ui=open('engine/ui.asm').read()
pad=lambda t:t[:32].ljust(32)
for k,v in {'TITLE':pad(cfg['title'][:13].ljust(14)+'260,032 parameters'),'ASK1':pad(cfg['ask'][0]),'ASK2':pad(cfg['ask'][1]),'DEFAULT':cfg['default'][:62]}.items(): ui=ui.replace('{{'+k+'}}',v)
lines=open('engine/llama.asm').read().replace('include "ui.asm"',ui).replace('        include "layout.inc"\n',open('layout.inc').read())
cut=lines.index('codeend:')
data='PF:     defw '+','.join(map(str,PF))+'\nGN:     '+'\n        '.join('defb '+','.join(map(str,m.gn[0][i:i+16])) for i in range(0,64,16))+'\n'
open('full.asm','w').write(lines[:cut]+data+lines[cut:])
subprocess.run('pasmo full.asm code.bin full.sym',shell=True,check=True); code=open('code.bin','rb').read(); print('code',len(code)); assert len(code)<=0x1000
main=code.ljust(0x1000,b'\0')+lowc; assert len(main)==0x1700
def blk(f,d):
    d=bytes([f])+d; x=0
    for c in d:x^=c
    return struct.pack('<H',len(d)+1)+d+bytes([x])
TK={'CLEAR':0xFD,'LOAD':0xEF,'CODE':0xAF,'POKE':0xF4,'OUT':0xDF,'RANDOMIZE':0xF9,'USR':0xC0,'BORDER':0xE7,'PAPER':0xDA,'INK':0xD9,'CLS':0xFB,'FOR':0xEB,'TO':0xCC,'NEXT':0xF3,'READ':0xE3,'DATA':0xE4,'PRINT':0xF5}
def basic(ls):
    p=b''
    for l in ls:
        n,r=l.split(' ',1); o=b''
        for t in re.findall(r'"[^"]*"|[A-Z]+|\d+|[^\s]',r):
            o+=bytes([TK[t]]) if t in TK else t.encode()+(bytes([14,0,0])+struct.pack('<H',int(t))+b'\0' if t.isdigit() else b'')
        p+=struct.pack('>H',int(n))+struct.pack('<H',len(o)+1)+o+b'\r'
    return p
B=basic(['10 CLEAR 24575: BORDER 0: PAPER 0: INK 7: CLS: PRINT "'+cfg.get('loading','Loading...')+'"','20 LOAD ""CODE 24576: LOAD ""CODE 32768','30 FOR i=1 TO 6: READ b: POKE 23388,16+b: OUT 32765,16+b: LOAD ""CODE 49152: NEXT i','40 RANDOMIZE USR 32768','50 DATA 0,1,3,4,6,7'])
tap=blk(0,b'\0'+NAME[:10].ljust(10).encode()+struct.pack('<HHH',len(B),10,len(B)))+blk(255,B)
def cod(n,a,d): return blk(0,b'\3'+n.ljust(10).encode()+struct.pack('<HHH',len(d),a,32768))+blk(255,d)
tap+=cod('words',24576,hi)+cod('engine',32768,main)
for b in(0,1,3,4,6,7): d=banks[b]; tap+=cod('vocab' if b==0 else 'layer %d'%((1,3,4,6,7).index(b)+1),49152,d)
open(NAME+'.tap','wb').write(tap); print('tap',len(tap),'tables end %04X'%(0x6000+len(hi)))
import shutil; shutil.copy('full.asm',NAME+'.asm'); print('wrote',NAME+'.tap','and',NAME+'.asm (the complete engine source)')
