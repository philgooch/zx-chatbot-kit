import re,sys
from skoolkit.snapshot import Snapshot
from skoolkit.simutils import from_snapshot,PC,T
from skoolkit import CCMIOSimulator
from skoolkit.pagingtracer import PagingTracer
sym={m[0]:int(m[1],16) for m in re.findall(r'^(\w+)\s+EQU 0?(\w+)H',open('full48.sym').read(),re.M)}
class Tr(PagingTracer):
    def __init__(s,sim,o): s.simulator=sim; s.keys={}; s.border=0; s.out7ffd=o; s.outfffd=0; s.ay=[0]*16; s.outfe=0
    def read_port(s,r,p):
        if p%2: return 0xFF
        v=0xFF
        for row,bits in s.keys.items():
            if not (p>>8)&(1<<row): v&=~bits
        return v
class M:
    def __init__(m,f):
        sn=Snapshot.get(f); m.s=from_snapshot(CCMIOSimulator,sn); m.tr=Tr(m.s,sn.out7ffd); m.s.set_tracer(m.tr,True,True); m.r=m.s.registers; m.mem=m.s.memory
    def rd(m,a,n=1): return bytes(m.mem[i] for i in range(a,a+n))
    def wr(m,a,b):
        for i,x in enumerate(b): m.mem[a+i]=x
    def go(m,stop,secs=60):
        m.s.trace(m.r[PC],stop,0,m.r[T]+int(secs*3546900),True,None,None,[0]*8,None,None); return m.r[PC]==stop
    def to(m,n,secs=60):
        a=sym[n] if isinstance(n,str) else n; assert m.go(a,secs),(n,hex(m.r[PC]))
    def step(m): m.s.trace(m.r[PC],65536,1,0,True,None,None,[0]*8,None,None)
