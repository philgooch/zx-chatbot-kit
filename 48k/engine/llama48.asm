; ---------------------------------------------------------------
; A looped transformer chatbot for the 48K ZX Spectrum
;
; One transformer block (MacroStories design) run four times with the
; same weights. Hidden size 32, two attention heads sharing one 16-wide
; key/value head, a 48-wide SwiGLU layer, rotary positions, RMS norm, a
; value residual on passes 2 to 4, and whole-word tokens. All weights
; are 4 bits. No floating point, no memory paging.
;
; Addresses and sizes come from build48.py (layout48.inc).
; ---------------------------------------------------------------
        include "layout48.inc"

DIM     equ 32
HID     equ 48
CTX     equ 64
TL      equ TAB/256             ; lookup tables: two pages for even inputs
TH      equ TAB/256+2           ; and two for odd inputs
C_MQ    equ 0                   ; inside each pass's block of numbers
C_MK    equ 32
C_MV    equ 48
C_MO    equ 64
C_M1    equ 96
C_M3    equ 144
C_M2    equ 192
C_GA    equ 224
C_GF    equ 256
C_SH    equ 288                 ; shifts: q k v o w1 w3 w2, norm a, norm f, gc, es, lam
PSZ     equ 300

        org  CODE
        jp   start
seed:   defw 0                  ; not zero: use this as the random seed

; ===============================================================
; Lookup tables for a matrix times a vector, with 4-bit weights
;
; Each weight byte holds two weights: the low nibble for an even input,
; the high nibble for an odd one. For every input x there is a 16-entry
; table of (2n-15)*x, so each weight costs one lookup and one add.
; Even inputs' tables sit at TL:k*16+n, odd inputs' at TH:n*16+k, so
; the nibble picks the entry with just an AND and an OR.
; ===============================================================

; Build tables for B signed inputs at HL, the first going in slot C
mktabs: ld   a,(hl)
        inc  hl
        push hl
        push bc
        ld   l,a
        rla
        sbc  a,a
        ld   h,a                ; HL = x
        ld   d,h
        ld   e,l
        sla  e
        rl   d                  ; DE = 2x
        call x15
        call neghl              ; HL = -15x
        pop  bc
        push bc
        ld   a,c
        rra
        jr   c,mtodd
        ld   a,c                ; even slot 2k: offset k*16, step 1
        add  a,a
        add  a,a
        add  a,a
        ld   c,a
        ld   b,TL
        ld   a,1
        jr   mtgo
mtodd:  ld   a,c                ; odd slot 2k+1: offset k, step 16
        srl  a
        ld   c,a
        ld   b,TH
        ld   a,16
mtgo:   ld   (mtst+1),a
        ld   a,16
mtl:    ex   af,af'
        ld   a,l
        ld   (bc),a
        inc  b
        ld   a,h
        ld   (bc),a
        dec  b
        add  hl,de
        ld   a,c
mtst:   add  a,0
        ld   c,a
        ex   af,af'
        dec  a
        jr   nz,mtl
        pop  bc
        pop  hl
        inc  c
        djnz mktabs
        ret

; Add B rows of lookups into the 16-bit totals at ACC. DE = weights,
; HL = where to start in a row: rowb0 for 16 bytes, rowb8 for the last 8
rows:   ld   (rowjp+1),hl
        ld   a,b
        ld   (mtsp),sp
        ex   de,hl
        ld   sp,hl
        exx
        ld   b,a
        ld   hl,ACC
        exx
row1:   exx
        ld   a,(hl)
        ld   ixl,a
        inc  hl
        ld   a,(hl)
        ld   ixh,a
        dec  hl
        exx
rowjp:  jp   rowb0
        include "rows48.inc"
        exx
        ld   a,ixl
        ld   (hl),a
        inc  hl
        ld   a,ixh
        ld   (hl),a
        inc  hl
        dec  b
        exx
        jp   nz,row1
        ld   sp,(mtsp)
        ret

clracc: ld   hl,ACC
        ld   de,ACC+1
        ld   bc,127
        ld   (hl),0
        ldir
        ret

; ===============================================================
; Arithmetic
; ===============================================================

; HL = A * E, unsigned (shift and add)
mulu:   ld   h,a
        ld   l,0
        ld   d,0
        ld   b,8
mu1:    add  hl,hl
        jr   nc,mu2
        add  hl,de
mu2:    djnz mu1
        ret

; HL = A * E, signed
muls:   ld   d,a
        xor  e
        push af
        ld   a,e
        or   a
        jp   p,ms1
        neg
        ld   e,a
ms1:    ld   a,d
        or   a
        jp   p,ms2
        neg
ms2:    call mulu
        pop  af
        ret  p
neghl:  xor  a
        sub  l
        ld   l,a
        sbc  a,a
        sub  h
        ld   h,a
        ret

x15:    push de                 ; HL = HL * 15
        ld   d,h
        ld   e,l
        add  hl,hl
        add  hl,hl
        add  hl,hl
        add  hl,hl
        or   a
        sbc  hl,de
        pop  de
        ret

; HL = HL * A / 256: HL signed (rounding towards zero), A unsigned
scale:  bit  7,h
        jr   z,scpos
        ld   d,a
        call neghl
        ld   a,d
        call scpos
        jr   neghl
scpos:  push hl
        ld   e,l
        ld   d,a
        push de
        call mulu
        ld   a,h
        pop  de
        pop  hl
        ld   e,h
        push af
        ld   a,d
        call mulu
        pop  af
        add  a,l
        ld   l,a
        ret  nc
        inc  h
        ret

; Shift HL right B places (at least 1), rounding, and clamp into A
clamp:  sra  h
        rr   l
        djnz clamp
        ld   a,l
        adc  a,0
        ld   l,a
        ld   a,h
        adc  a,0
        ld   h,a
clamp0: ld   a,l                ; clamp HL into A as it is
        rla
        ld   a,h
        adc  a,0
        ld   a,l
        ret  z
        ld   a,h
        rla
        ld   a,127
        ret  nc
        ld   a,128
        ret

; B totals at ACC to bytes at DE: times the row's scale at HL, then
; shifted by C (negative: shift left first)
tobytes:
        ld   ix,ACC
        ld   a,c
        ld   (tbs+1),a
tb1:    push bc
        push de
        push hl
        ld   a,(hl)
        ld   l,(ix+0)
        ld   h,(ix+1)
        call preshift
        call scale
tbs:    ld   b,0
        call shclamp
        pop  hl
        pop  de
        ld   (de),a
        inc  de
        inc  hl
        inc  ix
        inc  ix
        pop  bc
        djnz tb1
        ret
shclamp:
        ld   a,b
        dec  a
        jp   p,clamp
        jr   clamp0
preshift:
        bit  7,c
        ret  z
        ld   b,a
ps1:    add  hl,hl
        inc  c
        jr   nz,ps1
        ld   a,b
        ret

; Add DIM scaled totals into X. HL = row scales, C = shift (0 or less)
addx:   ld   ix,ACC
        ld   de,X
        ld   b,DIM
ax1:    push bc
        push de
        push hl
        ld   a,(hl)
        ld   l,(ix+0)
        ld   h,(ix+1)
        call preshift
        call scale
        ex   de,hl
        pop  bc
        pop  hl
        ld   a,(hl)
        add  a,e
        ld   (hl),a
        inc  hl
        ld   a,(hl)
        adc  a,d
        ld   (hl),a
        inc  hl
        ex   de,hl
        ld   h,b
        ld   l,c
        inc  hl
        inc  ix
        inc  ix
        pop  bc
        djnz ax1
        ret

; ===============================================================
; Normalise: HV = X * gains / (root mean square of X). HL = gains, A = shift
; ===============================================================
norm:   ld   (nmsh+1),a
        ld   (nmg+2),hl
        ld   hl,X
        ld   bc,1
        ld   a,DIM
nm1:    ex   af,af'
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        bit  7,d
        jr   z,nm2
        xor  a
        sub  e
        ld   e,a
        sbc  a,a
        sub  d
        ld   d,a
nm2:    ld   a,c
        sub  e
        ld   a,b
        sbc  a,d
        jr   nc,nm3
        ld   b,d
        ld   c,e
nm3:    ex   af,af'
        dec  a
        jr   nz,nm1
        ld   h,b
        ld   l,c
        ld   b,0
nm4:    bit  6,h
        jr   nz,nm5
        add  hl,hl
        inc  b
        jr   nm4
nm5:    ld   a,b
        inc  a
        ld   (nmup+1),a
        ld   hl,X
        ld   ix,XN
        exx
        ld   hl,0
        ld   c,0
        exx
        ld   a,DIM
nm6:    ex   af,af'
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        ex   de,hl
nmup:   ld   b,0
        jr   nm8
nm7:    add  hl,hl
nm8:    djnz nm7
        ld   (ix+0),l
        ld   (ix+1),h
        inc  ix
        inc  ix
        ld   a,h
        ex   de,hl
        or   a
        jp   p,nm9
        neg
nm9:    push hl                 ; add its top byte squared to C'HL'
        ld   e,a
        call mulu
        push hl
        exx
        pop  de
        add  hl,de
        jr   nc,nm10
        inc  c
nm10:   exx
        pop  hl
        ex   af,af'
        dec  a
        jr   nz,nm6
        exx
        ld   b,0
nm11:   ld   a,c
        cp   4
        jr   nc,nm12
        add  hl,hl
        rl   c
        add  hl,hl
        rl   c
        inc  b
        jr   nm11
nm12:   cp   16
        ld   e,255
        jr   nc,nm13
        ld   a,h
        and  0F0h
        or   c
        rrca
        rrca
        rrca
        rrca
        ld   e,a
nm13:   ld   d,RS/256
        ld   a,(de)
        ld   (nmr+1),a
nmsh:   ld   a,0
        sub  b
        ld   (nmdn+1),a
        exx
        ld   hl,XN
        ld   de,HV
nmg:    ld   ix,0
        ld   b,DIM
nm14:   push bc
        push de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        push hl
        push de
        ld   e,(ix+0)
        inc  ix
nmr:    ld   a,0
        call mulu
        ld   a,h
        pop  hl
        call scale
nmdn:   ld   b,0
        call clamp
        pop  hl
        pop  de
        ld   (de),a
        inc  de
        pop  bc
        djnz nm14
        ret

; ===============================================================
; Rotary position: turn each pair of bytes at HL (B heads of 16)
; ===============================================================
rope:   push bc
        ld   ix,ANG
        ld   b,8
rp1:    push bc
        ld   a,(ix+0)
        ld   (rpa+1),a
        inc  ix
        push hl
        ld   c,(hl)
        inc  hl
        ld   b,(hl)
        ld   (rpab),bc
rpa:    ld   a,0
        ld   l,a
        ld   h,ST/256
        ld   a,(hl)
        ld   (rps),a
        ld   a,l
        add  a,64
        ld   l,a
        ld   a,(hl)
        ld   (rpc),a
        ld   e,c                ; a*cos - b*sin
        call muls
        push hl
        ld   a,(rpab+1)
        ld   e,a
        ld   a,(rps)
        call muls
        ex   de,hl
        pop  hl
        or   a
        sbc  hl,de
        call r7
        ld   (rpt),a
        ld   a,(rpab)           ; a*sin + b*cos
        ld   e,a
        ld   a,(rps)
        call muls
        push hl
        ld   a,(rpab+1)
        ld   e,a
        ld   a,(rpc)
        call muls
        pop  de
        add  hl,de
        call r7
        pop  hl
        ld   b,a
        ld   a,(rpt)
        ld   (hl),a
        inc  hl
        ld   (hl),b
        inc  hl
        pop  bc
        djnz rp1
        pop  bc
        djnz rope
        ret
r7:     ld   b,7
        jp   clamp

angles: ld   ix,ANG             ; the eight angles for this position
        ld   hl,PF
        ld   b,8
an1:    push bc
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        push hl
        ld   a,(pos)
        ld   hl,128
        ld   b,8
an2:    rra
        jr   nc,an3
        add  hl,de
an3:    sla  e
        rl   d
        djnz an2
        ld   (ix+0),h
        inc  ix
        pop  hl
        pop  bc
        djnz an1
        ret

; 16 signed bytes at HL to 4-bit values (x>>4)+8, two to a byte, at DE
remember:
        ld   b,8
re1:    ld   a,(hl)
        inc  hl
        xor  80h
        rrca
        rrca
        rrca
        rrca
        and  15
        ld   c,a
        ld   a,(hl)
        inc  hl
        xor  80h
        and  0F0h
        or   c
        ld   (de),a
        inc  de
        djnz re1
        ret

; Value residual: VB = (lam*VB + (64-lam)*V1 + 32) >> 6
vmix:   ld   hl,VB
        ld   de,V1
        ld   b,16
vm1:    push bc
        ld   a,(hl)
        ld   (vmv),a
        ld   a,(de)
        ld   (vmv1),a
        push hl
        push de
        ld   a,(vmv)
        ld   e,a
        ld   a,(lam)
        call muls
        ld   (vmt),hl
        ld   a,(vmv1)
        ld   e,a
        ld   a,(lam64)
        call muls
        ld   de,(vmt)
        add  hl,de
        ld   de,32
        add  hl,de
        ld   b,6
vm2:    sra  h
        rr   l
        djnz vm2
        call clamp0
        pop  de
        pop  hl
        ld   (hl),a
        inc  hl
        inc  de
        pop  bc
        djnz vm1
        ret

; ===============================================================
; Attention, for each of the two heads
; ===============================================================
attend: ld   hl,Q
        ld   (atq),hl
        ld   hl,HA
        ld   (ata+1),hl
        xor  a
        ld   (head),a
at1:    ld   hl,(atq)           ; this head's question, as tables
        ld   bc,1010h
        call mktabs
        ld   (atq),hl
        ld   hl,ACC             ; score every remembered key, starting
        ld   b,CTX              ; from 4000h to keep them positive
at1a:   ld   (hl),0
        inc  hl
        ld   (hl),40h
        inc  hl
        djnz at1a
        ld   de,(kcbase)
        ld   a,(pos)
        inc  a
        ld   b,a
        ld   hl,rowb8
        call rows
        ld   ix,ACC             ; the best score
        ld   a,(pos)
        inc  a
        ld   b,a
        ld   de,0
at2:    ld   l,(ix+0)
        ld   h,(ix+1)
        inc  ix
        inc  ix
        ld   a,d
        cp   h
        jr   c,at2b
        jr   nz,at2c
        ld   a,e
        cp   l
        jr   nc,at2c
at2b:   ld   d,h
        ld   e,l
at2c:   djnz at2
        ld   (best),de
        ld   hl,VACC            ; now blend the values (clears ESUM too)
        ld   b,34
at3:    ld   (hl),0
        inc  hl
        djnz at3
        ld   de,(vcbase)
        ld   ix,ACC
        ld   a,(pos)
        inc  a
        ld   b,a
at4:    push bc
        ld   hl,(best)          ; how far short of the best?
        ld   c,(ix+0)
        ld   b,(ix+1)
        inc  ix
        inc  ix
        or   a
        sbc  hl,bc
        ld   a,(esh)
        or   a
        jr   z,at5
at4a:   srl  h
        rr   l
        dec  a
        jr   nz,at4a
at5:    ld   a,h
        or   a
        jr   nz,at9
        ld   a,l
        cp   128
        jr   nc,at9
        push de                 ; e to the minus that, 0 to 15
        ld   e,a
        ld   d,0
        ld   hl,(exptr)
        add  hl,de
        ld   a,(hl)
        pop  de
        or   a
        jr   z,at9
        ld   c,a
        ld   hl,(ESUM)
        ld   b,0
        add  hl,bc
        ld   (ESUM),hl
        ld   a,c
        rlca
        rlca
        rlca
        rlca
        ld   c,a
        push ix
        push de
        ld   ix,VACC
        ld   h,PT/256
        ld   b,8
at6:    ld   a,(de)
        and  15
        or   c
        ld   l,a
        ld   a,(hl)
        add  a,(ix+0)
        ld   (ix+0),a
        jr   nc,at7
        inc  (ix+1)
at7:    ld   a,(de)
        inc  de
        rrca
        rrca
        rrca
        rrca
        and  15
        or   c
        ld   l,a
        ld   a,(hl)
        add  a,(ix+2)
        ld   (ix+2),a
        jr   nc,at8
        inc  (ix+3)
at8:    push de
        ld   de,4
        add  ix,de
        pop  de
        djnz at6
        pop  de
        pop  ix
at9:    ld   hl,8
        add  hl,de
        ex   de,hl
        pop  bc
        dec  b
        jp   nz,at4
        ld   hl,(ESUM)          ; weighted average: 16 * total / sum
        add  hl,hl
        add  hl,hl
        add  hl,hl
        ex   de,hl
        ld   ix,VACC
        ld   b,16
at10:   push bc
        ld   l,(ix+0)
        ld   h,(ix+1)
        inc  ix
        inc  ix
        ld   bc,800h
at11:   or   a
        sbc  hl,de
        jr   nc,at12
        add  hl,de
        scf
at12:   ccf
        rl   c
        add  hl,hl
        djnz at11
        ld   a,c
        sub  120
ata:    ld   hl,0
        ld   (hl),a
        inc  hl
        ld   (ata+1),hl
        pop  bc
        djnz at10
        ld   a,(head)
        inc  a
        ld   (head),a
        cp   2
        jp   nz,at1
        ret

; ===============================================================
; Run one token (in tok) through the whole network
; ===============================================================
forward:
        ld   hl,(tok)           ; X = its row of the vocabulary matrix
        ld   de,ME
        add  hl,de
        ld   a,(hl)
        ld   (fwm+1),a
        ld   hl,(tok)
        add  hl,hl
        add  hl,hl
        add  hl,hl
        add  hl,hl
        ld   de,EMB
        add  hl,de
        ld   ix,X
        call fwhalf
        call angles
        xor  a
        ld   (pass),a
fw1:    call tick
        ld   a,(pass)           ; this pass's numbers, tables and memory
        add  a,a
        ld   l,a
        add  a,a
        add  a,a
        add  a,l
        ld   l,a
        ld   h,0
        ld   de,PTAB
        add  hl,de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        push hl
        ex   de,hl
        ld   de,CUR
        ld   bc,PSZ
        ldir
        pop  hl
        ld   a,(hl)
        ld   (silp),a
        inc  hl
        inc  hl
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        ld   (exptr),de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        inc  hl
        ld   (kcbase),de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        ld   (vcbase),de
        ld   a,(CUR+C_SH+10)
        ld   (esh),a
        ld   a,(CUR+C_SH+11)
        ld   (lam),a
        neg
        add  a,64
        ld   (lam64),a

        ld   hl,CUR+C_GA        ; --- attention
        ld   a,(CUR+C_SH+7)
        call norm
dbg_h:  ld   hl,HV
        ld   bc,2000h
        call mktabs
        call clracc
        ld   de,W_Q
        ld   b,32
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_MQ
        ld   de,Q
        ld   a,(CUR+C_SH+0)
        ld   c,a
        ld   b,32
        call tobytes
        call clracc
        ld   de,W_K
        ld   b,16
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_MK
        ld   de,KB
        ld   a,(CUR+C_SH+1)
        ld   c,a
        ld   b,16
        call tobytes
        call clracc
        ld   de,W_V
        ld   b,16
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_MV
        ld   de,VB
        ld   a,(CUR+C_SH+2)
        ld   c,a
        ld   b,16
        call tobytes
        ld   hl,Q
        ld   b,2
        call rope
        ld   hl,KB
        ld   b,1
        call rope
        ld   a,(pass)
        or   a
        jr   nz,fw2
        ld   hl,VB
        ld   de,V1
        ld   bc,16
        ldir
        jr   fw3
fw2:    call vmix
fw3:    ld   a,(pos)            ; remember this position's key and value
        ld   l,a
        ld   h,0
        add  hl,hl
        add  hl,hl
        add  hl,hl
        push hl
        ld   de,(kcbase)
        add  hl,de
        ex   de,hl
        ld   hl,KB
        call remember
        pop  hl
        ld   de,(vcbase)
        add  hl,de
        ex   de,hl
        ld   hl,VB
        call remember
dbg_q:  call attend
dbg_a:  ld   hl,HA
        ld   bc,2000h
        call mktabs
        call clracc
        ld   de,W_O
        ld   b,32
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_MO
        ld   a,(CUR+C_SH+3)
        ld   c,a
        call addx

dbg_x1: ld   hl,CUR+C_GF        ; --- feed forward
        ld   a,(CUR+C_SH+8)
        call norm
        ld   hl,HV
        ld   bc,2000h
        call mktabs
        call clracc
        ld   de,W_1
        ld   b,HID
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_M1
        ld   de,G
        ld   a,(CUR+C_SH+4)
        ld   c,a
        ld   b,HID
        call tobytes
        call clracc
        ld   de,W_3
        ld   b,HID
        ld   hl,rowb0
        call rows
        ld   hl,CUR+C_M3
        ld   de,G3
        ld   a,(CUR+C_SH+5)
        ld   c,a
        ld   b,HID
        call tobytes
        ld   a,(silp)           ; G = silu(G) * G3, shifted
        ld   (fws+1),a
        ld   hl,G
        ld   de,G3
        ld   b,HID
fw4:    push bc
        ld   c,(hl)
fws:    ld   b,0
        ld   a,(bc)
        push hl
        push de
        ex   de,hl
        ld   e,(hl)
        call muls
        ld   a,(CUR+C_SH+9)
        ld   b,a
        call clamp
        pop  de
        pop  hl
        ld   (hl),a
        inc  hl
        inc  de
        pop  bc
        djnz fw4
dbg_g:  ld   hl,G
        ld   bc,2000h
        call mktabs
        call clracc
        ld   de,W_2A
        ld   b,32
        ld   hl,rowb0
        call rows
        ld   hl,G+32            ; the last 16 inputs into the second half
        ld   bc,1010h
        call mktabs
        ld   de,W_2B
        ld   b,32
        ld   hl,rowb8
        call rows
        ld   hl,CUR+C_M2
        ld   a,(CUR+C_SH+6)
        ld   c,a
        call addx
dbg_x2: ld   a,(pass)
        inc  a
        ld   (pass),a
        cp   4
        jp   nz,fw1
        ld   hl,GN
        ld   a,GNSH
        jp   norm

fwhalf: ld   b,16               ; 16 bytes, 32 weights
fh1:    push bc
        ld   a,(hl)
        inc  hl
        push hl
        push af
        call fhx
        pop  af
        rrca
        rrca
        rrca
        rrca
        call fhx
        pop  hl
        pop  bc
        djnz fh1
        ret
fhx:    and  15                 ; (2n-15) * the row's scale
        add  a,a
        sub  15
        push af
        jp   p,fh2
        neg
fh2:    ld   e,a
fwm:    ld   a,0
        call mulu
        pop  af
        call m,neghl
        ld   (ix+0),l
        ld   (ix+1),h
        inc  ix
        inc  ix
        ret

; ===============================================================
; Choose the next word: score all of them, add a sprinkle of noise to
; each, and take the best. That is the same as sampling properly.
; ===============================================================
choose: ld   hl,HV
        ld   bc,2000h
        call mktabs
        ld   hl,0
        ld   (chn),hl
        ld   hl,8000h
        ld   (chbest),hl
        ld   hl,EMB
        ld   (chw),hl
        ld   hl,NWORDS
        ld   (chleft),hl
ch1:    ld   hl,(chleft)        ; 64 rows at a time
        ld   a,h
        or   a
        jr   nz,ch2
        ld   a,l
        cp   64
        jr   c,ch3
ch2:    ld   a,64
ch3:    ld   (chb),a
        call clracc
        ld   de,(chw)
        ld   a,(chb)
        ld   b,a
        ld   hl,rowb0
        call rows
        ld   a,(chb)
        ld   l,a
        ld   h,0
        add  hl,hl
        add  hl,hl
        add  hl,hl
        add  hl,hl
        ld   de,(chw)
        add  hl,de
        ld   (chw),hl
        ld   hl,(chleft)
        ld   a,(chb)
        ld   e,a
        ld   d,0
        or   a
        sbc  hl,de
        ld   (chleft),hl
        ld   ix,ACC
        ld   a,(chb)
        ld   b,a
c22:    push bc
        ld   hl,(chn)
        ld   de,ME
        add  hl,de
        ld   a,(hl)
        ld   l,(ix+0)
        ld   h,(ix+1)
        inc  ix
        inc  ix
        call scale
        ex   de,hl
        call random
        ld   l,a
        ld   h,GUM/256
        ld   c,(hl)
        inc  h
        ld   b,(hl)
        ex   de,hl
        ld   a,(greedy)
        or   a
        jr   nz,c23
        add  hl,bc
c23:    ld   de,(chbest)        ; signed: better than the best?
        or   a
        sbc  hl,de
        jr   z,c26
        jp   po,c24
        bit  7,h
        jr   z,c26
        jr   c25
c24:    bit  7,h
        jr   nz,c26
c25:    add  hl,de
        ld   (chbest),hl
        ld   hl,(chn)
        ld   (tok),hl
c26:    ld   hl,(chn)
        inc  hl
        ld   (chn),hl
        pop  bc
        djnz c22
        ld   hl,(chleft)
        ld   a,h
        or   l
        jp   nz,ch1
        ret

random: ld   hl,(rng)           ; 16-bit xorshift; A = its high byte
        ld   a,h
        rra
        ld   a,l
        rra
        xor  h
        ld   h,a
        ld   a,l
        rra
        ld   a,h
        rra
        xor  l
        ld   l,a
        xor  h
        ld   h,a
        ld   (rng),hl
        ret

        include "ui48.asm"

; --- small variables -------------------------------------------
mtsp:   defw 0
pos:    defb 0
tok:    defw 0
pass:   defb 0
head:   defb 0
silp:   defb 0
esh:    defb 0
lam:    defb 0
lam64:  defb 0
exptr:  defw 0
kcbase: defw 0
vcbase: defw 0
atq:    defw 0
best:   defw 0
vmv:    defb 0
vmv1:   defb 0
vmt:    defw 0
rpab:   defw 0
rps:    defb 0
rpc:    defb 0
rpt:    defb 0
chn:    defw 0
chw:    defw 0
chleft: defw 0
chb:    defb 0
chbest: defw 0
rng:    defw 0
greedy: defb 0
codeend:
        end  start
