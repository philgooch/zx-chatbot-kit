; ---------------------------------------------------------------
; A Llama 2 style language model for the 128K ZX Spectrum
;
; 260,032 weights (karpathy's stories260K), retrained at 2 bits each.
; No floating point and no extra hardware. Addresses of the tables and
; the layout of the paged banks come from build.py (layout.inc).
;
; Each 16K bank holds one whole layer: its weights at D000h and its
; memory of the story so far (128 tokens) at C000h. Bank 0 holds the
; vocabulary matrix.
; ---------------------------------------------------------------
        include "layout.inc"

DIM     equ 64
HID     equ 172
CTX     equ 128
TAB     equ 0A000h              ; 16 lookup tables of 512 bytes
BANKM   equ 5B5Ch

        org  8000h
        jp   start
seed:   defw 0                  ; not zero: use this as the random seed
layers: defb 1,3,4,6,7          ; the bank each layer lives in

; ===============================================================
; Matrix x vector, by table lookup
;
; Four 2-bit weights share a byte, so four inputs at a time have only
; 256 possible weighted sums. Work those out once, and every row of
; the matrix needs one lookup and one add per four weights.
; ===============================================================

; Build B tables from the signed bytes at HL, the first in slot C.
; Entry i is the sum of (2d-3)*x over the four 2-bit digits d of i.
mktab:  ld   (mtsp),sp
        ld   a,c                ; SP starts at the top of the table
        add  a,a
        add  a,TAB/256+2
        ld   (mtend+1),a
mt1:    ld   a,b
        ld   (mtcnt+1),a
        ld   e,(hl)             ; x0
        inc  hl
        push hl
        ld   a,e
        rla
        sbc  a,a
        ld   d,a
        ld   h,d
        ld   l,e
        add  hl,de
        add  hl,de              ; HL = 3x0
        ld   b,h
        ld   c,l                ; BC = 3 * sum so far
        call neg2               ; HL = -2x0
        ld   (d0+1),hl
        pop  hl
        ld   de,d1+1
        call mtdig
        ld   de,d2+1
        call mtdig
        ld   de,d3+1
        call mtdig
        push hl
        pop  ix                 ; IX = input pointer
        ld   a,(d1+1)           ; copies of the first two, patched where used
        ld   (d1b+1),a
        ld   a,(d1+2)
        ld   (d1b+2),a
        ld   a,(d1+1)
        ld   (d1c+1),a
        ld   a,(d1+2)
        ld   (d1c+2),a
        ld   a,(d1+1)
        ld   (d1d+1),a
        ld   a,(d1+2)
        ld   (d1d+2),a
        ld   hl,(d2+1)
        ld   (d2b+1),hl
        ld   (d2c+1),hl
        ld   h,b
        ld   l,c                ; top entry: 3 * (x0+x1+x2+x3)
mtend:  ld   a,0
        ld   (mt2+2),a
        add  a,2
        ld   (mtend+1),a
mt2:    ld   sp,0
d0:     ld   de,0
        ld   a,4
G4      macro
        push hl
        add  hl,de
        push hl
        add  hl,de
        push hl
        add  hl,de
        push hl
        endm
G16     macro
        G4
        add  hl,bc
        G4
        add  hl,bc
        G4
        add  hl,bc
        G4
        endm
mt3:
d1:     ld   bc,0
        G16
d2:     ld   bc,0
        add  hl,bc
d1b:    ld   bc,0
        G16
d2b:    ld   bc,0
        add  hl,bc
d1c:    ld   bc,0
        G16
d2c:    ld   bc,0
        add  hl,bc
d1d:    ld   bc,0
        G16
d3:     ld   bc,0
        add  hl,bc
        dec  a
        jp   nz,mt3
        ld   sp,(mtsp)
        push ix
        pop  hl
mtcnt:  ld   b,0
        dec  b
        jp   nz,mt1
        ret

; next input x at HL: (DE) = 2 * (3*sum) - 2x, then 3*sum += 3x
mtdig:  push de
        ld   e,(hl)
        inc  hl
        push hl
        ld   a,e
        rla
        sbc  a,a
        ld   d,a
        ld   h,b
        ld   l,c
        or   a
        sbc  hl,de
        add  hl,hl              ; 2*(BC - x)
        ex   (sp),hl
        push hl
        ld   h,b
        ld   l,c
        add  hl,de
        add  hl,de
        add  hl,de
        ld   b,h
        ld   c,l
        pop  hl
        ex   (sp),hl            ; HL = value, stack: pointer
        ex   de,hl              ; DE = value
        pop  hl                 ; HL = pointer
        ex   (sp),hl            ; HL = where to patch
        ld   (hl),e
        inc  hl
        ld   (hl),d
        pop  hl
        ret

; HL = -2 * DE
neg2:   ld   hl,0
        or   a
        sbc  hl,de
        add  hl,hl
        ret

; The same for 4-bit weights, two inputs to a table: B tables from HL
mktab4: ld   (mtsp),sp
        ld   a,TAB/256+2
        ld   (m4end+2),a
m41:    ld   a,b
        ld   (m4cnt+1),a
        ld   e,(hl)
        inc  hl
        ld   c,(hl)
        inc  hl
        push hl
        pop  ix
        ld   a,e
        rla
        sbc  a,a
        ld   d,a                ; DE = x0
        ld   a,c
        rla
        sbc  a,a
        ld   b,a                ; BC = x1
        push bc
        push de
        ld   h,d
        ld   l,e
        add  hl,bc
        call x15
        ex   (sp),hl            ; top entry 15*(x0+x1); HL = x0
        ld   d,h
        ld   e,l
        call x15                ; HL = 15 x0
        or   a
        sbc  hl,bc
        add  hl,hl              ; 30 x0 - 2 x1
        ld   b,h
        ld   c,l
        ld   hl,0
        or   a
        sbc  hl,de
        add  hl,hl
        ex   de,hl              ; DE = -2 x0
        pop  hl
        pop  af
m4end:  ld   sp,0
        ld   a,16
m42:
        rept 15
        push hl
        add  hl,de
        endm
        push hl
        add  hl,bc
        dec  a
        jp   nz,m42
        ld   sp,(mtsp)
        ld   a,(m4end+2)
        add  a,2
        ld   (m4end+2),a
        push ix
        pop  hl
m4cnt:  ld   b,0
        dec  b
        jp   nz,m41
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

; Add B rows of table lookups into the 16-bit totals at ACC.
; DE = weights. HL = where to enter the row: rowall, or later to skip
; the first few slots.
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
rowjp:  jp   rowall
LOOK    macro slot
        pop  bc
        ld   l,c
        ld   h,TAB/512+slot
        add  hl,hl
        ld   e,(hl)
        inc  l
        ld   d,(hl)
        add  ix,de
        ld   l,b
        ld   h,TAB/512+slot+1
        add  hl,hl
        ld   e,(hl)
        inc  l
        ld   d,(hl)
        add  ix,de
        endm
rowall: LOOK 0
        LOOK 2
row12:  LOOK 4
        LOOK 6
        LOOK 8
        LOOK 10
        LOOK 12
        LOOK 14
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
        ld   bc,HID*2-1
        ld   (hl),0
        ldir
        ret

; One whole 64-input matrix, tables already built: DE weights, B rows
matrix: push de
        push bc
        call clracc
        pop  bc
        pop  de
        ld   hl,rowall
        jp   rows

; ===============================================================
; Arithmetic
; ===============================================================

; HL = A * E, unsigned, by quarter squares: ab = f(a+b) - f(a-b)
mulu:   ld   b,a
        add  a,e
        ld   l,a
        ld   a,QS/256
        adc  a,0
        ld   h,a
        ld   a,b
        sub  e
        jr   nc,mu1
        neg
mu1:    ld   c,a
        ld   b,QS/256
        ld   a,(bc)
        ld   e,a
        ld   a,(hl)
        sub  e
        ld   e,a
        inc  h
        inc  h
        inc  b
        inc  b
        ld   a,(bc)
        ld   d,a
        ld   a,(hl)
        sbc  a,d
        ld   h,a
        ld   l,e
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
        ld   a,h                ; high byte of low product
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

; Turn B totals at ACC into bytes at DE: times the row's own scale at
; HL, then shifted by the matrix's shift, C (negative: left, first)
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
        jp   p,clamp            ; 1 or more
        jr   clamp0

; shift HL left if C is negative. Keeps A
preshift:
        bit  7,c
        ret  z
        ld   b,a
ps1:    add  hl,hl
        inc  c
        jr   nz,ps1
        ld   a,b
        ret

; Add D scaled totals into X. HL = row scales, C = shift (0 or less)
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
        pop  bc                 ; BC = scales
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
; Normalise: H = X * gains / (root mean square of X)
; HL = gains, A = shift
; ===============================================================
norm:   ld   (nmsh+1),a
        ld   (nmg+2),hl
        ld   hl,X               ; biggest magnitude in BC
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
        ld   h,b                ; how far left can it go?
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
        ld   hl,X               ; shift all of them, and add up squares
        ld   ix,XN
        exx
        ld   hl,0               ; A'... sum in C'HL'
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
nm9:    exx                     ; square = f(2a)
        add  a,a
        ld   e,a
        ld   a,QS/256
        adc  a,0
        ld   d,a
        ld   a,(de)
        add  a,l
        ld   l,a
        inc  d
        inc  d
        ld   a,(de)
        adc  a,h
        ld   h,a
        jr   nc,nm10
        inc  c
nm10:   exx
        ex   af,af'
        dec  a
        jr   nz,nm6
        exx                     ; scale the sum up by fours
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
        ld   a,h                ; top bits: C'HL' / 4096
        and  0F0h
        or   c
        rrca
        rrca
        rrca
        rrca
        ld   e,a
nm13:   ld   d,RS/256
        ld   a,(de)
        ld   (nmr+1),a          ; one over the root of it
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
; Rotary position: turn each pair of bytes by an angle that depends on
; the position and on which pair of the head it is.
; HL = bytes, B = number of heads
; ===============================================================
rope:   push bc
        ld   ix,ANG
        ld   b,4
rp1:    push bc
        ld   a,(ix+0)
        ld   (rpa+1),a          ; angle; cosine is a quarter turn on
        inc  ix
        push hl
        ld   c,(hl)             ; C = a
        inc  hl
        ld   b,(hl)             ; B = b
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

; Angles for this position
angles: ld   ix,ANG
        ld   hl,PF
        ld   b,4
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

; Squash B bytes at HL to 4 bits each, as they'll be remembered, into
; the story memory at DE: four bytes a head, heads 512 bytes apart
remember:
        ld   a,(pos)
        add  a,a
        add  a,a
        ld   c,a
        ld   a,d
        adc  a,0
        ld   d,a
        ld   e,c
        ld   b,4
re1:    push bc
        ld   b,4
re2:    ld   a,(hl)             ; top half of the byte, plus 8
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
        inc  e
        djnz re2
        ld   a,e
        sub  4
        ld   e,a
        inc  d
        inc  d
        pop  bc
        djnz re1
        ret

; ===============================================================
; Attention. For each of 8 heads: compare this token's question (Q)
; with every past token's key, then blend their values accordingly.
; ===============================================================
attend: ld   hl,Q
        ld   (atq+1),hl
        ld   hl,HA
        ld   (ata+1),hl
        xor  a
at1:    ld   (head),a
atq:    ld   hl,0
        ld   b,8                ; tables of q * (2n-15) for each 4-bit n
        ld   d,TAB/256
at2:    push bc
        ld   c,(hl)
        inc  hl
        push hl
        ld   a,c
        rla
        sbc  a,a
        ld   b,a                ; BC = q
        ld   h,b                ; start at -15q
        ld   l,c
        push de
        call x15
        call neghl
        pop  de
        sla  c
        rl   b                  ; BC = 2q
        ld   a,(esp)            ; entries 1 or 16 apart, by turns
        xor  17
        ld   (esp),a
        ld   (at4+1),a
        ld   e,0
        ld   a,16
at3:    ex   af,af'
        ld   a,l
        ld   (de),a
        inc  d
        ld   a,h
        ld   (de),a
        dec  d
        add  hl,bc
        ld   a,e
at4:    add  a,0
        ld   e,a
        ex   af,af'
        dec  a
        jr   nz,at3
        inc  d
        inc  d
        pop  hl
        pop  bc
        djnz at2
        ld   (atq+1),hl

        ld   (mtsp),sp          ; score every token so far
        ld   a,(head)
        and  6
        add  a,0C0h             ; two heads share each set of keys
        ld   h,a
        ld   l,0
        ld   sp,hl
        exx
        ld   hl,SCORE
        ld   de,0
        ld   a,(pos)
        inc  a
        ld   b,a
        exx
at5:    ld   ix,4000h           ; keep them positive
NIB     macro page,reg,mask
        ld   a,reg
        and  mask
        ld   l,a
        ld   h,TAB/256+page
        ld   e,(hl)
        inc  h
        ld   d,(hl)
        add  ix,de
        endm
        pop  bc
        NIB  0,c,15
        NIB  2,c,0F0h
        NIB  4,b,15
        NIB  6,b,0F0h
        pop  bc
        NIB  8,c,15
        NIB  10,c,0F0h
        NIB  12,b,15
        NIB  14,b,0F0h
        exx
        ld   a,ixl
        ld   (hl),a
        ld   c,a
        inc  l
        ld   a,ixh
        ld   (hl),a
        inc  l
        cp   d
        jr   c,at7
        jr   nz,at6
        ld   a,c
        cp   e
        jr   c,at7
at6:    ld   e,c                ; best so far
        ld   d,ixh
at7:    dec  b
        exx
        jp   nz,at5
        ld   sp,(mtsp)

        ld   hl,VACC            ; now blend
        ld   b,18               ; clears ESUM as well
at8:    ld   (hl),0
        inc  hl
        djnz at8
        ld   a,(head)
        and  6
        add  a,0C8h
        ld   d,a
        ld   e,0                ; DE = values
        ld   hl,SCORE
        ld   a,(pos)
        inc  a
        ld   b,a
at9:    push bc
        exx
        push de                 ; best
        exx
        pop  bc
        ld   a,c                ; how far short of the best?
        sub  (hl)
        inc  l
        ld   c,a
        ld   a,b
        sbc  a,(hl)
        inc  l
        ld   b,a
        ld   a,(L_SH+10)        ; halve it that many times
        or   a
        jr   z,at9b
at9a:   srl  b
        rr   c
        dec  a
        jr   nz,at9a
at9b:   ld   a,b
        or   a
        jr   nz,at12
        ld   a,c
        cp   128
        jr   nc,at12
        push hl
        add  a,L_EX & 255
        ld   l,a
        ld   h,L_EX/256         ; e to the minus that, 0 to 15
        ld   a,(hl)
        or   a
        jr   z,at11
        ld   c,a
        ld   hl,(ESUM)
        ld   b,0
        add  hl,bc
        ld   (ESUM),hl
        rlca
        rlca
        rlca
        rlca
        ld   c,a
        ld   h,PT/256
        ld   ix,VACC
        push de
        ld   b,4
at10:   ld   a,(de)
        and  15
        or   c
        ld   l,a
        ld   a,(hl)
        add  a,(ix+0)
        ld   (ix+0),a
        jr   nc,at10a
        inc  (ix+1)
at10a:  ld   a,(de)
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
        jr   nc,at10b
        inc  (ix+3)
at10b:  push de
        ld   de,4
        add  ix,de
        pop  de
        djnz at10
        pop  de
at11:   pop  hl
at12:   inc  de
        inc  de
        inc  de
        inc  de
        pop  bc
        djnz at9

        ld   hl,(ESUM)          ; weighted average, 16 * total / sum
        add  hl,hl
        add  hl,hl
        add  hl,hl
        ex   de,hl
        ld   ix,VACC
        ld   b,8
at13:   push bc
        ld   l,(ix+0)
        ld   h,(ix+1)
        inc  ix
        inc  ix
        ld   bc,800h
at14:   or   a
        sbc  hl,de
        jr   nc,at15
        add  hl,de
        scf
at15:   ccf
        rl   c
        add  hl,hl
        djnz at14
        ld   a,c
        sub  120
ata:    ld   hl,0
        ld   (hl),a
        inc  hl
        ld   (ata+1),hl
        pop  bc
        djnz at13
        ld   a,(head)
        inc  a
        cp   8
        jp   nz,at1
        ret

; ===============================================================
; Run one token (in tok) through the whole network
; ===============================================================
forward:
        xor  a
        call page
        ld   hl,(tok)           ; X = its row of the vocabulary matrix
        ld   de,ME
        add  hl,de
        ld   a,(hl)
        ld   (fwm+1),a
        ld   hl,(tok)
        add  hl,hl              ; 32 bytes a row, stored as two halves
        add  hl,hl
        add  hl,hl
        add  hl,hl
        set  7,h
        set  6,h
        ld   ix,X
        call fwhalf
        ld   de,2000h-16
        add  hl,de
        call fwhalf
        call angles
        xor  a
fw1:    ld   (layer),a
        call tick
        ld   hl,layers
        ld   a,(layer)
        ld   e,a
        ld   d,0
        add  hl,de
        ld   a,(hl)
        call page

        ld   hl,L_GA            ; --- attention
        ld   a,(L_SH+7)
        call norm
        ld   hl,HV
        ld   bc,1000h
        call mktab
        ld   de,L_Q
        ld   b,64
        call matrix
        ld   hl,L_MQ
        ld   de,Q
        ld   a,(L_SH+0)
        ld   c,a
        ld   b,64
        call tobytes
        ld   de,L_K
        ld   b,32
        call matrix
        ld   hl,L_MK
        ld   de,KV
        ld   a,(L_SH+1)
        ld   c,a
        ld   b,32
        call tobytes
        ld   de,L_V
        ld   b,32
        call matrix
        ld   hl,L_MV
        ld   de,HA
        ld   a,(L_SH+2)
        ld   c,a
        ld   b,32
        call tobytes
        ld   hl,Q
        ld   b,8
        call rope
        ld   hl,KV
        ld   b,4
        call rope
        ld   hl,KV
        ld   de,0C000h
        call remember
        ld   hl,HA
        ld   de,0C800h
        call remember
        call attend
        ld   hl,HA
        ld   bc,1000h
        call mktab
        ld   de,L_O
        ld   b,64
        call matrix
        ld   hl,L_MO
        ld   a,(L_SH+3)
        ld   c,a
        call addx

        ld   hl,L_GF            ; --- feed forward
        ld   a,(L_SH+8)
        call norm
        ld   hl,HV
        ld   bc,1000h
        call mktab
        ld   de,L_W1
        ld   b,HID
        call matrix
        ld   hl,L_M1
        ld   de,G
        ld   a,(L_SH+4)
        ld   c,a
        ld   b,HID
        call tobytes
        ld   de,L_W3
        ld   b,HID
        call matrix
        ld   hl,L_M3
        ld   de,G3
        ld   a,(L_SH+5)
        ld   c,a
        ld   b,HID
        call tobytes
        ld   a,(layer)          ; G = silu(G) * G3
        add  a,SILU/256
        ld   (fws+1),a
        ld   hl,G
        ld   de,G3
        ld   b,HID
fw2:    push bc
        ld   c,(hl)
fws:    ld   b,0
        ld   a,(bc)
        push hl
        push de
        ex   de,hl
        ld   e,(hl)
        call muls
        ld   a,(L_SH+9)
        ld   b,a
        call clamp
        pop  de
        pop  hl
        ld   (hl),a
        inc  hl
        inc  de
        pop  bc
        djnz fw2
        ld   (hl),0             ; 172 rounded up to 176
        inc  hl
        ld   (hl),0
        inc  hl
        ld   (hl),0
        inc  hl
        ld   (hl),0
        call clracc
        ld   hl,G
        ld   bc,1000h
        call mktab
        ld   de,L_W2
        ld   b,64
        ld   hl,rowall
        call rows
        ld   hl,G+64
        ld   bc,1000h
        call mktab
        ld   de,L_W2+1024
        ld   b,64
        ld   hl,rowall
        call rows
        ld   hl,G+128
        ld   bc,0C04h
        call mktab
        ld   de,L_W2+2048
        ld   b,64
        ld   hl,row12
        call rows
        ld   hl,L_M2
        ld   a,(L_SH+6)
        ld   c,a
        call addx
        ld   a,(layer)
        inc  a
        cp   5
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
; Choose the next token: score all 512, add a sprinkle of noise to
; each, and take the best. That's the same as sampling properly.
; ===============================================================
choose: xor  a
        call page
        ld   hl,0
        ld   (chn),hl
        ld   hl,-32768
        ld   (chbest),hl
        ld   hl,HV              ; first half of the inputs
        call chhalf             ; tables for the first 32 inputs
        ld   de,0C000h
        call chrows
        ld   hl,HV+32
        call chhalf
        ld   de,0E000h
        call chrows2
        ret

chhalf: ld   b,16
        jp   mktab4

; 512 rows are done 128 at a time, because ACC is only so big.
; First pass: totals saved to LOGIT. Second: added, scaled and judged.
chrows: ld   b,4
        ld   hl,LOGIT
cr1:    push bc
        push hl
        push de
        call clracc
        pop  de
        push de
        ld   b,128
        ld   hl,rowall
        call rows
        pop  hl
        ld   de,2048
        add  hl,de
        ex   de,hl
        pop  hl
        push de
        ex   de,hl
        ld   hl,ACC
        ld   bc,256
        ldir
        ex   de,hl
        pop  de
        pop  bc
        djnz cr1
        ret

chrows2:
        ld   b,4
        ld   hl,LOGIT
c21:    push bc
        push hl
        push de
        ld   de,ACC
        ld   bc,256
        ldir
        pop  de
        push de
        ld   b,128
        ld   hl,rowall
        call rows
        ld   ix,ACC
        ld   b,128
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
c25:
        add  hl,de
        ld   (chbest),hl
        ld   hl,(chn)
        ld   (tok),hl
c26:    ld   hl,(chn)
        inc  hl
        ld   (chn),hl
        pop  bc
        djnz c22
        pop  hl
        ld   de,2048
        add  hl,de
        ex   de,hl
        pop  hl
        inc  h
        pop  bc
        djnz c21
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

; page bank A in at C000h
page:   or   10h                ; and keep the 48K ROM
        ld   (BANKM),a
        ld   bc,7FFDh
        out  (c),a
        ret

        include "ui.asm"

; --- small variables -------------------------------------------
mtsp:   defw 0
pos:    defb 0
tok:    defw 0
layer:  defb 0
head:   defb 0
esp:    defb 16
rpab:   defw 0
rps:    defb 0
rpc:    defb 0
rpt:    defb 0
chn:    defw 0
chbest: defw 0
rng:    defw 0
greedy: defb 0
codeend:
        end  start
