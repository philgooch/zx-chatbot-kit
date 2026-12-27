; ===============================================================
; Everything you see: the screen, the keyboard, the story itself
; ===============================================================
start:  di
        ld   sp,0A000h
        xor  a
        out  (254),a
        ld   hl,4000h           ; clear, white on black
        ld   de,4001h
        ld   bc,1800h
        ld   (hl),0
        ldir
        ld   hl,5800h
        ld   de,5801h
        ld   bc,2FFh
        ld   (hl),7
        ldir
        ld   hl,5800h           ; title bar
        ld   b,32
st1:    ld   (hl),4Fh
        inc  hl
        djnz st1
        ld   bc,0
        ld   hl,title
        call print
        ld   bc,1500h
        ld   hl,ask
        call print
        call prompt
        ld   hl,TOKS            ; --- type a question
        ld   (inp),hl
        ld   a,(auto)
        or   a
        jr   nz,preset
        ei
key1:   call cursor
        ld   hl,5C3Bh           ; FLAGS: bit 5 means a new key
        res  5,(hl)
key2:   bit  5,(hl)
        jr   z,key2
        call uncursor
        ld   a,(5C08h)
        cp   13
        jr   z,keyd
        cp   12
        jr   z,rub
        cp   32
        jr   c,key1
        cp   127
        jr   nc,key1
        ld   hl,(inp)
        ld   de,TOKS+62
        or   a
        sbc  hl,de
        jr   z,key1
        add  hl,de
        ld   (hl),a
        inc  hl
        ld   (inp),hl
        call emit
        jr   key1
rub:    ld   hl,(inp)           ; delete: print the line again without it
        ld   de,TOKS
        or   a
        sbc  hl,de
        jr   z,key1
        add  hl,de
        dec  hl
        ld   (inp),hl
        call prompt
        ld   hl,TOKS
rub1:   ld   de,(inp)
        or   a
        sbc  hl,de
        add  hl,de
        jr   z,key1
        ld   a,(hl)
        inc  hl
        push hl
        call emit
        pop  hl
        jr   rub1

keyd:   di
        ld   hl,(inp)
        ld   de,TOKS
        or   a
        sbc  hl,de
        jr   nz,st3
preset: ld   hl,dflt            ; nothing typed: the usual question
        ld   de,TOKS
        ld   a,(dfln)
        ld   c,a
        ld   b,0
        ldir
        ld   (inp),de
        ld   hl,dflt
        ld   a,(dfln)
        ld   b,a
st2:    push bc
        ld   a,(hl)
        inc  hl
        push hl
        call emit
        pop  hl
        pop  bc
        djnz st2
st3:    ld   bc,1500h
        ld   hl,busy
        call print
        call tokenise
        ld   a,(ntoks)          ; then the separator: token 3, a new line
        ld   l,a
        ld   h,0
        add  hl,hl
        ld   de,TOKS
        add  hl,de
        ld   (hl),3
        inc  hl
        ld   (hl),0
        ld   hl,ntoks
        inc  (hl)
        ld   a,(row)            ; the question in cyan
        dec  a
        ld   b,a
        ld   hl,5840h
qc1:    push bc
        ld   b,32
qc2:    ld   (hl),5
        inc  hl
        djnz qc2
        pop  bc
        djnz qc1
        call newline            ; and the answer after a blank line
        call newline
        ld   hl,(seed)          ; the time you took to type is the seed
        ld   a,h
        or   l
        jr   nz,st4
        ld   hl,(5C78h)
        inc  l
        jr   nz,st4
        inc  l
st4:    ld   (rng),hl

        xor  a                  ; --- write the story
        ld   (pos),a
        ld   hl,1               ; token 1 means "begin"
        ld   (tok),hl
gen:    call cursor
        call count
        call forward
        ld   hl,pos
        inc  (hl)
        ld   a,(ntoks)
        ld   b,a
        ld   a,(hl)
        cp   CTX
        jr   z,done             ; its memory is full
        cp   b
        jr   nc,gen1
        ld   l,a                ; still reading what you typed
        ld   h,0
        add  hl,hl
        ld   de,TOKS
        add  hl,de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        ld   (tok),de
        jr   gen
gen1:   call choose
        call uncursor
        ld   hl,(tok)
        ld   a,h
        or   a
        jr   nz,gen2
        ld   a,l
        cp   3
        jr   c,done             ; it has finished
gen2:   call outtok
        jr   gen
done:   call uncursor
        ld   bc,1500h
        ld   hl,over
        call print
        call bar
        ei
        ld   hl,5C3Bh
        res  5,(hl)
done1:  bit  5,(hl)
        jr   z,done1
        jp   start

; print the word piece for tok
outtok: call piece
ot1:    ld   a,(hl)
        inc  hl
        push hl
        push bc
        call emit
        pop  bc
        pop  hl
        djnz ot1
        ret

; HL = token -> HL = its text, B = its length
piece:  add  hl,hl
        ld   de,TIX
        add  hl,de
        ld   e,(hl)
        inc  hl
        ld   d,(hl)
        ex   de,hl
        ld   b,(hl)
        inc  hl
        ret

; --- turn the typing into tokens ---------------------------------
; Start with single letters, then join neighbours wherever the pair is
; in the vocabulary, going through it from the commonest joins to the
; rarest. TOKS ends up as a list of 16-bit tokens, the first being 1.
tokenise:
        ld   hl,TOKS            ; copy the text, with a space in front
        ld   de,TEXT+1
        ld   bc,64
        ldir
        ld   a,' '
        ld   (TEXT),a
        ld   hl,(inp)
        ld   de,TOKS-1
        or   a
        sbc  hl,de
        ld   b,l                ; B = letters
        ld   hl,1
        ld   (TOKS),hl
        ld   ix,TOKS+2
        ld   c,1                ; C = tokens so far
        ld   de,TEXT
tk1:    push bc
        push de
        ld   a,(de)
        call letter             ; HL = token for the letter, or 0
        pop  de
        inc  de
        pop  bc
        ld   a,h
        or   l
        jr   z,tk2
        ld   (ix+0),l
        ld   (ix+1),h
        inc  ix
        inc  ix
        inc  c
tk2:    djnz tk1
        ld   a,c
        ld   (ntoks),a
        ld   hl,3               ; every piece in order, single letters too
tk3:    ld   (cand),hl
        ld   ix,TOKS+2
        ld   a,(ntoks)
        sub  2
        jp   c,tk9
        jp   z,tk9
        ld   b,a                ; pairs
tk4:    push bc
        ld   hl,(cand)          ; does this pair spell the candidate?
        call piece
        ld   (candp),hl
        ld   a,b
        ld   (candn),a
        ld   l,(ix+0)
        ld   h,(ix+1)
        call piece
        ld   a,(candn)
        sub  b
        jr   c,tk7
        jr   z,tk7
        ld   (candn),a
        ld   de,(candp)
        call match
        jr   nz,tk7
        push de
        ld   l,(ix+2)
        ld   h,(ix+3)
        call piece
        pop  de
        ld   a,(candn)
        cp   b
        jr   nz,tk7
        ld   de,(candp)         ; carry on where the first left off
        push hl
        ld   hl,(cand)
        call piece
        ld   a,(candn)
        ld   c,a
        ld   a,b
        sub  c
        ld   e,a
        ld   d,0
        add  hl,de
        ex   de,hl
        pop  hl
        ld   b,c
        call match
        jr   nz,tk7
        ld   hl,(cand)          ; yes: join them
        ld   (ix+0),l
        ld   (ix+1),h
        push ix
        pop  hl
        inc  hl
        inc  hl
        ld   d,h
        ld   e,l
        inc  hl
        inc  hl
        ld   bc,128
        ldir
        ld   hl,ntoks
        dec  (hl)
        pop  bc
        dec  b
        jr   z,tk9
        jr   tk8
tk7:    pop  bc
tk8:    inc  ix
        inc  ix
        dec  b
        jp   nz,tk4
tk9:    ld   hl,(cand)
        inc  hl
        ld   a,h
        cp   2
        jp   nz,tk3
        ret

; Z if B bytes at DE and HL are the same
match:  ld   a,(de)
        cp   (hl)
        ret  nz
        inc  de
        inc  hl
        djnz match
        ret

; HL = the token that is just letter A, or 0
letter: ld   c,a
        ld   hl,3
le1:    push hl
        call piece
        dec  b
        jr   nz,le2
        ld   a,(hl)
        cp   c
        jr   nz,le2
        pop  hl
        ret
le2:    pop  hl
        inc  hl
        ld   a,h
        cp   2
        jr   nz,le1
        ld   hl,0
        ret

; --- text with words that wrap -----------------------------------
emit:   or   a                  ; curly quotes from UTF-8 become plain
        jp   p,em_a             ; ones; any other byte over 127 is dropped
        cp   98h
        ret  c
        cp   9Eh
        ret  nc
        cp   9Ah
        ld   a,27h
        jr   c,em_a
        ld   a,22h
em_a:   cp   10
        jr   z,em_nl
        cp   32
        ret  c                  ; nor any other control codes
        jr   em_go
em_nl:  jp   newline
em_go:
        ld   hl,col
        cp   ' '
        jr   nz,em1
        ld   a,(hl)
        cp   32
        jp   z,newline
        or   a
        jr   nz,em0
        ld   a,(row)            ; no spaces at the start of lines
        cp   2
        ret  nc
em0:    inc  a
        ld   (hl),a
        ld   (word),a
        dec  a
        ld   e,a
        ld   d,0
        ld   hl,LINE
        add  hl,de
        ld   (hl),' '
        ret
em1:    ld   c,a
        ld   a,(hl)
        cp   32
        jr   nz,em3
        ld   a,(word)           ; no room: take the word down a line,
        or   a                  ; unless it began at the very end
        jr   z,em2
        cp   32
        jr   z,em2
        push bc
        call carry
        pop  bc
        jr   em3
em2:    push bc
        call newline
        pop  bc
em3:    ld   a,(col)
        ld   e,a
        ld   d,0
        ld   hl,LINE
        add  hl,de
        ld   (hl),c
        ld   a,c
        ld   hl,(col)           ; L = column, H = row
        ld   b,h
        ld   c,l
        push bc
        call putc
        pop  bc
        ld   hl,col
        inc  (hl)
        ret

carry:  ld   a,(word)           ; move LINE from word to 31 down
        ld   c,a
        ld   a,(row)
        ld   b,a
ca1:    push bc
        ld   a,' '
        call putc
        pop  bc
        inc  c
        ld   a,c
        cp   32
        jr   nz,ca1
        ld   a,(word)
        ld   e,a
        push de
        call newline
        pop  de
ca2:    ld   d,0
        ld   hl,LINE
        add  hl,de
        ld   c,(hl)
        inc  e
        push de
        call em3
        pop  de
        ld   a,e
        cp   32
        jr   nz,ca2
        ret

newline:
        xor  a
        ld   (col),a
        ld   (word),a
        ld   hl,row
        inc  (hl)
        ld   a,(hl)
        cp   20
        ret  c
home:   ld   b,2                ; clear the story area, back to the top
ho1:    ld   c,0
ho2:    push bc
        ld   a,' '
        call putc
        pop  bc
        inc  c
        bit  5,c
        jr   z,ho2
        inc  b
        ld   a,b
        cp   20
        jr   nz,ho1
        ld   hl,200h
        ld   (col),hl
        xor  a
        ld   (word),a
        ret

; character A at row B, column C, from the ROM's own font
putc:   ld   l,a
        ld   h,0
        add  hl,hl
        add  hl,hl
        add  hl,hl
        ld   de,3C00h
        add  hl,de
        ld   a,b
        and  18h
        or   40h
        ld   d,a
        ld   a,b
        rrca
        rrca
        rrca
        and  0E0h
        or   c
        ld   e,a
        ld   b,8
pc1:    ld   a,(hl)
        ld   (de),a
        inc  hl
        inc  d
        djnz pc1
        ret

; text at HL, ending in 0, at row B, column C
print:  ld   a,(hl)
        or   a
        ret  z
        inc  hl
        push hl
        push bc
        call putc
        pop  bc
        pop  hl
        inc  c
        bit  5,c
        jr   z,print
        ld   c,0
        inc  b
        jr   print

; clear the text area and show the prompt
prompt: call home
        ld   a,'>'
        call emit
        ld   a,' '
        jp   emit

; a flashing cell where the next letter will go
cursor: ld   a,87h
        jr   cu1
uncursor:
        ld   a,7
cu1:    ex   af,af'
        ld   hl,(col)
        ld   a,l
        cp   32
        ret  z
        ld   a,h
        rrca
        rrca
        rrca
        ld   d,a
        and  3
        or   58h
        ld   h,a
        ld   a,d
        and  0E0h
        or   l
        ld   l,a
        ex   af,af'
        ld   (hl),a
        ret

; "token n of 128" and a bar that grows as each layer is finished
count:  ld   a,(pos)
        inc  a
        ld   bc,1606h
        ld   l,a
        ld   h,100
        call digit
        ld   h,10
        call digit
        ld   h,1
        call digit
        ld   a,8
        jr   bar1
bar:    ld   a,7                ; hide it again
bar1:   ld   hl,5AD4h
        ld   b,10
co1:    ld   (hl),a
        inc  l
        djnz co1
        ret
digit:  ld   a,l
        ld   e,'0'-1
di1:    inc  e
        sub  h
        jr   nc,di1
        add  a,h
        ld   l,a
        push hl
        push bc
        ld   a,e
        call putc
        pop  bc
        pop  hl
        inc  c
        ret
tick:   ld   a,(layer)
        add  a,a
        add  a,0D4h
        ld   l,a
        ld   h,5Ah
        ld   (hl),20h
        inc  l
        ld   (hl),20h
        ret

title:  defb "{{TITLE}}",0
ask:    defb "{{ASK1}}"
        defb "{{ASK2}}",0
busy:   defb "                                "
        defb "Token   1 of 128                ",0
over:   defb "Press a key to ask another      "
        defb "                                ",0
dfln:   defb dfltend-dflt
dflt:   defb "{{DEFAULT}}"
dfltend:
        defs 62-(dfltend-dflt)
auto:   defb 0                  ; 1 = skip the typing
inp:    defw 0
ntoks:  defb 0
cand:   defw 0
candp:  defw 0
candn:  defb 0
col:    defb 0
row:    defb 2                  ; must follow col
word:   defb 0
