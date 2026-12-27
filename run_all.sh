#!/bin/sh
# Runs every step, from training text to tape. About 1.5 hours on two processor cores.
set -e
DATA=$(python3 -c "import json;print(json.load(open('config.json'))['data'])")
NAME=$(python3 -c "import json;print(json.load(open('config.json'))['name'])")
echo "== 1. training text";              python3 "$DATA" 400000 1 > corpus.jsonl
echo "== 2. vocabulary";                 python3 tok.py
echo "== 3. full-precision training";    python3 train.py 999 2 9000
echo "== 4. number ranges";              python3 calib.py
echo "== 5. 2-bit retraining";           for r in 1 2 3 4; do python3 qat.py $r 9.3; done
echo "== 6. integer check";              python3 intm.py q4.pt
echo "== 7. build the tape";             python3 build.py q4.pt
if command -v tap2sna.py >/dev/null; then
  echo "== 8. test in an emulated 128K Spectrum"
  tap2sna.py -c machine=128 -c finish-tape=0 --start 32768 "$NAME.tap" "$NAME.z80"
  python3 test/chk.py '["who are you?", "hello"]'
fi
echo "Done: $NAME.tap"
