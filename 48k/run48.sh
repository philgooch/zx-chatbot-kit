#!/bin/sh
# The 48K version: every step, from training text to tape. Run it from the 48k folder:
#   cd 48k && sh run48.sh ../configs/zadok.json
# or ../configs/archivist.json. 45 to 60 minutes on two processor cores.
set -e
CFG=${1:-../configs/zadok.json}
DATA=../$(python3 -c "import json;c=json.load(open('$CFG'));print(c.get('data48',c['data']))")
MAXW=$(python3 -c "import json;print(json.load(open('$CFG')).get('max_words_48',99999))")
FPMIN=$(python3 -c "import json;print(json.load(open('$CFG')).get('fp_minutes_48',9))")
NAME=$(python3 -c "import json;print(json.load(open('$CFG'))['name'])")48
echo "== 1. training text";              ZADOK_SRC=../source/pg73181.txt python3 "$DATA" 300000 1 > corpus.jsonl
echo "== 2-3. vocabulary and full-precision training"; python3 train48.py $FPMIN $MAXW
echo "== 4-5. number ranges and 4-bit retraining";      for r in 1 2 3 4; do python3 qat48.py $r 8; done
echo "== 6. integer check";              python3 int48.py q48_4.pt
echo "== 7. build the tape";             python3 build48.py q48_4.pt "$CFG"
if command -v tap2sna.py >/dev/null; then
  echo "== 8. test in an emulated 48K Spectrum"
  START=$(python3 -c "import json;print(json.load(open('$NAME.json'))['start'])")
  tap2sna.py -c finish-tape=0 --start $START "$NAME.tap" "$NAME.z80"
  python3 test/chk48.py "$CFG" '["who are you?", "hello"]'
fi
echo "Done: $NAME.tap"
