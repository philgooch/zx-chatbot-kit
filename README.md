# A transformer chatbot for the 128K ZX Spectrum

This kit trains a tiny Llama-style language model (260,032 parameters, the same shape as
Andrej Karpathy's `stories260K`) on question-and-answer pairs. It squashes the weights to 2 bits,
then builds a tape file that runs the whole model on a standard 128K Spectrum. It needs no
SD card, extra memory or floating point.

| Zadok Allen | The Archivist |
|---|---|
| ![Zadok Allen answering "what is a shoggoth?" and "goodbye" on a 128K Spectrum](images/zadok.gif) | ![The Archivist answering "who are you?" and "tell me a joke" on a 128K Spectrum](images/archivist.gif) |

*Time-lapses from an emulated 128K Spectrum, one frame per word piece. Each answer really takes 2 to 7 minutes.*

It comes with two characters:

- **Zadok Allen** (`data/zadok.py`): every answer is his own dialogue from H. P. Lovecraft's
  *The Shadow over Innsmouth*, matched to questions about what each line is about.
- **The Archivist** (`data/archivist.py`): an invented librarian at Miskatonic University, with
  newly written lines.

`config.json` chooses which one to build. It's set to Zadok; copy `configs/archivist.json` over it to build the Archivist.

## Just want to try it?

Ready-built tapes and snapshots for both characters are on the repository's **Releases** page.
Open the `.z80` snapshot in a 128K emulator such as Fuse to start instantly, or load the `.tap`
with **Tape Loader** from the 128K menu.

## What you need

- Python 3.10 or later, with `pip install torch numpy pillow`
- The Pasmo Z80 assembler (`apt install pasmo`, `brew install pasmo`, or build it from source)
- Optional, for testing: SkoolKit (`pip install skoolkit`), which provides the `tap2sna.py`
  emulator tool
- An ordinary computer. Everything was developed on two CPU cores with no GPU.
- **For Zadok:** the plain-text version of Project Gutenberg eBook #73181, saved as
  `source/pg73181.txt`

## Quick start

```sh
./run_all.sh          # about 1.5 hours on two cores
```

The result is `NAME.tap` (`zadok.tap` or `archivist.tap`). Load it on a 128K Spectrum, or a
128K emulator such as Fuse, using **Tape Loader** from the 128K menu. Don't use 48 BASIC:
it locks the memory paging that this program depends on.

## Making an instant-loading snapshot (.z80)

A `.z80` file is a snapshot: a saved copy of the Spectrum's whole memory and processor state,
including all eight 128K memory banks and the setting for which bank is paged in. Opening one
puts the machine back exactly as it was, so there's no tape loading. There are two ways to make
one.

**With SkoolKit.** `run_all.sh` does this automatically as step 8 if SkoolKit is installed.

```sh
pip install skoolkit
tap2sna.py -c machine=128 -c finish-tape=0 --start 32768 zadok.tap zadok.z80
```

This loads the tape through the real 128K ROM in a simulated Spectrum, so the BASIC loader
runs and every block lands in its bank. It then saves the result.

- `machine=128` emulates a 128K Spectrum, so the snapshot includes all eight banks and the
  paging setting. Without it you'd get a 48K snapshot with most of the model missing.
- `--start 32768` makes the snapshot start at the engine's entry point, which is why it starts
  instantly.
- `finish-tape=0` is SkoolKit's default handling of the end of the tape. Leave it as it is.

**By hand in an emulator.** Load the `.tap` with Tape Loader from the 128K menu. When the
question prompt appears, save a snapshot (in Fuse: **File > Save Snapshot**, choosing `.z80`
or `.szx`). The snapshot then opens at the question prompt and behaves the same.

## The steps

Each step is a separate script, so you can run them one at a time and check the result.

| Step | Command | What it does | Time (2 cores) |
|---|---|---|---|
| 1 | `python3 data/zadok.py 300000 1 > corpus.jsonl` | Writes the training conversations as JSON lines: `["question", "answer"]` | seconds |
| 2 | `python3 tok.py` | Builds a 512-piece vocabulary (`vocab.bin`) and turns the conversations into token sequences (`data.pt`) | 1 minute |
| 3 | `python3 train.py 999 2 9000` | Trains the full-precision model from scratch (`model.bin`). If interrupted, run it again to resume. | 30 minutes |
| 4 | `python3 calib.py` | Measures how big the numbers inside the model get, to choose fixed-point scales (`units.json`) | seconds |
| 5 | `python3 qat.py 1 9.3` … `python3 qat.py 4 9.3` | Four rounds of retraining with 2-bit weights, each copying the full-precision model (`q1.pt` … `q4.pt`) | 40 minutes |
| 6 | `python3 intm.py q4.pt` | An exact Python copy of the Z80's integer arithmetic. Its answer loss should match round 4's, and it checks for overflow. | 1 minute |
| 7 | `python3 build.py q4.pt` | Packs the weights and tables into memory banks, assembles the engine and writes `NAME.tap` plus `NAME.asm`, the complete engine source | seconds |
| 8 | `tap2sna.py -c machine=128 -c finish-tape=0 --start 32768 NAME.tap NAME.z80`, then `python3 test/chk.py '["hello"]'` | Loads the tape through the real 128K ROM in an emulator, asks questions and checks that the answers match Python token for token | 1 minute per question |

The training runs are random, so your model won't be identical to mine, but it should behave
the same way. "Answer loss" is the number to watch: lower is better. The Archivist finished
round 4 at about 0.2. Zadok's lines are fewer, so he learns them better: his full-precision
model reached 0.046, and one round of 2-bit retraining already matched it (0.048). If round 1
gets close to the full-precision figure, you can skip the remaining rounds and build from `q1.pt`.

## Making your own character

Write a script like `data/zadok.py` that prints JSON lines of `["question", "answer"]`, and point
`config.json` at it. Change `name`, `title`, the two `ask` lines and the `default` question there
too. Some limits:

- **Length:** keep answers under about 190 characters and questions under 60. The question,
  answer and three special tokens must fit in 128 tokens, which is the model's whole memory.
- **Characters:** use plain ASCII only. The Spectrum can't show anything else, and the Z80
  tokeniser drops characters it doesn't know.
- **How much to write:** a few thousand words of distinct answers works well. The model mostly
  memorises them and learns which one fits which question. With much more varied text, it
  starts to babble.
- **Training set size:** generate a few hundred thousand pairs, with many phrasings of each
  question (lower case, capitals, with and without question marks), so it copes with what
  people actually type.

## How it works

- **Model:** a decoder-only transformer with 5 layers, a 64-wide model dimension, 8 attention
  heads sharing 4 key/value heads, a feed-forward size of 172, rotary positions and RMS norm,
  plus a 512-piece vocabulary whose matrix doubles as the output layer.
- **Weights:** 2 bits each, with a scale for each row. The vocabulary matrix uses 4 bits. Four
  weights share a byte, so each byte of weights needs just one table lookup per input group.
- **Memory:** each of the five layers fills one 16K bank (weights at D000h, and the remembered
  keys and values for 128 positions at C000h). Bank 0 holds the vocabulary matrix. The engine
  and its tables sit between 6000h and 9FFFh.
- **Arithmetic:** everything is integer. Multiplication uses quarter-square tables, the
  attention softmax uses an exponent table, and sampling adds pre-computed Gumbel noise to
  each score and takes the largest. That's equivalent to sampling at the chosen temperature.
- **Speed:** about 3.8 to 6 seconds per token, so a typical answer takes 1.5 to 5 minutes.
- **Tokeniser:** the Z80 tokenises your typing with the same joining rules as `tok.py`, then
  adds a separator token. The answer starts after the separator and stops at an end token.

## Files

```
run_all.sh        every step in order
config.json       which character, and its title, prompts and sampling temperature
configs/          ready-made settings for Zadok and the Archivist
source/           put pg73181.txt here (not included: download it from Project Gutenberg)
data/             the training-conversation scripts
tok.py            step 2      model.py   the model in PyTorch (used by every step)
train.py          step 3      calib.py   step 4
qat.py            step 5      intm.py    step 6
build.py          step 7
engine/llama.asm  the Z80 transformer engine
engine/ui.asm     screen, keyboard, tokeniser (build.py fills in the title and prompts)
test/             emulator checks (chk.py, typed.py) and a GIF recorder (gif.py)
```

## Credits and rights

- **Model shape and approach:** Andrej Karpathy's llama2.c and `stories260K`. The models here
  are trained from scratch; none of his weights are used.
- **The Shadow over Innsmouth:** published by Project Gutenberg (eBook #73181) as public domain
  in the United States, and in the public domain in the UK and EU. Check your local law.
- **The Archivist's lines:** newly written for this kit.
- **Licence:** the kit's code and the Archivist's lines are under the MIT licence (see `LICENSE`).
