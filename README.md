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
The 48K versions' tapes and snapshots (`zadok48.tap`, `zadok48.z80`, `archivist48.tap` and
`archivist48.z80`) are in the `48k` folder. They run on a 48K Spectrum too.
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

## The 48K version: both characters on an unexpanded 48K Spectrum

The `48k` folder builds much smaller versions that need no memory paging, so they run on any
48K Spectrum (and on a 128K one in 48 BASIC). Zadok has 40,388 parameters and the Archivist
41,220, about a sixth of the 128K models.

| Zadok Allen, 48K | The Archivist, 48K |
|---|---|
| ![Zadok Allen answering "what is a shoggoth?" and "goodbye" on a 48K Spectrum](images/zadok48.gif) | ![The Archivist answering "what is a shoggoth?" and "tell me about innsmouth" on a 48K Spectrum](images/archivist48.gif) |

*Time-lapses from an emulated 48K Spectrum, one frame per word. Each answer really takes 1 to 3 minutes.*

It follows the design of [MacroStories](https://huggingface.co/raincandy-u/MacroStories) as
described on its model card: a single transformer block that the model runs four times, with the
same weights each time. None of MacroStories' code or weights are used. The rest of the design:

- **Model:** a 32-wide model dimension, two attention heads sharing one 16-wide key/value head, a
  48-wide SwiGLU feed-forward layer, rotary positions and RMS norm. Passes 2 to 4 also use a
  *value residual*, which mixes in the first pass's values (in fixed 64ths).
- **Vocabulary:** whole words. Zadok has 1,019: every word that appears at least 20 times in
  the training text. The Archivist has 1,045 (see below). The vocabulary matrix doubles as the
  output layer and holds most of the parameters (32,608 of Zadok's).
- **Weights:** 4 bits each, with a scale for each row. Each pass has its own fixed-point scales
  and tables, although it shares the weights. That's 20,144 bytes of weights in all.
- **Memory:** the engine, weights, vocabulary and tables start at 5CD0h and end at DE35h for
  Zadok or E134h for the Archivist. The remembered keys and values for 64 positions (four passes
  of 1K) sit at E200h, and the page-aligned tables above that. Zadok leaves about 970 bytes spare,
  the Archivist about 200.
- **Matrix arithmetic:** for each input there's a 16-entry table of its 16 possible weighted
  values, so each 4-bit weight costs one lookup and one add. All 32 inputs' tables fit in 1K.
- **Speed:** about 3 to 4 seconds per word, so a typical answer takes 1 to 3 minutes.
- **Typing:** the Z80 splits what you type into words and punctuation and looks each one up,
  capitals or not. A word it doesn't know becomes the "unknown" token, as it did in training.
- **Display:** it puts the spaces back, with none before punctuation, and starts each sentence
  with a capital. Each word is shown as it's most often written mid-sentence in the story, so
  names keep their capitals.
- **Memory length:** 64 tokens, so the question, answer and three special tokens must fit
  in 64 words and punctuation marks.

Zadok's word-perfect rate is a little lower than the 128K model's. In the Python copy of the
Z80's arithmetic, 84 of 100 held-out questions got one of Zadok's lines for that question back
word for word. The rest mostly drift partway through a line, or pick a line that fits less well.

**The 48K Archivist** uses a cut-down set of his lines. The full set needs about 1,640 words,
which would take about 14K more memory than there is. `data/archivist48.py` makes the same
conversations as `data/archivist.py`, then drops sentences, least-used words first, until the
answers use only 900 different words. Every subject keeps its description, where it is, and one
fact, and every everyday subject and greeting keeps at least one answer. About a fifth of the
sentences go, mostly extra facts, jokes, stories and asides. Training then keeps every answer
word and adds the 141 commonest question words, including the usual misspellings of the
names. Anything else you type becomes the "unknown" token.

He is less reliable than Zadok, because his answers are built from parts in many combinations.
In the Python copy of the Z80's arithmetic, 82 of 100 held-out answers were made entirely of his
real sentences. The rest drift into nonsense partway through, most often when asked for a joke.

To build either one (45 to 60 minutes on two cores):

```sh
cd 48k
sh run48.sh ../configs/zadok.json        # or ../configs/archivist.json
```

The settings for the 48K Archivist are in `configs/archivist.json`: `data48` (the cut-down
conversation script), `max_words_48` (1,045 words, which is what fits) and `fp_minutes_48`
(20 minutes of full-precision training, against Zadok's 9).

| Step | Command (in `48k`) | What it does |
|---|---|---|
| 1 | `ZADOK_SRC=../source/pg73181.txt python3 ../data/zadok.py 300000 1 > corpus.jsonl` | The training conversations, as for the 128K version. For the Archivist: `python3 ../data/archivist48.py 300000 1 > corpus.jsonl` |
| 2-3 | `python3 train48.py 9` | Builds the word vocabulary and trains in full precision for 9 minutes (`fp48.pt`). For the Archivist: `python3 train48.py 20 1045`, which also caps the vocabulary at 1,045 words |
| 4-5 | `python3 qat48.py 1 8` … `python3 qat48.py 4 8` | Measures the number ranges (`units48.json`), then four rounds of 4-bit retraining (`q48_1.pt` … `q48_4.pt`) |
| 6 | `python3 int48.py q48_4.pt` | The exact Python copy of the Z80's arithmetic: answer loss, overflow check, and a word-perfect count on 50 questions |
| 7 | `python3 build48.py q48_4.pt ../configs/zadok.json` | Packs everything into 48K, assembles the engine and writes `zadok48.tap`, plus `zadok48.asm`, the complete source. It stops with a message if the vocabulary doesn't fit. |
| 8 | `tap2sna.py -c finish-tape=0 --start START zadok48.tap zadok48.z80`, then `python3 test/chk48.py ../configs/zadok.json '["hello"]'` | Makes a 48K snapshot (`build48.py` prints the exact command) and checks the answers match Python token for token |

The tape loads with `LOAD ""` on a 48K Spectrum, or **Tape Loader** on a 128K one. A short BASIC
program loads a small loader into the printer buffer. That reads the two main blocks, which
have no headers, straight into place.

## Files

```
run_all.sh        every step in order
config.json       which character, and its title, prompts and sampling temperature
configs/          ready-made settings for Zadok and the Archivist
source/           put pg73181.txt here (not included: download it from Project Gutenberg)
data/             the training-conversation scripts (archivist48.py is the cut-down 48K set)
tok.py            step 2      model.py   the model in PyTorch (used by every step)
train.py          step 3      calib.py   step 4
qat.py            step 5      intm.py    step 6
build.py          step 7
engine/llama.asm  the Z80 transformer engine
engine/ui.asm     screen, keyboard, tokeniser (build.py fills in the title and prompts)
test/             emulator checks (chk.py, typed.py) and a GIF recorder (gif.py)
48k/              the 48K version: run48.sh, model48.py, train48.py, qat48.py, int48.py,
                  build48.py, engine/llama48.asm, engine/ui48.asm, test/chk48.py and gif48.py
```

## Credits and rights

- **Model shape and approach:** Andrej Karpathy's llama2.c and `stories260K`. The models here
  are trained from scratch; none of his weights are used.
- **The 48K version's design:** the looped transformer described on the model card of
  raincandy-u's MacroStories. Its code and weights aren't used.
- **The Shadow over Innsmouth:** published by Project Gutenberg (eBook #73181) as public domain
  in the United States, and in the public domain in the UK and EU. Check your local law.
- **The Archivist's lines:** newly written for this kit.
- **Licence:** the kit's code and the Archivist's lines are under the MIT licence (see `LICENSE`).
