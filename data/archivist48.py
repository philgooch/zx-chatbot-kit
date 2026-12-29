"""Training conversations for the 48K Archivist: the same lines as archivist.py, cut down to fit a
vocabulary small enough for 48K. Every answer is split into sentences. Sentences are then dropped,
least-used words first, until the answers use only ANSWER_WORDS different words. Each subject
always keeps its description, where it is, and one fact; each everyday subject and each simple
exchange keeps at least one answer.
Usage: python3 data/archivist48.py N SEED > corpus.jsonl"""
import sys, os, re, json, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
N, SEED = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
sys.argv = sys.argv[:1]
import archivist as A
ANSWER_WORDS = 900
tok = lambda s: re.findall(r"[a-z0-9']+|[^\sa-z0-9']", s.lower())
split = lambda a: re.split(r'(?<=[.?!])\s+', a.strip())

def keep_sentences():
    A.R.seed(12345); sc = collections.Counter()
    for _ in range(60000):
        q, a = A.sample(); sc.update(split(a))
    prot = set()
    for kind, name, al, what, where, facts in A.ENT: prot |= set(split(what)) | set(split(where))
    fw = set(w for s in prot for w in tok(s))
    for kind, name, al, what, where, facts in A.ENT:
        f = min(facts, key=lambda x: (len(set(tok(x)) - fw), x)); prot |= set(split(f)); fw |= set(tok(f))
    cheapest = lambda ans: min(ans, key=lambda a: (len(set(tok(a))), a))
    for words, ans in A.TOP: prot |= set(split(cheapest(ans)))
    for w, qs, ans, qm in A.SIMPLE:
        if not callable(ans): prot |= set(split(cheapest(ans)))
    forced = set(w for s in prot if s in sc for w in tok(s))
    wsent = collections.defaultdict(set)
    for s in sc:
        for w in set(tok(s)): wsent[w].add(s)
    mass = {w: sum(sc[s] for s in ss) for w, ss in wsent.items()}
    alive = set(sc); words = set(wsent)
    while len(words) > ANSWER_WORDS:
        w = min(sorted(words - forced), key=lambda w: mass[w]); words.discard(w)
        for s in wsent[w]:
            if s in alive:
                alive.discard(s)
                for v in set(tok(s)): mass[v] -= sc[s]
    return alive, words

if __name__ == '__main__':
    alive, words = keep_sentences(); A.R.seed(SEED); k = 0
    ok = lambda s: s in alive or not set(tok(s)) - words
    while k < N:                         # as archivist.py's sample(), but cutting the answer before the extras
        r = A.R.random()
        if r < .40: q, a, qm, al = A.entity_qa()
        elif r < .57: q, a, qm, al = A.topic_qa()
        elif r < .86: q, a, qm, al = A.simple_qa()
        elif r < .98: q, a, qm, al = A.fallback_qa()
        else: q, a, qm, al = A.gibberish_qa()
        q = A.surface(q, qm, al)
        a = ' '.join(s for s in split(A.cap(a.strip())) if ok(s))
        if not a: continue               # nothing of the answer itself is left
        if A.R.random() < .12 and ok(o := A.pick(A.OPEN)): a = o + " " + a
        if A.R.random() < .22 and len(a) < 170 and ok(f := A.pick(A.FLOUR)): a = a + " " + f
        if len(q) > 60 or len(a) > 240: continue
        print(json.dumps([q, a])); k += 1
