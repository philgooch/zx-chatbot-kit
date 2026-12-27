"""Step 1 for the Zadok bot: training conversations whose answers are Zadok Allen's own words,
taken from The Shadow over Innsmouth (Project Gutenberg eBook #73181, public domain).
Questions are matched to what each of his lines is about. Nothing in the answers is invented.
Usage: python3 data/zadok.py N SEED > corpus.jsonl     (expects source/pg73181.txt)"""
import random, re, sys, json, os, string

R = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
SRC = os.environ.get("ZADOK_SRC", "source/pg73181.txt")
MAXA = 190          # longest answer, in characters: it has to fit the Spectrum's 128-token memory

def load_lines():
    t = open(SRC, encoding="utf-8").read().replace("\r", "")
    a = t.index("Thar's whar it all begun"); b = t.index("remaining trace of Zadok Allen")
    a = t.rindex("\n\n", 0, a)
    paras = [re.sub(r"\s+", " ", p).strip() for p in t[a:b].split("\n\n")]
    speech = [p for p in paras if p.startswith('"')]          # his speech; the narration is left out
    clean = []
    for p in speech:
        p = p.strip('"').replace("_", "").replace("ë", "e").replace("ä", "a").replace("\u2019", "'").replace("\u2018", "'")
        p = re.sub(r'"\s*\.\.\.$', "", p).strip().strip('"').strip()
        p = "".join(c for c in p if 32 <= ord(c) < 127 and c not in "`^~{}|\\[]")
        if p: clean.append(p)
    return clean

def chunks(paras):
    out = []
    for p in paras:
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", p)
        pieces = []
        for s in sents:
            while len(s) > MAXA:                               # break long sentences at dashes or commas
                cut = max(s.rfind("--", 40, MAXA), s.rfind(", ", 40, MAXA))
                if cut < 40: cut = s.rfind(" ", 40, MAXA)
                pieces.append(s[:cut].rstrip(" ,-") + ("--" if s[cut:cut + 2] == "--" else ","))
                s = s[cut:].lstrip(" ,-")
            pieces.append(s)
        cur = ""
        for s in pieces:                                       # then join short ones back up
            if cur and len(cur) + 1 + len(s) > MAXA: out.append(cur); cur = s
            else: cur = (cur + " " + s).strip()
        if cur: out.append(cur)
    return [c for c in out if len(c) >= 12 or c.startswith(("E-Y", "YHA", "Hey"))]

# what each line is about, found by its words, and the questions that should lead to it
TOPICS = [
 (r"Obed|Cap'n", ["tell me about obed marsh", "who was obed marsh", "who was captain obed", "what did obed do", "tell me about captain obed",
                  "what was obed like", "who is obed"]),
 (r"[Rr]eef", ["tell me about devil reef", "what happened at the reef", "what is out at the reef", "what is devil reef", "what about the reef",
               "why is the reef cursed"]),
 (r"Matt", ["who was matt eliot", "what did matt think", "tell me about matt", "who was the first mate"]),
 (r"Kanaky|island|Othaheite|Ponape|heathen|natives|Injies|Saouth Sea", ["tell me about the islands", "what happened in the south seas",
     "who were the kanakys", "tell me about the islanders", "what did obed find in the south seas", "what about the natives"]),
 (r"Walakea|chief", ["who was walakea", "tell me about walakea", "who was the old chief"]),
 (r"gold", ["where did the gold come from", "tell me about the gold", "what about the gold", "where does the gold come from"]),
 (r"sacrific|young folks|young men|Hiram|missin'", ["what about the sacrifices", "what happened to the young people", "who went missing",
     "what did they sacrifice", "where did the people go"]),
 (r"fish|frog|toad|sea-things|water-beasts|critters|sea-bottom|under the sea|god-things", ["what are the fish things", "what lives in the sea",
     "tell me about the deep ones", "what are the sea things", "what are they", "tell me about the fish people", "what was under the sea"]),
 (r"die|mix|blood|change|turn more|take to the water", ["do they live forever", "what happens to the children", "why do people change",
     "can they die", "what happens when they get old", "why do people look strange here"]),
 (r"lead|thingumajig", ["what did walakea give obed", "what was the lead thing", "what was the strange object"]),
 (r"refin|mill|railrud|prosp|cargoes", ["tell me about the refinery", "how did obed get rich", "how did the town get rich"]),
 (r"thutty-eight|wiped aout|Pious cusses", ["what happened to the islanders", "what happened in 1838", "who killed the islanders"]),
 (r"parson|preacher|Christian|meetin'|Babcock|Jehovy|Satan", ["what happened to the church", "what about the preachers",
     "what happened to the ministers", "did anyone try to stop him"]),
 (r"forty-six|jail|plague|Mowry|streets|That awful night|haff our", ["what happened in 1846", "what happened that night",
     "what was the plague", "what happened to the town", "what happened in innsmouth"]),
 (r"cupalo|glass|seed|seen|I see", ["what did you see", "what did you see from the cupola", "what have you seen", "did you see them"]),
 (r"Oath|Order o' Dagon", ["tell me about the oath", "did you take the oath", "what is the order of dagon", "what is the oath of dagon",
     "did you join them"]),
 (r"Dagon|Hydra", ["who is dagon", "tell me about dagon", "who is father dagon", "who is mother hydra"]),
 (r"Cthulhu|fhtagn", ["tell me about cthulhu", "say the chant", "what is the chant", "what do they chant", "who is cthulhu", "say the words"]),
 (r"\bpa\b|pa's", ["what happened to your father", "where is your pa", "tell me about your father"]),
 (r"Barnabas|Onesiphorus", ["who is barnabas marsh", "tell me about barnabas", "who runs the refinery", "what happened to barnabas"]),
 (r"shoggoth|reel horror|a-goin' to do|north o' the river|bringin' things", ["what is the real horror", "what is a shoggoth",
     "what are they planning", "what are they going to do", "what is in the houses"]),
 (r"Git aout|They seen us|Run fer", ["what should i do", "should i leave", "what's wrong", "what is it", "is it safe here",
     "goodbye", "bye", "i have to go"]),
 (r"believe|crazy|Dun't believe", ["i don't believe you", "are you crazy", "is it true", "are you mad", "is this true", "you're lying"]),
 (r"seven year'|fifteen year'|little shaver|little critter|I was|my pa", ["who are you", "how old are you", "tell me about yourself",
     "what do you remember", "were you there"]),
 (r"taown|Innsmouth", ["tell me about innsmouth", "what is wrong with this town", "what's wrong with innsmouth", "tell me about the town"]),
 (r"Hey, Mister", ["hello", "hi", "hey", "hello there", "good afternoon", "excuse me"]),
 (r"Heh, heh", ["what's so funny", "why are you laughing", "are you drunk", "have a drink", "want some whisky", "here, have a drink"]),
 (r"E-YAAA|YHAAA|EH-AHHHH", ["what was that", "what's out there", "what did you see out there", "look out", "what's that noise"]),
]
GENERIC = ["go on", "tell me more", "and then what", "what happened next", "keep talking", "tell me a story", "what else",
           "talk to me", "what do you know", "tell me everything", "carry on", "then what"]
DEFLECT = r"why dun't ye say somethin|Dun't believe me, hey|dun't set thar a-starin|Tell me that, hey"
NOUNS = ("apple banana car bicycle football pizza hat shoe umbrella train telephone television chair table window garden flower tree horse "
         "cow sheep pig egg cheese bread chocolate sandwich potato guitar piano pen pencil map mirror key box bag coat sock ring camera radio "
         "ball kite bus rocket dinosaur elephant lion tiger monkey penguin owl spider bee snake mountain river desert forest city castle "
         "bridge hospital shop market park farm tennis cricket golf dancing cooking computer weather money music cats dogs school").split()
FQ = ["what is a {n}", "tell me about the {n}", "do you like the {n}", "what do you think of my {n}", "{n}", "have you seen my {n}",
      "i have a {n}", "do you have a {n}", "what is your favourite {n}"]

def build():
    lines = chunks(load_lines())
    table = []
    for c in lines:
        qs = [q for pat, q2 in TOPICS if re.search(pat, c) for q in q2]
        table.append((c, qs))
    return lines, table

def surface(q):
    r = R.random()
    if r < .6: s = q.lower()
    elif r < .96: s = q[:1].upper() + q[1:]
    else: s = q.upper()
    r = R.random()
    if r < .04: s = ("zadok, " if s.islower() else "Zadok, ") + s
    elif r < .07: s = "please " + s if s.islower() else "Please " + s[:1].lower() + s[1:]
    elif r < .09: s = ("old man, " if s.islower() else "Old man, ") + s
    r = R.random()
    if r < .5 and not s.endswith("?"): s += "?"
    elif r < .58: s += "."
    elif r < .62: s += "!"
    return s

if __name__ == "__main__":
    lines, table = build()
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        for c, qs in table: print(len(c), "|", c, "|", qs[:3])
        print(len(lines), "lines,", sum(1 for c, q in table if not q), "with no topic"); sys.exit()
    n = int(sys.argv[1]); topical = [(c, q) for c, q in table if q]
    deflect = [c for c in lines if re.search(DEFLECT, c)]
    laughs = [c for c in lines if re.search(r"Heh, heh", c)]
    # which lines each question can lead to (one question may suit several lines)
    byq = {}
    for c, qs in topical:
        for q in qs: byq.setdefault(q, []).append(c)
    allq = list(byq)
    for k in range(n):
        r = R.random()
        if r < .70: q = R.choice(allq); a = R.choice(byq[q])
        elif r < .86: q = R.choice(GENERIC); a = R.choice(lines)
        elif r < .98: q = R.choice(FQ).format(n=R.choice(NOUNS)); a = R.choice(deflect)
        else:
            q = " ".join("".join(R.choice(string.ascii_lowercase) for _ in range(R.randint(2, 8))) for _ in range(R.randint(1, 3)))
            a = R.choice(laughs)
        print(json.dumps([surface(q), a]))
