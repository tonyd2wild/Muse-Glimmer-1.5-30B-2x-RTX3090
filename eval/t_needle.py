"""Long-context needle: ~TARGET tokens haystack, two needles + a distractor, then a 2nd question on the same prefix
(tests prompt-cache reuse with the SWA cache). Usage: python3 t_needle.py [target_tokens]"""
import json, os, random, sys
from gclient import chat, ntok, summary, log

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
HERE = os.path.dirname(os.path.abspath(__file__))
random.seed(1218)
names = ["Ava", "Marcus", "Lena", "Tomas", "Priya", "Jonah", "Keiko", "Rafael", "Nadia", "Owen", "Sana", "Victor"]
towns = ["Millbrook", "Ashford", "Crestview", "Dunmore", "Elmstead", "Fairhaven", "Glenwood", "Harlow", "Ivydale"]
things = ["the bakery", "the old mill", "the river bridge", "the library", "the bus depot", "the orchard", "the clock tower"]
verbs = ["repaired", "painted", "inspected", "photographed", "measured", "cleaned", "visited", "sketched"]


def sentence():
    return (f"In {random.choice(towns)}, {random.choice(names)} {random.choice(verbs)} {random.choice(things)} "
            f"on day {random.randint(1, 365)} and logged {random.randint(2, 980)} notes about it. ")


sample = "".join(sentence() for _ in range(200))
tpc = ntok(sample) / len(sample)
chars = int(TARGET / tpc)
hay = []
n = 0
while n < chars:
    s = sentence()
    hay.append(s)
    n += len(s)
needle1 = "IMPORTANT RECORD: The access code for the Heron vault is 7319-KESTREL. "
distract = "IMPORTANT RECORD: The access code for the Falcon vault is 2284-OSPREY. "
needle2 = "IMPORTANT RECORD: Dr. Imani Okafor's favorite tea is smoked lapsang souchong. "
hay.insert(int(len(hay) * 0.30), distract)
hay.insert(int(len(hay) * 0.50), needle1)
hay.insert(int(len(hay) * 0.85), needle2)
doc = "".join(hay)
print("haystack tokens:", ntok(doc), flush=True)

out = os.path.join(HERE, "res_needle.jsonl")
for i, q in enumerate(["What is the access code for the Heron vault? Answer with just the code.",
                       "What is Dr. Imani Okafor's favorite tea? Answer in a few words."]):
    msgs = [{"role": "user", "content": "Read the following log carefully.\n\n<log>\n" + doc + "\n</log>\n\n" + q}]
    res = chat(msgs, stream=True, reasoning_effort="low", max_tokens=2000, timeout=1200)
    rec = {"q": i, "question": q, **summary(res), "content": res["content"][:400],
           "reasoning_tok": ntok(res["reasoning"])}
    log(out, rec)
    print(json.dumps(rec), flush=True)
