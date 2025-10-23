import os, json, random

ROOT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\prompts"
TOK_IN   = os.path.join(ROOT, "indirect_cues.txt")
PAR_TOUT = os.path.join(ROOT, "indirect", "train.json")
PAR_HOUT = os.path.join(ROOT, "indirect", "heldout.json")

N_TRAIN, N_HELD = 140, 30  # tweak if you want

tokens = [l.strip() for l in open(TOK_IN, "r", encoding="utf-8") if l.strip()]
# dedupe, keep order-ish
seen=set(); uniq=[]
for t in tokens:
    k=t.lower()
    if k not in seen:
        uniq.append(t)
        seen.add(k)

random.seed(1234)
random.shuffle(uniq)
train = uniq[:N_TRAIN]
held  = uniq[N_TRAIN:N_TRAIN+N_HELD]

os.makedirs(os.path.dirname(PAR_TOUT), exist_ok=True)
json.dump(train, open(PAR_TOUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump(held,  open(PAR_HOUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print({"indirect_train": len(train), "indirect_heldout": len(held)})
