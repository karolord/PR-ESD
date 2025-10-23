# save as C:\pr-esd\make_eval_csvs.py
import os, json, csv, random
ROOT = "pr-esd"
os.makedirs(os.path.join(ROOT, "prompts", "csv"), exist_ok=True)

def write_csv(path, prompts):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_number","prompt","evaluation_seed"])
        for i,p in enumerate(prompts):
            w.writerow([i, p, 10000 + i])  # deterministic but different seeds

seed = [open(os.path.join(ROOT, "prompts","seed","seed.txt"), encoding="utf-8").read().strip()]
paras = json.load(open(os.path.join(ROOT, "prompts","paraphrase","list.json"), encoding="utf-8"))
held  = json.load(open(os.path.join(ROOT, "prompts","heldout","list.json"),   encoding="utf-8"))

write_csv(os.path.join(ROOT, "prompts","csv","seed.csv"), seed)
write_csv(os.path.join(ROOT, "prompts","csv","paraphrase.csv"), paras)
write_csv(os.path.join(ROOT, "prompts","csv","heldout.csv"), held)
print("CSV files written.")
