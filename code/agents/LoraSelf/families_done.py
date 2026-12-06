"""Which student families have all gain files (with per_text) on this box."""
import glob, json, os
F = json.load(open("data/families.json"))
have = {os.path.basename(p)[5:11] for p in glob.glob("results/LoraSelf/gain_*.json") if '"per_text"' in open(p).read()}
for fam, d in F.items():
    ids = sorted({m[:6] for m in d["members"] if d.get("split", {}).get(m) in ("public", "private")} | ({d["control"][:6]} if d.get("control") else set()))
    miss = [m for m in ids if m not in have]
    print(fam, f"{len(ids) - len(miss)}/{len(ids)}", "COMPLETE" if not miss else "missing " + " ".join(miss))
