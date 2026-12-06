"""Fork features against the keys (evaluation only)."""
import json, os, sys, collections
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/Opening"); import sig as S
sys.path.insert(0, f"{P}/agents/IdentLeak"); import merge as M
D = json.load(open(f"{P}/results/Opening/fork.json")); feat = D["feat"]; FAM = S.family_of()
wb = json.load(open(f"{P}/results/Main/world_best.json"))
KEY = {k.split("/")[-1][:6]: {c: set(ts) for c, ts in v["key"].items()} for k, v in wb.items()}
SPLIT = {s: M.ROSTER[s][1] for s in KEY}
def canon(name):                       # same fork across tokenizers: teacher|prefix|token@cap with spaces/apostrophes normalised
    t, pre, rest = name.split("|", 2); tok, cap = rest.rsplit("@", 1)
    return f"{t}|{pre.strip()}|{tok.strip().rstrip(chr(39) + 's').strip() or tok.strip()}@{cap}"
def table():
    rows = collections.defaultdict(list)
    for s, d in feat.items():
        for name, v in d.items():
            rows[canon(name)].append((s, v["lp"], v["n"]))
    return rows
if __name__ == "__main__":
    want = sys.argv[1:]
    rows = table()
    print(f"{'fork@capability':44}{'cell n':>7}{'min':>7} |{'else n':>7}{'range':>15} |{'absent n':>9}{'max':>7}{'2nd max':>8} | holdout range")
    for name in sorted(rows):
        t = name.split("|")[0]; cap = name.rsplit("@", 1)[1]
        if want and not any(w in name for w in want): continue
        pos = [(v, s) for s, v, n in rows[name] if s in KEY and t in KEY[s].get(cap, ())]
        oth = [(v, s) for s, v, n in rows[name] if s in KEY and t not in KEY[s].get(cap, ()) and any(t in x for x in KEY[s].values())]
        neg = sorted([(v, s) for s, v, n in rows[name] if s in KEY and not any(t in x for x in KEY[s].values())], reverse=True)
        hol = [v for s, v, n in rows[name] if s not in KEY]
        if not pos and not oth: continue
        f = lambda x: f"{x:7.2f}"
        print(f"{name:44}{len(pos):7}{(f(min(pos)[0]) if pos else '      -')} |{len(oth):7}{(f(min(oth)[0]) + '..' + f(max(oth)[0]).strip() if oth else '-'):>15} |{len(neg):9}{(f(neg[0][0]) if neg else '      -')}{(f(neg[1][0]) if len(neg) > 1 else '      -'):>8} | {(f(min(hol)) + '..' + f(max(hol)).strip()) if hol else '-'}")
    for w in want:
        for name in sorted(rows):
            if w not in name: continue
            t = name.split("|")[0]; cap = name.rsplit("@", 1)[1]
            print(f"\n=== {name}   (* cell in key, + teacher elsewhere, . absent, ? holdout; p = public)")
            for fam in ("G12", "G31", "O21", "A9"):
                r = sorted([(v, s) for s, v, n in rows[name] if FAM[s] == fam], reverse=True)
                lab = lambda s: "?" if s not in KEY else ("*" if t in KEY[s].get(cap, ()) else ("+" if any(t in x for x in KEY[s].values()) else "."))
                print(f"  {fam}: " + "  ".join(f"{s}{lab(s)}{'p' if SPLIT.get(s) == 'public' else ''}{v:.2f}" for v, s in r))
