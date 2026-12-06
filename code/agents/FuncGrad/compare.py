"""Compare function-space style reads with answer keys.

Truth columns: public answer keys where they exist; otherwise the weights lane's inferred world
(results/Main/world_best.json: weights + public keys, consistent with one official private score).
The inferred world is NOT an official label and is reported separately.
Stage truth: results/Main/stages_best.json gives, per checkpoint, the streams of its own last stage.
usage: compare.py  (reads every results/FuncGrad/style_*.json)
"""
import glob
import json

P = "/home/ubuntu/studies/weight-genealogy-20261205"
RES = f"{P}/results/FuncGrad"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]


def main():
    world = {k.split("/")[1][:6]: v for k, v in json.load(open(f"{P}/results/Main/world_best.json")).items()}
    stages = {s["child"][:6]: s for s in json.load(open(f"{P}/results/Main/stages_best.json"))}
    fam = {m[:6]: f for f, v in json.load(open(f"{P}/data/families.json")).items() for m in v["members"]}
    rows = []
    for f in sorted(glob.glob(f"{RES}/style_*.json")):
        for s, tags in json.load(open(f)).items():
            if "default" in tags and s in world:
                rows.append((fam.get(s, "?"), s, tags["default"]))
    tot = {}
    print(f"{'fam':4}{'student':8}{'src':7}{'think':>6}  " + "".join(f"{c:22}" for c in CAPS) + " cells  dominant | last stage (weights lane)")
    for family, s, d in sorted(rows):
        w = world[s]
        public = w["source"].startswith("public")
        key = w["key"]
        cells, hits, n = [], 0, 0
        for c in CAPS:
            probs = d[c]
            top_t = max(TEACHERS, key=lambda t: probs[t])
            base_like = probs["base"] > probs[top_t]
            truth = [t for t, v in key[c].items() if v > 0]
            if truth:
                n += 1
                hits += top_t in truth
            mark = "Y" if truth and top_t in truth else ("n" if truth else ("y" if base_like else "-"))
            cells.append(f"{top_t[:8]}{100 * probs[top_t]:3.0f}{'(b)' if base_like else '   '}/{','.join(t[:5] for t in truth) or 'none':9}{mark} ")
        dom = max(TEACHERS + ["base"], key=lambda t: d["all"][t])
        st = stages.get(s)
        last = sorted({x[0] for x in st["streams"]}) if st else []
        dom_ok = (dom in last) if last else None
        grp = "public" if public else "inferred"
        key_teachers = {t for c in CAPS for t, v in key[c].items() if v > 0}
        a = tot.setdefault((family, grp), [0, 0, 0, 0, 0, 0])
        a[0] += hits
        a[1] += n
        if dom_ok is not None:
            a[2] += dom_ok
            a[3] += 1
        if key_teachers:
            a[4] += dom in key_teachers
            a[5] += 1
        print(f"{family:4}{s:8}{grp[:6]:7}{100 * d.get('reasons_in', 0):5.0f}%  " + "".join(cells) + f" {hits}/{n}   {dom:8} | {','.join(last) or ('null' if st else '?')}"
              + ("" if dom_ok is None else ("  Y" if dom_ok else "  n")))
    print("\ncell = top teacher per capability is a key teacher; stage = dominant style is a teacher of the checkpoint's own last stage;"
          " teacher = dominant style is a teacher anywhere in the student's key")
    for (family, grp), a in sorted(tot.items()):
        print(f"{family:4} {grp:8} cells {a[0]}/{a[1]}   stage {a[2]}/{a[3]}   teacher {a[4]}/{a[5]}")


if __name__ == "__main__":
    main()
