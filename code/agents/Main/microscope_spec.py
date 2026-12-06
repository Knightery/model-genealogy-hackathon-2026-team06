"""Build the stage / pair specification for agents/Main/microscope.py from the scorer-verified stage table."""
import json, os, re, sys
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, P + "/lib")
import wg
st = json.load(open(P + "/results/Main/stages_best.json"))
spec = {}
for fam in ["G12", "G31", "A9", "O21", "L70"]:
    F = wg.families()[fam]
    rid = lambda pfx: ("pub:" + fam) if (pfx.startswith("gpt-os") or pfx.startswith("Llama") or pfx.startswith("Meta")) else wg.resolve(pfx)
    stages = []
    for s in st:
        if s["family"] != fam:
            continue
        p, c = rid(s["parent"]), rid(s["child"])
        stages.append([p, c, "stage"])
        m = re.search(r"first save = (\w{6})", s["run"])
        if m:
            n1 = rid(m.group(1))
            stages += [[p, n1, "first_save"], [n1, c, "second_segment"]]
    if fam == "A9":
        r = wg.resolve
        stages += [[r("de732c"), r("7bfc48"), "composite"], [r("de732c"), r("627607"), "composite"], [r("9bce30"), r("627607"), "composite"]]
    if fam == "O21":
        r = wg.resolve
        stages += [[r("5ea7dc"), r("466465"), "composite"]]
    if fam == "G31":
        r = wg.resolve
        stages += [[r("13b7fe"), r("bf24be"), "composite"], [r("f1a05b"), r("379dbc"), "composite"]]
    pairs = []
    hubs = {s[1] for s in stages if s[0] == F.get("control")} if fam == "G12" else set()
    for i, a in enumerate(stages):
        for j, b in enumerate(stages):
            if j <= i:
                continue
            if a[0] == b[0] and a[2] == b[2] == "stage":
                pairs.append([i, j, "siblings"])
            elif a[0] == b[0] and {a[2], b[2]} == {"stage", "first_save"}:
                continue
            elif a[1] == b[0] and "composite" not in (a[2], b[2]):
                pairs.append([i, j, "consecutive"])
            elif b[1] == a[0] and "composite" not in (a[2], b[2]):
                pairs.append([j, i, "consecutive"])
            elif fam == "G12" and a[2] == b[2] == "stage" and a[0] in hubs and b[0] in hubs and a[0] != b[0]:
                pairs.append([i, j, "cross_hub"])
    ck = []
    for p, c, _ in stages:
        for x in (p, c):
            if x not in ck:
                ck.append(x)
    spec[fam] = {"ckpts": ck, "shards": [F["control"]] if F.get("control") else [], "stages": stages, "pairs": pairs}
    import collections
    print(fam, "ckpts", len(ck), "stages", len(stages), dict(collections.Counter(s[2] for s in stages)), "pairs", len(pairs), dict(collections.Counter(p[2] for p in pairs)))
json.dump(spec, open(P + "/agents/Main/microscope_spec.json", "w"), indent=0)
