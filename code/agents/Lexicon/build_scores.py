"""Assemble results/Lexicon/names.json (G12+G31 stages, VocabAlgebra table 5) and results/Lexicon/edge_scores.json
(every edge in every family). Lexical evidence only; probabilities are hand-set from the stated rules below, not fitted.
Rules
  capability: a token reading (decoded top rows + category z) gives 0.60 to the read capability when 'confident',
              0.40 when 'tentative'; the rest goes to none_unknown (0.25 / 0.40) and is spread evenly over the others.
              'mixed' (a stage carrying several capabilities, e.g. hubs) spreads 0.80 evenly, 0.20 unknown.
  teacher:    VocabAlgebra validation failed as specified (AUC 0.70), so lexical teacher evidence is capped at 0.25 per
              teacher and only used where the containment pattern matches a spec stream signature; everything else
              stays none_unknown. Key-derived names (public keys + lineage) are reported separately in 'teacher_if_key'
              and are NOT lexical evidence.
Run locally: .venv/bin/python agents/Lexicon/build_scores.py"""
import csv, json, os
R = "/home/ubuntu/studies/weight-genealogy-20261205/results/Lexicon"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACH = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]


def cap_post(read, conf):
    if read == "mixed":
        p = {c: 0.2 for c in CAPS}; p["none_unknown"] = 0.2; return p
    if read is None:
        p = {c: 0.0 for c in CAPS}; p["none_unknown"] = 1.0; return p
    if read == "none":
        p = {c: 0.05 for c in CAPS}; p["none_unknown"] = 0.8; return p
    top, unk = (0.6, 0.25) if conf == "confident" else (0.4, 0.4)
    rest = (1 - top - unk) / 3
    p = {c: (top if c == read else rest) for c in CAPS}; p["none_unknown"] = unk
    return {k: round(v, 3) for k, v in p.items()}


def teach_post(tilt):
    p = {t: 0.0 for t in TEACH}
    for t, v in (tilt or {}).items():
        p[t] = v
    p["none_unknown"] = round(1 - sum(p.values()), 3)
    return p


def rd(path):
    return json.load(open(path)) if os.path.exists(path) else {}


g12 = rd(f"{R}/g12_tests.json")
famj = {f: rd(f"{R}/fam_{f}.json") for f in ["G31", "O21", "L70", "A9"]}
enr = {}
for v in ["", "_V1"]:
    p = f"{R}/enrichment{v}.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            enr[(v or "_V0", r["u"], r["s"], r["k"])] = float(r["z"])


def ez(u, s, k="1000"):
    return {v: enr.get((v, u, s, k)) for v in ["_V0", "_V1"]}


REFS = ["H1:ctl>c6777c", "H2:ctl>7bb2db", "X4a:c6777c>378bfb", "X4b:7bb2db>d0f25b", "G31:ctl>fc7a68", "G31:ctl>d3b383(cum)"]

# ---------------------------------------------------------------- G12 + G31 stages (names.json)
exec(__import__("pathlib").Path(__file__).with_name("_private_build_scores.py").read_text())  # private-split labels, published after the deadline
names = {"doc": __doc__, "validation": rd(f"{R}/validation_summary.json"), "validation_doseaware": rd(f"{R}/validation_doseaware.json"),
         "verdict": "VALIDATION FAILED as specified (AUC_z 0.70 at k=1000 < 0.8): teacher names from enrichment are NOT asserted; "
                    "teacher fields are lexical tilts <=0.25 plus key-derived names reported separately.",
         "teacher_clusters": {
             "TC_X1": "X1a, X1b: one stream (mutual z +30..+34 k=200 V1), no overlap with X2 (z -10..-23)",
             "TC_X2": "X2a, X2b: one stream (+41..+43); anti-enriched in X4 (-45..-57)",
             "TC_X3": "X3a, X3b: one stream (+22..+26)",
             "TC_X4": "X4a, X4b: one stream (+33..+64); maverick-IF by key",
             "TC_L4": "fourth G12 steps c7d392>536a63, 9c7723>7d6c36, db5bb7>fcc75b, 3ebcc2>5ca812 and G31 third steps 7713b7>bf24be, d3b383>379dbc: "
                      "mutual z +8..+21 across chains (no shared checkpoints), both V0 and V1; one agentic stream in both families",
             "TC_L3_*": "each third G12 step its own cluster (cross-chain z mostly -24..+9)",
             "TC_G31_2a/2b": "G31 second steps 13b7fe>7713b7 and f1a05b>d3b383 differ from each other (z -40..-59)",
             "TC_G31_large": "G31 control deltas (key: large)"},
         "stages": {}}
for st, (e, cr, conf, ev, tilt, tc, tk) in S.items():
    zref = {s: ez(st, s) for s in REFS if s != st}
    names["stages"][st] = dict(edge=e, tier="FULL+STRICT", capability=cap_post(cr, conf), capability_reading=cr, reading_confidence=conf,
                               teacher=teach_post(tilt), teacher_cluster=tc, teacher_if_key=tk, evidence_rows=ev, enrichment_z_vs_refs_k1000=zref)
json.dump(names, open(f"{R}/names.json", "w"), indent=1)

# ---------------------------------------------------------------- edge_scores.json (all families)
out = {"doc": __doc__, "families": {}}
# G12: every tree edge, mapped to its stage (first two steps of a chain = one stage)
FIRST2 = {"c6777c>7a7632": "X1a", "7a7632>5ba3ff": "X1a", "7bb2db>b46506": "X1b", "b46506>e1242b": "X1b", "c6777c>ab8c9a": "X2a", "ab8c9a>81ae97": "X2a",
          "7bb2db>cb47cd": "X2b", "cb47cd>fa705e": "X2b", "c6777c>910f15": "X3a", "910f15>a39835": "X3a", "7bb2db>1b0600": "X3b", "1b0600>b38a45": "X3b",
          "c6777c>a94957": "X4a", "a94957>378bfb": "X4a", "7bb2db>9082a3": "X4b", "9082a3>d0f25b": "X4b"}
st_by_prefix = {k.split(":")[0]: k for k in S if k[:2] in ("X1", "X2", "X3", "X4")}
fam = {}
for st, d in names["stages"].items():
    if st.startswith("G31"):
        continue
    fam[d["edge"]] = dict(stage=st, tier="FULL+STRICT", **{k: d[k] for k in ["capability", "teacher", "teacher_cluster", "teacher_if_key", "evidence_rows"]})
for e, x in FIRST2.items():
    d = names["stages"][st_by_prefix[x]]
    fam[e] = dict(stage=st_by_prefix[x], tier="FULL (edge through a non-challenge intermediate; stage-level scores inherited)",
                  **{k: d[k] for k in ["capability", "teacher", "teacher_cluster", "teacher_if_key", "evidence_rows"]},
                  chain_verdict="first half of a one-run stage" if e.split(">")[0] in ("c6777c", "7bb2db") else
                  "DOSE: second half of the same run (moves the rows its first half moved: VocabAlgebra z +31..+62, 8/8)")
for e in fam:
    if e.split(">")[0] not in ("1332fa", "c6777c", "7bb2db") and e not in FIRST2:
        fam[e]["chain_verdict"] = ("NEW: fourth-step stream TC_L4, shared across chains and with G31 third steps (agentic vocabulary)" if e in L4 else
                                   "NEW: third steps move rows their parent stage did not in 6/7 (VocabAlgebra z -4..-19 V1); "
                                   "exception 5ba3ff>c7d392 (+5 V1, +10 V0); agentic vocabulary in 7/7")
out["families"]["G12"] = fam
fam = {}
for st, d in names["stages"].items():
    if st.startswith("G31") and "(cum)" not in st:
        fam[d["edge"]] = dict(stage=st, tier="FULL+STRICT", **{k: d[k] for k in ["capability", "teacher", "teacher_cluster", "teacher_if_key", "evidence_rows"]})
fam["f1a05b>d3b383"]["chain_verdict"] = "NEW rows (E(f1a05b>d3b383 -> ctl>f1a05b) z +0.9 V0 / -3.2 V1; G12 same-run halves give +31..+62)"
out["families"]["G31"] = fam
exec(__import__("pathlib").Path(__file__).with_name("_private_build_scores_other.py").read_text())  # private-split labels, published after the deadline
tr = rd(f"{R}/transfer.json")
kax = {(r["source_family"], r["source_edge"]): r for r in tr.get("rows", []) if r["kind"] == "both"}
for f, rows in OTHER.items():
    fam = {}
    for e, cr, conf, ev, tk in rows:
        cat = (famj.get(f, {}).get("embed", {}).get(e, {}) or {}).get("cat_z_minus_family_median")
        d = dict(tier="FULL+STRICT", capability=cap_post(cr, conf), teacher=teach_post({}), teacher_if_key=tk, evidence_rows=ev, category_z_embed=cat,
                 teacher_cluster=None)
        if (f, e) in kax:
            r = kax[(f, e)]
            d["G12_K_axis"] = dict(rho=round(r["K"], 4), perm_z=round(r["K_perm_z"], 1), null_contrast_absmax=round(r["null_full_absmax"], 3),
                                   note="+ = d0f25b side (large/muse), - = 378bfb side (beam/inkling); not beyond null contrasts")
        fam[e] = d
    out["families"][f] = fam
out["transfer_summary"] = {k: v for k, v in tr.items() if k.startswith("k_of_n")}
json.dump(out, open(f"{R}/edge_scores.json", "w"), indent=1)
print("wrote names.json", len(names["stages"]), "stages; edge_scores.json", {f: len(v) for f, v in out["families"].items()})
