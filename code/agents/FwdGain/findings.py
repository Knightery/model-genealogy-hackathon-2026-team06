"""Writes agents/FwdGain/FINDINGS.md from results/FwdGain/lp_*.meta.json, gen_*.json and style_*.json (no answer keys)."""
import glob
import gzip
import json
import os

P = "/home/ubuntu/studies/weight-genealogy-20261205"
R = f"{P}/results/FwdGain"
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
FAM = {"G12": "1332fa c6777c 7bb2db 5ba3ff 81ae97 a39835 378bfb e1242b fa705e b38a45 d0f25b c7d392 536a63 9c7723 7d6c36 038c3e 9870ba db5bb7 fcc75b c65c6a 3ebcc2 5ca812",
       "O21": "gptoss20b 9e85d3 d13727 5ea7dc 397bf0 466465", "A9": "de732c 9bce30 7bfc48 627607 f4d6b9",
       "L70": "llama31_70b 9a2b75 fb32c4 fe289b", "G31": "f1321c fc7a68 13b7fe f1a05b d3b383 379dbc 7713b7 bf24be"}
END = "23:20"  # UTC, last forward job exit
GEN = "397bf0 fc7a68 13b7fe f1a05b d3b383 379dbc 7713b7 bf24be".split()
STATIC = open(f"{P}/agents/FwdGain/findings_static.md").read()


def meta(m):
    f = f"{R}/lp_{m}.meta.json"
    return json.load(open(f)) if os.path.exists(f) else None


def lines(m):
    with gzip.open(f"{R}/lp_{m}.jsonl.gz", "rt") as f:
        return sum(1 for _ in f)


out = []
tot_done = tot = 0
summary = ["| family | checkpoints scored | lines per file (c / flat / rc) | seconds per checkpoint (median, load + score) | batch check: largest per-token difference, batched vs alone (median over checkpoints) |",
           "| --- | --- | --- | --- | --- |"]
tables = []
secs_all = 0.0
for fam, ids in FAM.items():
    ids = ids.split()
    ms = [(m, meta(m)) for m in ids]
    done = [(m, j) for m, j in ms if j]
    tot_done += len(done)
    tot += len(ids)
    if done:
        bv = done[0][1]["by_variant"]
        sec = sorted(j["seconds"] for _, j in done)
        chk = sorted(j["batch_check_max_abs_diff"] for _, j in done)
        secs_all += sum(sec)
        summary.append(f"| {fam} | {len(done)} of {len(ids)} | {done[0][1]['rows']} ({bv['c']} / {bv['flat']} / {bv['rc']}) | {sec[len(sec) // 2]:.0f} | {chk[len(chk) // 2]:.2f} nats |")
    else:
        summary.append(f"| {fam} | 0 of {len(ids)} | not run | | |")
    t = [f"\n**{fam}**: mean log-prob per target token (nats), variant `flat`, by teacher whose text is scored\n",
         "| checkpoint | seconds | lines written (c / flat / rc) | " + " | ".join(T) + " | batch check |",
         "| --- | --- | --- | " + " | ".join("---" for _ in T) + " | --- |"]
    for m, j in ms:
        if not j:
            t.append(f"| {m} | not run | | " + " | ".join("" for _ in T) + " | |")
            continue
        n = lines(m)
        assert n == j["rows"], (m, n, j["rows"])
        bv = j["by_variant"]
        t.append(f"| {m} | {j['seconds']:.0f} | {n} ({bv['c']} / {bv['flat']} / {bv['rc']}) | "
                 + " | ".join(f"{j['mean_lp']['flat'][x]:.3f}" for x in T) + f" | {j['batch_check_max_abs_diff']:.2f} |")
    tables.append("\n".join(t))

g = ["| checkpoint | samples | mean new tokens | stopped before the cap | style file | top style, all prompts |", "| --- | --- | --- | --- | --- | --- |"]
styles = {b: (json.load(open(f"{R}/style_{b}.json")) if os.path.exists(f"{R}/style_{b}.json") else {}) for b in ("gptoss20b", "f1321c")}
for m in GEN:
    f = f"{R}/gen_{m}.json"
    if not os.path.exists(f):
        g.append(f"| {m} | not run | | | | |")
        continue
    j = json.load(open(f))
    b = "gptoss20b" if m == "397bf0" else "f1321c"
    s = styles[b].get(m, {}).get("default")
    top = "not run"
    if s:
        a = sorted(s["all"].items(), key=lambda kv: -kv[1])[:3]
        top = ", ".join(f"{k} {100 * v:.0f}%" for k, v in a) + f" (reasons in {100 * s['reasons_in']:.0f}% of samples)"
    g.append(f"| {m} | {len(j)} | {sum(o['n_tok'] for o in j) / len(j):.0f} | {sum(o['stopped'] for o in j)} of {len(j)} | style_{b}.json | {top} |")

doc = STATIC.replace("{{SUMMARY}}", "\n".join(summary)).replace("{{TABLES}}", "\n".join(tables)).replace("{{GEN}}", "\n".join(g))
# placebo texts (lpo_*): one table
po = ["| checkpoint | family | seconds | lines written (c / flat / rc) | mean log-prob per token, `flat` | mean log-prob per token, `c` | batch check |", "| --- | --- | --- | --- | --- | --- | --- |"]
po_done = po_tot = 0
po_sec = 0.0
for fam, ids in FAM.items():
    for m in ids.split():
        if m in ("gptoss20b", "llama31_70b"):
            continue
        po_tot += 1
        f = f"{R}/lpo_{m}.meta.json"
        if not os.path.exists(f):
            po.append(f"| {m} | {fam} | not run | | | | |")
            continue
        j = json.load(open(f))
        with gzip.open(f"{R}/lpo_{m}.jsonl.gz", "rt") as g2:
            n = sum(1 for _ in g2)
        assert n == j["rows"], (m, n)
        po_done += 1
        po_sec += j["seconds"]
        bv = j["by_variant"]
        po.append(f"| {m} | {fam} | {j['seconds']:.0f} | {n} ({bv['c']} / {bv['flat']} / {bv['rc']}) | {j['mean_lp']['flat']['other']:.3f} | {j['mean_lp']['c']['other']:.3f} | {j['batch_check_max_abs_diff']:.2f} |")
doc = doc.replace("{{PLACEBO}}", "\n".join(po)).replace("{{PODONE}}", f"{po_done} of {po_tot}").replace("{{POMIN}}", f"{po_sec / 60:.0f}")
missing = [m for ids in FAM.values() for m in ids.split() if not meta(m)]
doc = doc.replace("{{DONE}}", f"{tot_done} of {tot}").replace("{{GPUMIN}}", f"{secs_all / 60:.0f}")
doc = doc.replace("{{MISSING}}", ("not scored: " + ", ".join(missing)) if missing else "every checkpoint in the list was scored")
doc = doc.replace("{{END}}", END)
open(f"{P}/agents/FwdGain/FINDINGS.md", "w").write(doc)
print(f"wrote FINDINGS.md: lp files {tot_done} of {tot}, scoring {secs_all / 60:.0f} GPU-job minutes")
