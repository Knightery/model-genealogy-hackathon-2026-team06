"""Print gain = lp2 - lp0 (rows capabilities, columns sources) and z = (mean other gain - teacher gain) / sd(other)."""
import json
import statistics
import sys

CAPS = ("reasoning", "math", "IF", "agentic")
for path in sys.argv[1:]:
    r = json.load(open(path))
    S = r["sources"]
    last = f"lp{r['config']['epochs']}"
    T = [s for s in S if not s.startswith("o_")]
    O = [s for s in S if s.startswith("o_")]
    g = {s: {c: S[s][c][last] - S[s][c]["lp0"] for c in CAPS} for s in S}
    print(f"\n### {r['model']} ({r['family']}): gain = {last} - lp0, nats/token on held-out text; {r.get('seconds_total')} s total\n")
    print("| cap | " + " | ".join(T + O) + " |")
    print("|---" * (len(T + O) + 1) + "|")
    for c in CAPS:
        print(f"| {c} | " + " | ".join(f"{g[s][c]:+.3f}" for s in T + O) + " |")
    print("\nz = (mean other gain - teacher gain) / sd(other gains), n_other = %d\n" % len(O))
    print("| cap | " + " | ".join(T) + " | other mean | other sd |")
    print("|---" * (len(T) + 3) + "|")
    hits = []
    for c in CAPS:
        og = [g[s][c] for s in O]
        m, sd = statistics.mean(og), statistics.stdev(og)
        z = {t: (m - g[t][c]) / sd for t in T}
        hits += [f"{c}/{t} ({z[t]:.1f})" for t in T if z[t] > 2]
        print(f"| {c} | " + " | ".join(f"{z[t]:+.1f}" for t in T) + f" | {m:+.3f} | {sd:.3f} |")
    print("\nlp0 (before training):\n")
    print("| cap | " + " | ".join(T + O) + " |")
    print("|---" * (len(T + O) + 1) + "|")
    for c in CAPS:
        print(f"| {c} | " + " | ".join(f"{S[s][c]['lp0']:.3f}" for s in T + O) + " |")
    print(f"\ncells with z > 2: {', '.join(hits) if hits else 'none'}")
