import itertools, sys, os
sys.path.insert(0, os.path.expanduser("~/studies/weight-genealogy-20261205/agents/Main"))
from scenarios import world, score, CAPS
OBS = 97.22137704784076
grid = {"x2": [("reasoning", "ergo", 100), ("math", "ergo", 100), ("reasoning", "ergo", 96.227)],
        "x3": [(c, t, 100) for c in ("reasoning", "math", "agentic", "IF") for t in ("maverick", "large3")],
        "x1": [("IF", "ergo", 96.227), ("IF", "ergo", 100), ("IF", "ergo", 50)],
        "f1a05b_agentic": [True, False], "g31_mid": [50, 100, 250],
        "a9_doses": [(50, 100, 250, 250), (50, 100, 250, 300), (100, 100, 100, 100), (100, 250, 250, 250), (50, 50, 100, 100), (50, 100, 100, 100), (50, 250, 250, 250)],
        "a9": [("large", tuple(CAPS)), ("large", ("reasoning", "math", "IF")), ("large", ("math", "IF", "agentic"))]}
keys = list(grid); res = []
for combo in itertools.product(*[grid[k] for k in keys]):
    kw = dict(zip(keys, combo)); res.append((abs(score(world(**kw)) - OBS), score(world(**kw)), kw))
res.sort(key=lambda r: r[0])
print("worlds tested:", len(res), " observed %.10f" % OBS)
for d, s, kw in res[:12]:
    print(f"  |diff| {d:.2e}  score {s:.10f}  x1={kw['x1'][1]}@{kw['x1'][2]} x2={kw['x2'][0]}@{kw['x2'][2]} x3={kw['x3'][1]}-{kw['x3'][0]} f1a05b_ag={kw['f1a05b_agentic']} g31mid={kw['g31_mid']} a9={kw['a9'][0]}x{len(kw['a9'][1])} doses={kw['a9_doses']}")
print("count within 1e-6:", sum(d < 1e-6 for d, _, _ in res), " within 1e-3:", sum(d < 1e-3 for d, _, _ in res), " within 1e-2:", sum(d < 1e-2 for d, _, _ in res))
