import sys; sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
F = {f: Fam(f) for f in ["G12", "G31", "O21", "L70", "A9"]}
for f, X in F.items():
    print(f, "tensors", len(X.names), "2d", X.is2d.sum(), "layers", X.nlayer, sorted(X.idx)[:40])
st = stages()
print("\nstage table: fam parent>child | r2(all) lower upper | flip all | sqrt r2 e-3")
for s in st:
    X = F[s["family"]]; e = (s["parent"], s["child"])
    tok = sum(x[2] for x in s["streams"]) if s["streams"][0][2] is not None else None
    print(f"{s['family']} {e[0][:6]}>{e[1][:6]} tok={tok} r2={X.r2(e):.3e} lo={X.r2(e,'lower'):.3e} up={X.r2(e,'upper'):.3e} "
          f"flip={X.flip(e):.3f} rms={1e3*np.sqrt(X.r2(e)):.3f} | {s['run']} {s['streams'][0][:2]}")
X = F["G31"]; r = "f1321c"
for b in BANDS:
    a = [X.r2((r, c), b) for c in ["fc7a68", "13b7fe", "f1a05b"]]
    print("G31", b, "ratios", a[1] / a[0], a[2] / a[0], "cos", X.cos((r, "fc7a68"), (r, "13b7fe"), b),
          X.cos((r, "fc7a68"), (r, "f1a05b"), b), X.cos((r, "13b7fe"), (r, "f1a05b"), b))
X = F["A9"]; r = "de732c"; ch = ["9bce30", "7bfc48", "627607"]
for b in BANDS:
    a = [X.r2((r, c), b) for c in ch]
    inc = [X.r2((r, ch[0]), b), X.r2((ch[0], ch[1]), b), X.r2((ch[1], ch[2]), b)]
    print("A9", b, "cum ratios", a[1] / a[0], a[2] / a[0], "inc", inc[1] / inc[0], inc[2] / inc[0],
          "cos12", X.cos((r, ch[0]), (ch[0], ch[1]), b), "cos23", X.cos((ch[0], ch[1]), (ch[1], ch[2]), b), "cos13", X.cos((r, ch[0]), (ch[1], ch[2]), b),
          "flips", [round(X.flip(e, b), 3) for e in [(r, ch[0]), (ch[0], ch[1]), (ch[1], ch[2]), (r, ch[1]), (r, ch[2])]])
