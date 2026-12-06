"""DriftDiffusion common loader: per-family Gram of deltas from the root, tensor metadata, bands.

Convention (one for everything in this lane): for a tensor set S (a "band"),
  <e,f>_S = mean_{t in S} <e,f>_t / ||W_root||_t^2     (equal weight per tensor, relative units)
so r2(e) = <e,e>_S is the mean relative squared step and cos = <e,f>/sqrt(<e,e><f,f>).
"""
import json, re
import numpy as np

P = "/home/ubuntu/studies/weight-genealogy-20261205"
PUBLIC = {"378bfb", "d0f25b", "d3b383", "fc7a68", "fe289b", "397bf0", "5ea7dc", "1332fa", "f1321c"}
FIRST_SAVE = {"5ba3ff": "7a7632", "81ae97": "ab8c9a", "a39835": "910f15", "378bfb": "a94957",
              "e1242b": "b46506", "fa705e": "cb47cd", "b38a45": "1b0600", "d0f25b": "9082a3"}
ROOTNAME = {"G12": "1332fa", "G31": "f1321c", "O21": "gpt-oss-20b", "L70": "Llama-3.1-70B-Instruct", "A9": "de732c"}


class Fam:
    def __init__(self, fam):
        self.fam = fam
        if fam == "G12":
            z = np.load(f"{P}/results/Superpose/g12_gram.npz")
            self.names = [str(n) for n in z["tensors"]]
            self.G = z["gram"]            # already deltas from control (index 0)
            self.NE = z["nchanged"]
            self.numel = z["n_elem"].astype(float)
            self.base2 = z["norm2"][:, 0]
            self.idx = {str(c)[:6]: i for i, c in enumerate(z["ckpts"])}
        else:
            f = f"{P}/results/Trees/gram_{fam}{'' if fam == 'G31' else '_root'}.npz"
            z = np.load(f)
            G = z["G"].copy(); ref = int(z["ref"])
            self.base2 = G[:, ref, ref].copy()
            G[:, ref, :] = 0; G[:, :, ref] = 0   # root row = zero delta
            self.G = G; self.NE = z["NE"]; self.numel = z["numel"].astype(float)
            self.names = [str(n) for n in z["names"]]
            self.idx = {}
            for i, o in enumerate(z["order"]):
                o = str(o)
                self.idx[ROOTNAME[fam] if (o.startswith("pub:") or i == ref) else o[:6]] = i
            if fam == "A9":
                self.idx["de732c"] = ref  # de732c is bit-identical to the public release
        self.layer = np.array([int(m.group(1)) if (m := re.search(r"layers\.(\d+)\.", n)) else -1 for n in self.names])
        self.nlayer = self.layer.max() + 1
        # 2-D weight matrices inside layers (no embeddings / lm_head / norms / biases / scalars)
        self.is2d = np.array([(self.layer[i] >= 0) and (self.numel[i] >= 1e5) and ("norm" not in n) and ("bias" not in n)
                              for i, n in enumerate(self.names)]) & (self.base2 > 0)
        self.depth = self.layer / max(self.nlayer, 1)

    def band(self, name):
        d = self.depth
        if name == "all":
            m = np.ones_like(d, bool)
        elif name == "lower":
            m = d < 0.5
        elif name == "upper":
            m = d >= 0.5
        elif name.startswith("q"):
            k = int(name[1]); m = (d >= k / 4) & (d < (k + 1) / 4)
        elif name.startswith("o"):   # octile
            k = int(name[1]); m = (d >= k / 8) & (d < (k + 1) / 8)
        else:
            raise KeyError(name)
        return m & self.is2d

    def ip(self, e, f, band="all"):
        """<b-a, d-c> in band; e=(a,b), f=(c,d) by 6-hex names."""
        a, b = (self.idx[x] for x in e); c, d = (self.idx[x] for x in f)
        S = self.band(band) if isinstance(band, str) else band
        G = self.G[S]
        v = (G[:, b, d] - G[:, b, c] - G[:, a, d] + G[:, a, c]) / self.base2[S]
        return float(v.mean())

    def ip_t(self, e, f):
        a, b = (self.idx[x] for x in e); c, d = (self.idx[x] for x in f)
        G = self.G
        return (G[:, b, d] - G[:, b, c] - G[:, a, d] + G[:, a, c]) / np.where(self.base2 > 0, self.base2, 1)

    def r2(self, e, band="all"):
        return self.ip(e, e, band)

    def cos(self, e, f, band="all"):
        return self.ip(e, f, band) / np.sqrt(self.ip(e, e, band) * self.ip(f, f, band))

    def flip(self, e, band="all"):
        a, b = (self.idx[x] for x in e)
        S = self.band(band) if isinstance(band, str) else band
        return float(self.NE[S, a, b].sum() / self.numel[S].sum())


def stages():
    return json.load(open(f"{P}/results/Main/stages_best.json"))

BANDS = ["all", "lower", "upper", "q0", "q1", "q2", "q3"]
