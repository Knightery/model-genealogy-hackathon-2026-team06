"""Shared helpers for the Lexicon slice: vocab decoding (id -> string lookup only), token categories,
fingerprint loading and normalisation."""
import json, os, re
import numpy as np

R = "/home/team06/wg/results/Lexicon"
if not os.path.isdir(R):
    R = "/home/ubuntu/studies/weight-genealogy-20261205/results/Lexicon"
VOCAB_FAM = {"G12": "G12", "G31": "G31", "O21": "O21", "A9": "A9", "L70": "L70"}


def _b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U2B = _b2u()
_HEX = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

_vcache = {}


def vocab(fam):
    """(tokens, text, special_mask): text = decoded byte string as str (errors replaced); special tokens kept verbatim."""
    if fam in _vcache:
        return _vcache[fam]
    v = json.load(open(f"{R}/vocab_{VOCAB_FAM[fam]}.json"))
    toks = v["tokens"]
    spec = np.zeros(len(toks), bool)
    spec[v["special"]] = True
    sp = fam in ("G12", "G31")
    text = []
    for i, t in enumerate(toks):
        if t is None:
            text.append(""); continue
        if spec[i]:
            text.append(t); continue
        if sp:
            m = _HEX.match(t)
            text.append(bytes([int(m.group(1), 16)]).decode("latin-1") if m else t.replace("▁", " "))
        else:
            try:
                text.append(bytes(U2B[c] for c in t).decode("utf-8", errors="replace"))
            except KeyError:
                text.append(t)
    _vcache[fam] = (toks, text, spec)
    return _vcache[fam]


# ---------------------------------------------------------------- categories (string rules only)
DISCOURSE = {"wait", "hmm", "alternatively", "actually", "okay", "ok", "so", "but", "let", "maybe", "perhaps",
             "therefore", "thus", "hence", "check", "verify", "again", "now", "first", "next", "then", "however",
             "recall", "suppose", "consider", "compute", "since", "because", "oh", "right", "yes", "no", "hold",
             "double", "confirm", "think", "need", "means", "note", "well", "also", "ah", "indeed", "seems"}
MATHW = {"equation", "solve", "integer", "prime", "divisible", "modulo", "mod", "theorem", "lemma", "sqrt", "frac",
         "boxed", "cdot", "times", "sum", "pi", "cos", "sin", "tan", "log", "ln", "infty", "geq", "leq", "le", "ge",
         "neq", "triangle", "angle", "polynomial", "roots", "derivative", "integral", "probability", "digits",
         "remainder", "factor", "multiply", "subtract", "denominator", "numerator", "equals", "quad", "left", "right",
         "begin", "end", "align", "mathbb", "binom", "dfrac", "tfrac", "ldots", "cdots", "implies", "vec", "hat"}
JSONW = {"function", "arguments", "tool", "tools", "json", "api", "name", "type", "parameters", "properties",
         "required", "description", "string", "object", "array", "null", "true", "false", "call", "query", "id",
         "result", "status", "response", "args", "params", "schema", "enum", "items", "url", "error"}
IFW = {"bullet", "paragraph", "paragraphs", "words", "word", "format", "lowercase", "uppercase", "capital",
       "title", "highlighted", "highlight", "sections", "section", "placeholder", "postscript", "ps", "keywords",
       "sentence", "sentences", "letter", "letters", "markdown", "quotation", "comma", "commas", "exactly",
       "least", "most", "end", "answer", "response", "language", "constraint", "instructions"}


def categorize(fam):
    """dict name -> bool mask over the vocab."""
    toks, text, spec = vocab(fam)
    V = len(text)
    cat = {k: np.zeros(V, bool) for k in ["special", "math", "json_tool", "code", "if_format", "discourse",
                                          "digits", "cjk", "nonlatin", "whitespace", "latex"]}
    for i, s in enumerate(text):
        if spec[i]:
            cat["special"][i] = True
            continue
        w = s.strip().lower()
        if s and s.strip() == "":
            cat["whitespace"][i] = True
        if w.isdigit():
            cat["digits"][i] = True; cat["math"][i] = True
        if w.startswith("\\") and w[1:].isalpha():
            cat["latex"][i] = True; cat["math"][i] = True
        if w in MATHW or (w and all(c in "=+-*/^_{}()<>|!%" for c in w) and any(c in "=+^_*/" for c in w)):
            cat["math"][i] = True
        if w in JSONW or any(p in s for p in ('{"', '":', '"}', '",', '[{', '}]', '": ', "</", "/>")):
            cat["json_tool"][i] = True
        if w in {"def", "return", "import", "self", "class", "print", "elif", "lambda", "const", "var", "int",
                 "void", "public", "static", "async", "await", "nullptr"} or any(p in s for p in ("();", "):", "){", "=>", "::", "->", "__")):
            cat["code"][i] = True
        if w in IFW or w in {"**", "##", "###", "####", "*", "-", "•", "---", "|", "1.", "2.", "3."} or s.startswith("\n"):
            cat["if_format"][i] = True
        if w in DISCOURSE:
            cat["discourse"][i] = True
        if any("\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff" or "\uac00" <= c <= "\ud7af" for c in s):
            cat["cjk"][i] = True
        elif any(ord(c) > 0x24F and c != "\ufffd" for c in s):
            cat["nonlatin"][i] = True
    return cat


def canon(fam):
    """canonical string key per token id for cross-family matching (decoded text; specials prefixed)."""
    toks, text, spec = vocab(fam)
    return [("§" + t) if spec[i] else text[i] for i, t in enumerate(toks)]


def token_map(fa, fb):
    """index arrays (ia, ib) of tokens with identical canonical strings, non-special, non-empty, unique in both."""
    ca, cb = canon(fa), canon(fb)
    da, db = {}, {}
    for i, s in enumerate(ca):
        if s and not s.startswith("§") and "\ufffd" not in s:
            da.setdefault(s, []).append(i)
    for i, s in enumerate(cb):
        if s and not s.startswith("§") and "\ufffd" not in s:
            db.setdefault(s, []).append(i)
    keys = [s for s in da if s in db and len(da[s]) == 1 and len(db[s]) == 1]
    return np.array([da[s][0] for s in keys]), np.array([db[s][0] for s in keys]), keys


def load_fp(fam, kind="embed"):
    return np.load(f"{R}/fp_{fam}_{kind}.npz")


def show(fam, ids, vals=None, n=25):
    toks, text, spec = vocab(fam)
    out = []
    for j, i in enumerate(ids[:n]):
        s = repr(text[i])[1:-1] if i < len(text) else f"<row{i}>"
        out.append(s if vals is None else f"{s}({vals[j]:.2g})")
    return " ".join(out)


def binpct(x, cond, nb=50):
    """percentile of x within quantile bins of cond (removes the row-norm / ULP-size effect). ties -> average."""
    from scipy.stats import rankdata
    edges = np.quantile(cond, np.linspace(0, 1, nb + 1)[1:-1])
    b = np.searchsorted(edges, cond)
    out = np.empty(len(x), np.float32)
    for j in range(nb):
        m = b == j
        if m.any():
            out[m] = (rankdata(x[m]) - 0.5) / m.sum()
    return out


def fpvec(fp, key, stat=0, nb=50):
    """fingerprint of edge `key` = within-rownorm-bin percentile of row statistic (0 l2, 1 nchg, 3 ulp)."""
    a = key.split(">")[0]
    x = fp[key][stat]
    return binpct(x, fp[f"norm_{a}"][:len(x)], nb)


def spear(a, b, idx=None):
    from scipy.stats import rankdata
    if idx is not None:
        a, b = a[idx], b[idx]
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])
