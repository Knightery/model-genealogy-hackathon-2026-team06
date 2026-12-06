"""Shared loaders for the GLM-style proof of concept. Truth is loaded only by score.py / eval code."""
import json, glob, os, sys
P = '/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, f'{P}/agents/Scorer')
TEACHERS = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']
BASE_ALIAS = {'gpt-os': 'gptoss20b', 'Llama-': 'llama31_70b'}   # stage ids of public bases -> sample aliases


def stages():
    """Release history only: (family, parent6, child6). No labels."""
    return [(s['family'], BASE_ALIAS.get(s['parent'][:6], s['parent'][:6]), s['child'][:6])
            for s in json.load(open(f'{P}/results/Main/stages_best.json'))]


def truth_stages():
    out = {}
    for s in json.load(open(f'{P}/results/Main/stages_best.json')):
        out[(BASE_ALIAS.get(s['parent'][:6], s['parent'][:6]), s['child'][:6])] = [(t, c, d) for t, c, d in s['streams']]
    return out


def style():
    """checkpoint6 -> cap -> class -> prob (TF-IDF style classifier on the checkpoint's own samples; no keys)."""
    out = {}
    for f in glob.glob(f'{P}/results/FuncGrad/style_*.json') + glob.glob(f'{P}/results/FwdGain/style_*.json'):
        for s, v in json.load(open(f)).items():
            if 'default' in v:
                out[s] = {c: v['default'][c] for c in CAPS}
    return out
