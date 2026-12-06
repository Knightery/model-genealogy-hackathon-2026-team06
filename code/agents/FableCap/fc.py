import json, glob, os, sys, numpy as np, pandas as pd
P='/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, P+'/agents/GLMPOC'); sys.path.insert(0, P+'/agents/Scorer')
CAPS=("reasoning","math","IF","agentic")
TEACH=("large","beam","inkling","muse","ergo","maverick","large3","nemotron")
def load_keys():
    keys={}
    for f in glob.glob(P+'/data/keys/*.json'):
        sid=os.path.basename(f)[:-5]
        k=json.load(open(f))
        keys[sid[:6]]={(c,t):k['token_ground_truth'][c].get(t,0) for c in CAPS for t in TEACH}
    return keys
def load_fam():
    FAM=json.load(open(P+'/data/families.json')); fam_of={}
    for fam,v in FAM.items():
        if isinstance(v,dict) and 'split' in v:
            for sid,sp in v['split'].items(): fam_of[sid[:6]]=(fam,sp,sid)
    return fam_of
