"""Paired, one-shot offline evaluation. No per-checkpoint or per-family private result is returned.
Only the two files hashed in the freeze may be scored. No network; read the answer key only through the
study's existing isolated evaluator. Exclusive receipt prevents replaying with a different candidate.
"""
import hashlib,json,sys
from pathlib import Path
P=Path(__file__).resolve().parents[2];R=P/'results/AmountGate'
F=json.loads((R/'freeze.json').read_text()); assert json.loads((R/'public.json').read_text())['gate']
old=P/'results/GLMPOC/official/iso_entry_FINAL_candidate.json'; new=P/F['file']
for p,s in ((old,F['baseline_sha']),(new,F['sha256'])): assert hashlib.sha256(p.read_bytes()).hexdigest()==s
public_gate=json.loads((R/'public.json').read_text()); assert public_gate['baseline_sha']==F['baseline_sha']
with (R/'paired_evaluation.json').open('x') as receipt:
    sys.path.insert(0,str(P/'agents/GLMPOC'))
    from score import score
    oldsc=score(json.loads(old.read_text())); newsc=score(json.loads(new.read_text())); fields=('public','private')
    out={'kind':'offline verified-key paired score; not server','baseline_sha256':F['baseline_sha'],'candidate_sha256':F['sha256'],
         'baseline':{k:oldsc[k] for k in fields},'candidate':{k:newsc[k] for k in fields},'delta':{k:newsc[k]-oldsc[k] for k in fields},'n_public':newsc['public_n'],'n_private':newsc['private_n']}
    assert abs(out['candidate']['public']-public_gate['full_fit'])<1e-9
    json.dump(out,receipt,indent=1,allow_nan=False); receipt.write('\n');print(json.dumps(out,indent=1))
