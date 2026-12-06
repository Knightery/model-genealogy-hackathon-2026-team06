"""Public, no submission: make a complete key WITHOUT supplying the margins; contrast with the evaluation-only oracle. Fixed, no tuning."""
import itertools,json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];O=P/'results/PromptSwap';S=('378bfb','d0f25b','5ea7dc','397bf0','fe289b','1332fa','f1321c','fc7a68','d3b383')
def mat(rec,cs,ts):return np.array([[rec.get(c,{}).get(t,0.) for c in cs] for t in ts],dtype=float)
def key(cells):return sorted([list(ij) for ij in cells])
def decode(prob,r):
 active=prob.max(axis=1)>=.5
 nr=np.where(active,np.maximum(1,np.floor(.5+prob.sum(axis=1)).astype(int)),0); col_target=prob[active].sum(axis=0)
 best=None
 for pat in itertools.product(*(tuple(itertools.combinations(range(4),v)) for v in nr)):
  cells={(i,c) for i,row in enumerate(pat) for c in row};marg=np.zeros(4)
  for _,c in cells:marg[c]+=1
  # First minimise column-count error (nearest feasible integer totals), then maximise raw-panel readout.
  cost=(float(np.square(marg-col_target).sum()),-sum(float(r[i,c]) for i,c in cells));
  if best is None or cost<best[0]:best=(cost,cells)
 return best[1]
def main():
 raw=json.load(open(P/'results/FableUnmask/cells_v0.json')); cs=raw['_meta']['rows'];ts=raw['_meta']['cols']; candidates=json.load(open(P/'results/GLMPOC/official/iso_entry_FINAL_candidate.json'))
 votes={}
 for s in S:
  p=mat(next(v for k,v in candidates.items() if k.startswith('henryac/'+s)),cs,ts);r=np.array(raw[s]['resid']).T; votes[s]={'independent':key({tuple(map(int,ij)) for ij in np.argwhere(p>=.5)}),'inferred_counts':key(decode(p,r))}
 (O/'deployable_public_votes.json').write_text(json.dumps(votes,indent=1)+'\n')
 out={}
 for s in S:
  tr=mat(json.load(open(next((P/'data/keys').glob(s+'*.json'))))['ground_truth'],cs,ts)>0; real={tuple(map(int,ij)) for ij in np.argwhere(tr)};z={k:set(map(tuple,v)) for k,v in votes[s].items()};v={k:{'hamming':len(real^ss),'exact':real==ss,'counts_correct':all(sum(t==i for t,c in ss)==tr[i].sum() for i in range(len(ts))) and all(sum(c==j for t,c in ss)==tr[:,j].sum() for j in range(4))} for k,ss in z.items()};print(s,v);out[s]=v
 (O/'deployable_public_results.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__': main()
