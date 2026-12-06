"""Read-only prompt-panel sensitivity check. Keeps the two answers to each prompt and all checkpoints paired;
resamples math prompts and reasoning prompts separately. Intervals condition on the trained checkpoints.
"""
import json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[2]/'results/PairStatic'
ORDER=('math:beam','math:large','reasoning:beam','reasoning:large')

def main():
    source=json.loads((R/'public_scale.json').read_text()); blocks=json.loads((R/'design.json').read_text())['blocks']
    rng=np.random.default_rng(412); m=rng.integers(0,20,(10000,20)); q=rng.integers(0,20,(10000,20))
    def boot(diff):
        math=diff[0]-diff[1]; reasoning=diff[3]-diff[2]; return math[m].mean(1)+reasoning[q].mean(1)
    for target,root in [('fe289b','llama_root'),('5ea7dc','oss_root'),('397bf0','oss_root')]:
        delta=np.asarray(source[target]['per_doc'])-source[root]['per_doc']; dist=boot(delta)
        print(target,'delta',source[target]['score']-source[root]['score'],'prompt interval',np.quantile(dist,[.025,.975]))
    samples=[]
    for b in blocks:
        def raw(c):
            z=json.loads((R/b['arms'][c]/'static.json').read_text())['per_doc'];return np.array([z[k] for k in ORDER])
        samples.append(boot(raw('beam_math')-raw('large_math')))
    print('toy mean over pairs: prompt interval',np.quantile(np.mean(samples,axis=0),[.025,.975]))

if __name__=='__main__': main()
