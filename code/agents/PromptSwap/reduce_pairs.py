"""Evaluate a locked assay on public keys only. Do not read other features or private keys."""
import collections, gzip, json, statistics
from pathlib import Path
P=Path(__file__).resolve().parents[2]; O=P/'results/PromptSwap'
CAPS=('reasoning','math','IF','agentic'); SIDS=('378bfb','d0f25b','5ea7dc','397bf0','1332fa')
TEACHERS=('beam','ergo','inkling','large','large3','maverick','muse','nemotron')

def readraw(s):
    a={}
    # The corpus records a common display class, 'other'; keep each original author as an independent control.
    other=collections.defaultdict(collections.deque)
    with open(P/'results/GLMPOC/corpus_extra_other.jsonl') as f:
        for line in f:
            row=json.loads(line); txt=((row.get('reasoning') or '').strip() or (row.get('content') or '').strip()).encode()[:160].decode('utf-8',errors='ignore')
            other[row['prompt_id'],txt].append(row['model'])
    with gzip.open(O/(s+'.jsonl.gz'),'rt') as f:
        for l in f:
            r=json.loads(l); source=other[r['prompt'],r['target']].popleft() if r['source']=='other' else r['source']; k=(r['prompt'],source)
            assert k not in a and len(set(r['contexts']))==3 and r['contexts'][0]==r['prompt'];a[k]=r
    return a

def stat(r):
    a,b,c=r['total_lp'];return ((a-(b+c)/2)/r['bytes'],(b-c)/r['bytes'])

def eval_one(s,ref):
    raw=readraw(s); byp=collections.defaultdict(dict);matched_pre=[]; sham_pre=[]
    for k in sorted(ref.keys() & raw.keys()):
        r,v=raw[k],ref[k]; assert r['target']==v['target'] and r['contexts']==v['contexts']
        pr,t=k; x=stat(r);y=stat(v);byp[pr][t]=(r['cap'],x[0]-y[0],x[1]-y[1]);matched_pre.append(x[0]);sham_pre.append(x[1]);
    cell=collections.defaultdict(list)
    for p,q in sorted(byp.items()):
        outside=[v for t,v in q.items() if t.startswith('o_')]
        if len(outside)<3:continue
        nt=statistics.median(v[1] for v in outside); ns=statistics.median(v[2] for v in outside)
        for t in set(q)&set(TEACHERS):
            c,x,y=q[t];cell[t,c].append((p,x-nt,y-ns))
    table={t:{c:[statistics.mean(v[j] for v in cell[t,c]) for j in (1,2)] for c in CAPS} for t in TEACHERS}
    key=json.load(open(next((P/'data/keys').glob(s+'*.json'))))['ground_truth']; singles=[];partial=[]; real_u=[];sham_u=[]
    for t,d in table.items():
        true=[c for c in CAPS if key.get(c,{}).get(t,0)>0]
        if not 0<len(true)<4: continue
        pred=[max(CAPS,key=lambda c:d[c][i]) for i in (0,1)]
        z=dict(source=t,true=true,pred=pred[0],sham=pred[1],real_top=round(d[pred[0]][0],6),true_mean=round(statistics.mean(d[c][0] for c in true),6),sham_abs=round(statistics.mean(abs(d[c][1]) for c in true),6));partial.append(z)
        if len(true)==1: singles.append(z);real_u.append(z['true_mean']);sham_u.append(z['sham_abs'])
    hits=lambda rows,idx:sum(z[idx] in z['true'] for z in rows)
    ret=dict(rows=len(matched_pre),n_by_cell={t:{c:len(cell[t,c]) for c in CAPS} for t in TEACHERS},raw_mean=statistics.mean(matched_pre),sham_raw_mean=statistics.mean(sham_pre),sources=table,primary=singles,all_partial=partial,hits=hits(singles,'pred'),sham_hits=hits(singles,'sham'),n=len(singles),positive_specific=statistics.mean(real_u) if real_u else None,sham_abs=statistics.mean(sham_u) if sham_u else None,untouched_max=max(v[0] for d in table.values() for v in d.values()))
    print(s, json.dumps({k:v for k,v in ret.items() if k not in ('n_by_cell','sources','primary','all_partial')}));print('single:',[(z['source'],z['true'][0],z['pred'],z['sham']) for z in singles]);return ret

def main():
    ref=readraw('Qwen25_7B');out={s:eval_one(s,ref) for s in SIDS};gates={}
    for fam,ss in [('Gemma',SIDS[:2]),('gpt-oss',SIDS[2:4])]:
        n=sum(out[s]['n'] for s in ss); hit=sum(out[s]['hits'] for s in ss);sham=sum(out[s]['sham_hits'] for s in ss);pos=statistics.mean(z['true_mean'] for s in ss for z in out[s]['primary']);sabs=statistics.mean(z['sham_abs'] for s in ss for z in out[s]['primary']);
        gates[fam]=dict(n=n,hits=hit,sham_hits=sham,chance_n=n/4,mean_true=pos,mean_abs_sham=sabs,pass_scores=(hit>n/4 and hit>sham and pos>sabs)); print('GATE',fam,gates[fam]);
    (O/'public_results.json').write_text(json.dumps(dict(protocol='PromptSwap-1',checkpoints=out,families=gates),indent=2)+'\n')
if __name__=='__main__': main()
