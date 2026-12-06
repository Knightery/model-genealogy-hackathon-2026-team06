"""Second pass only: convert frozen ratios to conditional token-equivalents.

L70 reasoning and O21 agentic, both public-key cells of the first keyed endpoint,
are the anchors (which edge wrote each cell assumes the stated chain decode).
A9 has no public key; use 200M only in a clearly marked inferred-anchor scenario.
Cell totals are not measurements of batch occupancy. All row intervals condition
on the chosen family scale; all total intervals pair-bootstrap the anchor as well.
"""
import csv,json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from ratios import P,R,FAMILIES,refs

ANCHORS={'L70':(2,'beam','reasoning'),'O21':(2,'large','agentic'),'A9':(0,None,None)}


def binrows(k):
    n=np.floor(k+.5)
    return [int(z.sum()) for z in (n==0,n==1,n==2,(n>=3)&(n<=10),n>10)]


def main():
    r=json.loads((R/'ratios.json').read_text()); seeds=np.load(R/'bootstrap.npz'); ds=json.loads((R/'diagnostics.json').read_text())['edges']; rows=[]; hist={}; lex={}; public={}
    metadata={'units':'Per-row arrays are conditional token-equivalents, not identifiable occurrence counts. sigma2 and its row interval are in squared weight units. Arrays indexed by original vocabulary ID, including unused/padded IDs.',
        'row_interval':'95% independent-coordinate Chernoff interval, conditional on phase, Gaussian update law and fixed anchor scale. Aggregate ratios have paired row bootstrap intervals instead.',
        'bins':['rounds to 0','rounds to 1','rounds to 2','rounds to 3-10','rounds above 10'],
        'calibration':'single scale per family; A9 is an inferred scenario only. Unlisted is not zero. Public endpoint totals below include only cells listed in the public key, not any unlisted text.'}
    for family in FAMILIES:
        ff=r['families'][family]; stage=refs(family); a,teacher,cap=ANCHORS[family]; child=ff['child'][a]; public_keys={k.name[:6]:json.loads(k.read_text()) for k in (P/'data/keys').glob('*.json')}; key=public_keys.get(child)
        anchor_m=key['token_ground_truth'][cap][teacher] if key else stage[a][1]; source='public_key_cell; stage mapping from chain' if key else 'inferred_200M_scenario; no A9 public key'
        unit=anchor_m*1.e6/ff['effective_events_s1'][a]; rep=seeds[family]; reps=anchor_m*rep/rep[:,[a]]; interval=np.quantile(reps,[.025,.975],axis=0).T
        estimates=np.asarray(ff['effective_events_s1'])*unit/1e6; hist[family+'_token_equivalents_per_sigma2']=np.float64(unit)
        if family=='O21': tok=Tokenizer.from_file(str(P/'data/tokenizer_o21.json')); pairk=[]
        for i,((v,t),cid) in enumerate(zip(stage,ff['child'])):
            d=next(e for e in ds if e['child']==cid); prefix=family+'_'+cid+'_'
            with np.load(R/(family+'_'+cid+'.npz')) as f:
                k=f['energy'].astype(float)*unit; hist[prefix+'sigma2']=f['energy']; hist[prefix+'sigma2_lo95']=f['lo']; hist[prefix+'sigma2_hi95']=f['hi']; hist[prefix+'nch']=f['nch']
                hist[prefix+'conditional_k']=k.astype(np.float32); hist[prefix+'conditional_occurrence_bins']=np.asarray(binrows(k)); hist[prefix+'conditional_bins_half_scale']=np.asarray(binrows(k*.5)); hist[prefix+'conditional_bins_double_scale']=np.asarray(binrows(k*2));
            known=cid in public_keys; cum=None; err=None; cumci=None
            if known:
                cum=sum(sum(x.values()) for x in public_keys[cid]['token_ground_truth'].values()); ix=[j for j in range(i+1) if stage[j][1] is not None]; p=float(estimates[ix].sum()); err=p/cum-1; cumci=np.quantile(reps[:,ix].sum(1),[.025,.975]).tolist()
                public[cid]=dict(family=family,listed_key_Mtok=cum,predicted_listed_Mtok=p,ci95=cumci,relative_error=err,uses_one_anchor_cell=True)
            rows.append(dict(family=family,parent=v['parent'],child=cid,stream='+'.join(':'.join(z[:2]) for z in v['streams']),phase=d['phase'],rows=d['V'],columns=d['D'],detected_rows=d['active_rows'],
                 effective_events_at_s1=ff['effective_events_s1'][i],events_lo95_at_s1=ff['total_ci95'][i][0],events_hi95_at_s1=ff['total_ci95'][i][1],
                 event_unit='sigma2; divide by unknown s^2 for occupied-step estimate',anchor_child=child,anchor_source=source,calibration_Mtok=anchor_m,token_equivalents_per_sigma2=unit,
                 estimated_Mtok=estimates[i],estimated_Mtok_lo95=interval[i][0],estimated_Mtok_hi95=interval[i][1],reference_increment_Mtok=t,
                 reference_status=('unlisted; dose unknown' if t is None else ('public endpoint cell; edge assignment from chain' if known else 'inferred stage reference')),
                 child_split='public' if known else 'private',relative_error_vs_stage_reference=(estimates[i]/t-1 if t else None),is_calibration_edge=i==a,
                 key_listed_cumulative_Mtok=cum,estimated_listed_cumulative_Mtok=(p if known else None),listed_cumulative_relative_error=err))
            if family=='O21' and i in (0,1):
                ids=np.argsort(-k,kind='stable')[:30]; pairk.append(k)
                lex[cid]={'top30':[dict(token_id=int(j),text=tok.decode([int(j)],skip_special_tokens=False),conditional_k=float(k[j])) for j in ids],
                    'bins_0_1_2_3to10_more':binrows(k),'bins_half_scale':binrows(k*.5),'bins_double_scale':binrows(k*2)}
        if family=='O21':
            lex['contrast']={}
            for token in (' Ergo','frac','boxed','lemma','triangle','Please',' should',' safety'):
                ix=tok.encode(token,add_special_tokens=False).ids
                if len(ix)!=1: continue
                j=ix[0]; lex['contrast'][token]=dict(id=j,math_IF_rank=[int((k>k[j]).sum()+1) for k in pairk],math_IF_conditional_k=[float(k[j]) for k in pairk])
            for i,(k,l) in enumerate((pairk,pairk[::-1])):
                # Top by share difference, so common high-frequency rows may cancel.
                excess=k/k.sum()-l/l.sum(); ids=np.argsort(-excess,kind='stable')[:25]
                lex[ff['child'][i]]['top25_by_share_excess']=[(int(j),tok.decode([int(j)],skip_special_tokens=False),float(excess[j])) for j in ids]
    hist['metadata']=json.dumps(metadata); np.savez_compressed(R/'histograms.npz',**hist)
    with (R/'per_stage.csv').open('w') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (R/'calibration.json').write_text(json.dumps({'metadata':metadata,'public_endpoints':public,'O21_vocabulary':lex},indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
