#!/usr/bin/env python3
"""Score the prespecified two public students; load both frozen results before opening either key."""
import json
import statistics
from wdir_public_eval import PUBLIC, ROOT, counts, truth_sets
from wdir_score import TEACHERS, digest, dump


def evaluate(d,truth):
    cells=sorted(s+'|'+c for s,c in truth); by={}
    for method,tables in d['scores'].items():
        by[method]={}
        for o,table in tables.items():
            keyed={}
            for k in cells:
                cap=k.split('|')[-1]
                ctrl=[table[s+'|'+cap]['cos'] for s in d['sources'] if s not in TEACHERS]
                if len(ctrl)!=5: raise ValueError('requires five matched outside controls')
                keyed[k]={**table[k], 'outside_cos_summary': {'n':5,'min':min(ctrl),'max':max(ctrl),'mean':statistics.mean(ctrl),'sd':statistics.stdev(ctrl)}}
            # Predeclared: positive unique winner above all outsiders, positive alignment and
            # positive matched margin significant under BOTH cluster sensitivities.
            calls={k for k,r in table.items() if r['rank8'] is not None and r['cos']>0 and r['rank13']==1 and r['above_five_outside']
                   and all(r[b][m]<=.05 for b in ('layer','expert') for m in ('p_maxT_cos_positive','p_maxT_listed_minus_best5'))}
            by[method][o]={'keyed':keyed,'within_cap':counts(keyed.values()),'calls':sorted(calls),'true_calls':sorted(calls & set(cells)),
                           'false_calls':sorted(calls-set(cells))}
    return {'words':d['words'],'iid_benchmark':d['iid_isotropic_cos_sd_benchmark'],'by_method':by,'paired_coverage':d['paired_coverage']}


def report(out):
    ep=out['endpoints']; order=list(PUBLIC)
    def keys(sid): return sorted(ep[sid]['by_method']['sign']['student']['keyed'])
    # Column labels are derived from the post-freeze public keys, never written into the scorer.
    cells=keys(order[0]); common=all(keys(sid)==cells for sid in order)
    cols=[k.replace('|',' / ') for k in cells] if common else ['keyed cell '+str(i+1) for i in range(max(len(keys(sid)) for sid in order))]
    lines=['# Upper-expert gradient comparison (public only)','',
           'Primary direction: negative sign of the four-prompt mean NLL gradient. Each entry gives **student / restored** cosine and within-cap rank of 13. The plus-side test is fixed; negative alignments do not count as descent hits.', '',
           '| Endpoint | '+' | '.join(cols)+' |','|---|'+'---|'*len(cols)]
    for sid in order:
        b=ep[sid]['by_method']['sign']; fields=[]
        for k in keys(sid):
            vals=[b[o]['keyed'][k] for o in ('student','restored')]
            fields.append(('' if common else k.replace('|',' / ')+': ')+' / '.join(f"{r['cos']:+.5g} (#{r['rank13']})" for r in vals))
        lines.append('| '+sid+' | '+' | '.join(fields)+' |')
    lines.extend(['','**Empirical null: five outside sources on exactly the same capability, targets matched in length.** The entries below are ranges, not confidence intervals.','',
                  '| Endpoint / origin | '+' | '.join(cols)+' |','|---|'+'---|'*len(cols)])
    for sid in order:
        for o in ('student','restored'):
            rows=ep[sid]['by_method']['sign'][o]['keyed']; fields=[]
            for k in keys(sid):
                z=rows[k]['outside_cos_summary']; fields.append(f"[{z['min']:+.5g}, {z['max']:+.5g}] (sd {z['sd']:.2g})")
            lines.append('| '+sid+' / '+o+' | '+' | '.join(fields)+' |')
    lines.append('')
    for sid in order:
        for o in ('student','restored'):
            v=ep[sid]['by_method']['sign'][o]; r=list(v['keyed'].values()); h=v['within_cap']
            sd=[row[b]['null_cos_sd'] for row in r for b in ('layer','expert')]
            lines.append(f"- {sid} {o}: keyed top-1/top-3 {h['top1_rank13']}/{h['n_keyed']}, {h['top3_rank13']}/{h['n_keyed']}; above all five outside {sum(x['above_five_outside'] for x in r)}/{len(r)}; passed both cluster and outside tests {len(v['true_calls'])}/{len(r)}, {len(v['false_calls'])} false calls. Keyed cluster-null cosine SD range {min(sd):.3g}–{max(sd):.3g}.")
            paired=[x['paired_layer20_down'] for x in r]; diff=[x['full_minus_mask_cos'] for x in paired]
            lines.append(f"  Same layer-20 down projection, original mask → all coordinates: keyed cos changes {min(diff):+.3g} to {max(diff):+.3g}; within-cap rank unchanged for {sum(x['mask_rank13']==x['full_rank13'] for x in paired)}/{len(paired)}. These are nested measurements, not independent replicates.")
    lines+=['',f"IID isotropic benchmark only: {ep[order[0]]['iid_benchmark']:.3g} for {ep[order[0]]['words']:,} coordinates. The blockwise SDs, delete-one ranges, and max-statistic tests in the companion JSON address weight dependence; they do not quantify prompt sampling error."]
    return '\n'.join(lines)+'\n'


def main():
    directory=ROOT/'results/ThinkWeight'; frozen={}; sha={}
    for sid in PUBLIC:
        path=directory/f'wpower_{sid}.json'; sha[sid]=digest(path); d=json.loads(path.read_text())
        if d['student']!=sid or d['primary']!='sign' or sha[sid]!=digest(path): raise ValueError('invalid frozen source')
        for meth in ('sign','raw','adam'):
            for origin in ('student','restored'):
                if set(d['scores'][meth][origin])!={s+'|'+c for s in d['sources'] for c in d['caps']}: raise ValueError('incomplete frozen panel')
        frozen[sid]=d
    out={'score_sha256':sha,'endpoints':{}}
    for sid,filename in PUBLIC.items():
        t=truth_sets(json.loads((ROOT/'data/keys'/filename).read_text())['ground_truth'])
        out['endpoints'][sid]=evaluate(frozen[sid],t)
    dump(directory/'wpower_public_eval.json',out); text=report(out)
    (directory/'wpower_public.md').write_text(text); print(text,end='')


if __name__=='__main__':main()
