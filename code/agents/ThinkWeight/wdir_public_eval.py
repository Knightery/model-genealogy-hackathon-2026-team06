#!/usr/bin/env python3
"""Evaluate the two frozen public O21 score panels only. From study root:
.venv/bin/python agents/ThinkWeight/wdir_public_eval.py
No private files, model fitting, threshold fitting, cross-student features, or score updates.
The scorer can be run without this program and never imports it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from wdir_score import ATOL, CAPS, METRICS, TEACHERS, VIEWS, conservative_rank, digest, dump

ROOT = Path(__file__).resolve().parents[2]
# Exact public filenames; no glob, listing, model -> key lookup, or arbitrary key path argument.
PUBLIC = {'5ea7dc':'5ea7dcfd35dc4b9d82f3d8a801486928.json',
          '397bf0':'397bf05a05d141c2a3460640ebe2f226.json'}


def load_scores(directory, sid):
    path = directory/f'wdir_{sid}.json'
    digest_before = digest(path)
    pooled = json.loads(path.read_text())
    dpath = directory/f'wdir_{sid}_diagnostics.json'
    d = json.loads(dpath.read_text())
    if sid != d['id'] or digest_before != d['scores_sha256'] or digest(path) != digest_before:
        raise ValueError(f'{sid}: score/sidecar mismatch')
    sources,caps = d['sources'],d['caps']
    if len(sources)!=13 or len(set(sources))!=13 or not set(TEACHERS)<=set(sources) or len(caps)!=4 or set(caps)!=set(CAPS):
        raise ValueError(f'{sid}: incomplete candidate set')
    expected = set(sources) | {s+'|'+c for s in sources for c in caps}
    tables = {v:d['views'][v]['scores'] for v in ('A','B')} | {'pooled':pooled}
    for table in tables.values():
        if set(table)!=expected or any(set(p)!=set(METRICS) or not all(np.isfinite(x) for x in p.values()) or p['nnls_weight']<0 or abs(p['cos'])>1+ATOL for p in table.values()):
            raise ValueError(f'{sid}: incomplete or invalid 65-row score table')
    return tables,d


def truth_sets(ground_truth):
    pairs = set()
    for c in CAPS:
        for s in TEACHERS:
            # Binary presence key, not token_ground_truth. Ignore retired teachers.
            v = ground_truth[c][s]
            if not isinstance(v,(int,float)) or v not in (0,1):
                raise ValueError('invalid public key value')
            if v>0:
                pairs.add((s,c))
    return pairs


def rank_record(table, s, cap, sources, metric):
    suffix = '' if cap is None else '|'+cap
    val = table[s+suffix][metric]
    outside = max(table[o+suffix][metric] for o in sources if o not in TEACHERS)
    return {'score':val,'rank13':conservative_rank([table[o+suffix][metric] for o in sources],val),
            'rank8':conservative_rank([table[t+suffix][metric] for t in TEACHERS],val),
            'outside_max':outside, 'margin_over_five_outside':val-outside,'above_five_outside':val>outside+ATOL}


def counts(rows):
    result = {'n_keyed':len(rows)}
    for k in (1,3):
        for rank in ('rank8','rank13'):
            result[f'top{k}_{rank}'] = sum(r[rank]<=k for r in rows)
        result[f'top{k}_rank8_and_above_five_outside'] = sum(r['rank8']<=k and r['above_five_outside'] for r in rows)
    return result


def evaluate(tables, d, truth):
    true_sources = sorted({s for s,c in truth}); true_keys = {s+'|'+c for s,c in truth}
    result = {'scores_sha256':d['scores_sha256'],'input_sha256':d['input_sha256'],'views':{}}
    for view in VIEWS:
        table = tables[view]; stats = {}
        for metric in METRICS:
            cells = {s+'|'+c:rank_record(table,s,c,d['sources'],metric) for s,c in sorted(truth)}
            src = {s:rank_record(table,s,None,d['sources'],metric) for s in true_sources}
            all52 = [table[s+'|'+c][metric] for s in d['sources'] for c in CAPS]
            all32 = [table[s+'|'+c][metric] for s in TEACHERS for c in CAPS]
            for k,r in cells.items():
                r['global_cell_rank52'] = conservative_rank(all52,r['score'])
                r['global_cell_rank32'] = conservative_rank(all32,r['score'])
            stats[metric] = {'keyed_within_cap':cells, 'keyed_within_cap_hits':counts(cells.values()),
                             'keyed_source':src,'keyed_source_hits':counts(src.values()),
                             'global_top3_keyed_cells_of_52':sum(r['global_cell_rank52']<=3 for r in cells.values()),
                             'global_top3_keyed_cells_of_32':sum(r['global_cell_rank32']<=3 for r in cells.values())}
        result['views'][view] = stats
    # The open calls already exist in the sidecar. Compute confusion without changing them.
    gate = {}
    for level,truthset in [('source',set(true_sources)),('cell',true_keys)]:
        selected = set(d['open_gate'][level+'_pass'])
        gate[level] = {'true_positive':sorted(selected & truthset),'false_positive':sorted(selected-truthset),
                       'missed':sorted(truthset-selected),'n_called':len(selected),'n_keyed':len(truthset)}
    result['frozen_gate_evaluation'] = gate
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study_root',type=Path,nargs='?',default=ROOT,help='study root (results directory lookup only)')
    args = ap.parse_args(); directory = args.study_root/'results/ThinkWeight'
    # Both endpoints MUST be frozen and loaded into memory before opening EITHER key.
    frozen = {sid:load_scores(directory,sid) for sid in PUBLIC}
    result = {'method':'Public evaluation only; keyed cells ranked within their own cap (13, eight listed, and eight subject to beating all five outside). Teacher overlap uses keyed distinct teachers. Global 52/32 cell ranks are supplementary. No label-based sign, score, threshold, or gate selection. Worst rank at ties (absolute tolerance 1e-12); top-1 requires a unique winner. Two related endpoints, common target across folds within endpoint: do not pool them as independent trials.',
              'endpoints':{}}
    for sid,filename in PUBLIC.items():
        truth = truth_sets(json.loads((ROOT/'data/keys'/filename).read_text())['ground_truth'])
        entry = evaluate(*frozen[sid],truth); result['endpoints'][sid] = entry
        for metric in METRICS:
            for view in VIEWS:
                v = entry['views'][view][metric]; c,t = v['keyed_within_cap_hits'],v['keyed_source_hits']
                print(f"{sid} {view} {metric}: within-cap top1 (13; 8; 8 above 5) {c['top1_rank13']};{c['top1_rank8']};{c['top1_rank8_and_above_five_outside']} / {c['n_keyed']}; top3(13) {c['top3_rank13']}/{c['n_keyed']}; teacher top3(13) {t['top3_rank13']}/{t['n_keyed']}")
        g = entry['frozen_gate_evaluation']['cell']
        print(f"{sid} frozen cell gate: {len(g['true_positive'])}/{g['n_keyed']} keyed, {len(g['false_positive'])} false calls")
    dump(directory/'wdir_public_eval.json',result)


if __name__=='__main__':
    main()
