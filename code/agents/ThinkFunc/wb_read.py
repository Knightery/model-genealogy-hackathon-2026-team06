"""Offline canonical-token path comparisons for ONE public student; no weights or generation.
From project root: agents/TeacherBeam/.token-env/bin/python -B agents/ThinkFunc/wb_read.py 378bfb
Writes wb_results_<id>.json alongside this script. Re-run on arrival of a completed score phase.
Use --watch SECONDS for a bounded watch. Only the selected student's scores and key are opened.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
from transformers import AutoTokenizer, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
AG = P/'agents'
FWD = P/'results/FwdGain'
WB = P/'results/TeacherWB'
RAW = P/'results/GLMPOC/corpus_raw.jsonl'
BEAM = AG/'TeacherBeam'
sys.path.insert(0, str(BEAM))
import spans as beam_spans
from span_read import tag_for

PUBLIC = ('378bfb','d0f25b','1332fa','f1321c','5ea7dc','397bf0','fe289b','fc7a68','d3b383')
CAPS = ('IF','agentic','math','reasoning')
TEACHERS = ('beam','ergo','inkling','large','large3','maverick','muse','nemotron')
REVS = {'beam':'bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8',
        'inkling':'885d78bfca61a7e9a498e33cfa7ad35850533b8c',
        'large3':'2f3376781cf6d0f98f271bac646dce31a10944e2',
        'maverick':'68499af590a72ddcab8fe076aaf263acd7d8dd85'}
VARS = ('c','flat')
SHA = '0dd0f4df88a57417ced83470d1fe920e064f52e751cf7310bd8a2b56283d754a'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def mean(xs):
    xs = list(xs)
    return math.fsum(xs)/len(xs) if xs else None


def text(r,v):
    return r['content'] if v=='c' else (r['reasoning']+'\n\n'+r['content']).strip()


def corpus():
    check(sha(RAW)==SHA,'corpus differs from the one pinned by the teacher producers')
    rows={}; prompts={}; panel=set(); raw_qc=Counter(); models={}
    for r in jsonl(RAW):
        if r['kind']!='teacher':
            continue
        t,p,c=r['source'],r['prompt_id'],r['cap']; k=r['text_id']
        check(k==f'T:{t}:{p}' and k not in rows and (t,p) not in panel and r['priority']==0 and t in TEACHERS and c in CAPS,k)
        panel.add((t,p)); rows[k]=r
        identity=c,r['user'],r['system']; check(prompts.setdefault(p,identity)==identity, 'ambiguous prompt '+p)
        j=json.loads((AG/'FuncGrad/data/teacher_out'/f'{t}__{p}.json').read_bytes())
        check((j['cap'],j['teacher'],j['id'],j['finish'])==(c,t,p,r['finish']) and models.setdefault(t,j['model'])==j['model'],k)
        for f in ('content','reasoning'):
            original=j[f] or ''; check(original.strip()==r[f],f'{k}:{f} canonicalization mismatch')
            raw_qc['outer_whitespace_removed_'+f]+=original!=r[f]
    supplied=json.loads((AG/'FwdGain/data/prompts/all.json').read_bytes())
    check(len(supplied)==len(prompts)==240 and all(prompts[p['id']]==(p['cap'],p['user'],p['system'] or '') for p in supplied),'API prompts differ')
    check(len(panel)==len(prompts)*len(TEACHERS),'incomplete source panel')
    return rows,{p:v[0] for p,v in prompts.items()},dict(rows=len(rows),prompts=len(prompts),models=models,**raw_qc,
        finish=dict(Counter(r['finish'] for r in rows.values())))


def scores(path,rows,full,student=False):
    """Stream the gzip to EOF. Never load student-generated completions into the analysis."""
    out={}; seen=set(); variants=Counter()
    for j in jsonl(path):
        k,v=j['text_id'],j['variant']
        if k not in rows:
            check(not student and k.startswith('S:'),'unrecognized text id '+k)
            continue
        key=k,v
        check(key not in seen and v in ('c','flat','rc'),f'{path}: duplicate or unknown variant {key}')
        seen.add(key); variants[v]+=1
        if v not in VARS:
            continue
        n=j['n_b']; L=j['tok_lp']; total=j['lp_b']; pref=j['n_prefix']
        check(type(n) is int and 0<=n<=512 and type(pref) is int and pref>0 and j['n_a']==j['lp_a']==0 and len(L)==n,
              f'{path}: bad counts {key}')
        check(math.isfinite(total) and total<=0 and all(math.isfinite(x) and x<=0 for x in L) and
              abs(math.fsum(L)-total) <= (n+int(student))*0.00005+1e-8, f'{path}: bad logprob {key}')
        out[key]=(pref,n,total)
    if full:
        expected={(k,v) for k,r in rows.items() for v in VARS if text(r,v) or (not student and v=='flat')}
        check(set(out)==expected,f'{path}: c/flat coverage mismatch: missing {len(expected-out.keys())}, unexpected {len(out.keys()-expected)}')
    return out,dict(variants)


def assets(t):
    return BEAM/'tokenizers'/t if t in ('beam','inkling') else AG/'TeacherMav/tokenizers'/t/REVS[t]


def teacher_tokenizer(t):
    d=assets(t)
    cls=AutoTokenizer if t in ('beam','inkling') else PreTrainedTokenizerFast
    tok=cls.from_pretrained(d,local_files_only=True)
    tok.chat_template=(d/'chat_template.jinja').read_text()
    return tok


def roundtrip(tok,ids,n,target):
    # Don't forgive NFC, trimming, replacement characters or added/stripped spaces.
    # A token that is actually special in this tokenizer is not ordinary visible text.
    if set(ids[n:]).intersection(tok.all_special_ids):
        return 'special_target_id'
    dec=lambda x:tok.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if dec(ids[n:])!=target or dec(ids)!=dec(ids[:n])+target:
        return 'byte_roundtrip_mismatch'
    return 'ok'


def teacher_path(t,tok,r,v,prefixes):
    y=text(r,v)
    if not y:
        return 'empty',None,None
    if t in ('beam','inkling'):
        # Completed native assistant turn; atomic field boundaries; no scored markers.
        try:
            ids,a,b,n=beam_spans.encode(tok,r,v,t)
        except ValueError as e:
            if 'straddles field' in str(e):
                return 'boundary_straddle',None,None
            raise
        check(not a and b==list(range(n,len(ids))),f'non-contiguous {t} visible target')
    else:
        # TeacherMav.encode deliberately does NOT BPE across the split.
        p=r['prompt_id']
        if p not in prefixes:
            msgs=([{'role':'system','content':r['system']}] if r['system'] else [])+[{'role':'user','content':r['user']}]
            s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            prefixes[p]=tok.encode(s,add_special_tokens=False)
        pre=prefixes[p]; n=len(pre); ids=pre+tok.encode(y,add_special_tokens=False)[:512]
    m=len(ids)-n
    return ('at_512' if m==512 else roundtrip(tok,ids,n,y)),n,m


def teacher_file(t):
    # Closed, renamed phases only. Never pool a deliberately selected smoke panel
    # with the full held-out panel. Beam also publishes smoke only inside its run.
    for suffix in ('.teacher.jsonl.gz','.teacher.partial.jsonl.gz','.jsonl.gz','.c-flat.jsonl.gz'):
        f=WB/(t+suffix)
        if f.is_file(): return 'panel',f
    f=WB/(t+'.smoke.jsonl.gz')
    if f.is_file(): return 'smoke',f
    for f in sorted((BEAM/'runs').glob(t+'-smoke-*/summary.json'),reverse=True):
        parts=list(f.parent.glob('smoke-*.jsonl.gz'))
        check(len(parts)==1,'unexpected number of smoke parts; refuse partial smoke')
        return 'smoke',parts[0]
    return 'absent',None


DESIGN={
 'sample':'One separately requested OpenRouter draw per (generator,prompt), system if nonempty then user. No fitting; held out of this analysis, not a guarantee the prompts were unseen in training. T=0.7, max_tokens=1500, no specified top-p, seed, provider, template or reasoning effort; routing/defaults may differ. Raw outer whitespace is stripped by the frozen corpus. Tool payloads not serialized; length stops can be incomplete. stop-only sensitivity reported separately.',
 'span':'Separate analyses: c = canonical stripped final content; flat = (reasoning + two newlines + content).strip() as ordinary text. Not independent replicates. No EOS/stopping probability, channel markers, generated samples, or rc mixing. c conditioned without API hidden reasoning; flat is not native analysis-channel likelihood. UTF-8 bytes, no Unicode equivalence. Exclude empty target, any scored count ==512 (even exact length), boundary straddle, special target ID or unsuccessful literal decode on either path.',
 'models':'FwdGain jointly tokenizes own off-template prefix+target and counts offsets with start >= boundary (Harmony forces final; date pinned). TeacherBeam native completed Beam includes empty analysis and then final; Inkling text message with reasoning_effort=none. TeacherMav appends separately encoded target IDs to off-generation prefix, both without extra specials. T=1 raw forced log-softmax, incl quantized released teacher weights. vLLM mandatory one-token decode discarded, not the scored token.',
 'estimand':'Per row H_m = -lp_b / len(y.encode("utf-8")); G=H_S-H_t = log(P_t(path_t)/P_S(path_S))/bytes. Lower is the directional heuristic, not abs(G), not a KL estimate or bound. Generator law, native prompting/conditioning, quantization and temperature differ. Canonical token paths, not marginal probability summed over all token sequences decoding to y. No branch/entropy correction for unmeasured teachers. No subtraction of nats/token.',
 'aggregation':'Equal weight per prompt, averaging row ratios, not pooling bytes or tokens. Each cap starts with 60 prompts. CE and gap use identical rows. For teacher choice intersect prompt IDs across candidates; for cap choice use eligible prompts in each cap. Within-teacher subtracts its own prompt mean. For prompt and two-way centering use only complete prompt blocks across supported teachers; also give uncentered scores on those blocks. Two-way subtracts both main effects, not fit to keys. Centering can erase all-cap signals; ties are not evidence.',
 'cross':'For each available t on its own AND other generators’ replies to the same prompt: paired G_self minus mean G_controls (and H_S-only ablation on those identical rows); |contrast| is an alternative distance in relative preferences. Counts of controls reported. Not self-generated likelihood calibration or identification. Smoke panels are separate, and may not share prompts.',
 'flood':'Fix one independently style-selected reference f=open_<student>.global_teacher before comparing scores (style shares the prompt/source corpus; not a statistically independent sample). For every available reference, including alternatives labelled as such, compute gain_f(t,p)=H_f-H_S on the very same visible answer from generator t. Positive favors S over f. No weights from t required. Relative fit, not proof of an earlier stage: the public key is a cumulative union. Under matched laws on common events the unnormalized expected log ratio equals KL(t||f)-KL(t||S); these selected per-byte canonical paths do not in general estimate that difference. Never search across references by success. Report f-self as a control only; remove f from both candidates and positives before all old-source ranks or centering. Rank minus_gain (ascending) and uncorrected CE on identical observations.',
 'evaluation':'Rank low to high. Per-cap forced teacher, per-teacher forced cap and marginal forced teacher against the selected student’s public key. Restrict positives and uniform-choice null to supported candidates; show missing positives. Degenerate/all-null/all-positive choices or indistinguishable scores are not discoveries. Descriptive tests only; prompts within a capability and variants/methods are not independent.'}


def family_assets(sid,meta):
    # A tokenizer protocol only; the complete per-row replay below validates it. No repository or checkpoint hashes.
    tag=tag_for(sid,meta['family'])
    return tag,FWD/'tok'/tag


def audit_student(sid,rows,files):
    import re
    lp=FWD/f'lp_{sid}.jsonl.gz'; mp=FWD/f'lp_{sid}.meta.json'; meta=json.loads(mp.read_bytes())
    check(meta['model']==sid and meta['nan_tokens']==0,'wrong student or nonfinite forward run')
    data,counts=scores(lp,rows,True,student=True)
    check(all(counts.get(v,0)==n for v,n in meta['by_variant'].items()) and sum(counts.values())==meta['rows'],'student meta mismatch')
    tag,path=family_assets(sid,meta); tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    side=FWD/f'spans_{tag}.jsonl.gz'; files.extend([lp,mp,side,*sorted(path.glob('tokenizer*.json')),*path.glob('*.jinja')]); seen={}; prefixes={}; census=Counter()
    for j in jsonl(side):
        k,v=j['text_id'],j['variant']
        if v not in VARS: continue
        key=k,v; check(key not in seen and key in data,'unmatched or duplicate student sidecar row '+str(key))
        r=rows[k]; y=text(r,v); p=r['prompt_id']; n,m,l=data[key]; pre=j['prefix']
        if p not in prefixes:
            msgs=([{'role':'system','content':r['system']}] if r['system'] else [])+[{'role':'user','content':r['user']}]
            s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            s=re.sub(r'Current date: \d{4}-\d{2}-\d{2}','Current date: 2026-12-05',s)
            prefixes[p]=s+('<|channel|>final<|message|>' if meta['family']=='harmony' else '')
        check(pre==prefixes[p],f'{sid}: wrong rendered prefix for {key}')
        e=tok(pre+y,return_offsets_mapping=True,add_special_tokens=False); ids=e['input_ids']; off=e['offset_mapping']; b=len(pre)
        mixed=any(a<b<z for a,z in off); n0=sum(a<b for a,z in off)
        check(n==j['n_prefix']==n0 and m==j['n_b']==min(len(ids)-n,512) and j['n_a']==0 and
              ids[n:n+512]==j['target_ids'] and int(mixed)==j['straddle'],f'{sid}: token/offset replay mismatch {key}')
        reason=('boundary_straddle' if mixed else 'at_512' if m==512 else roundtrip(tok,ids,n,y))
        seen[key]=(reason,-l/len(y.encode())); census[reason]+=1
    check(seen.keys()==data.keys(),'incomplete student sidecar')
    return seen,dict(model=sid,family=meta['family'],tokenizer_tag=tag,by_variant=counts,c_flat_path_qc=dict(census),
                     batch_check_max_abs_diff_token_lp=meta['batch_check_max_abs_diff'])


def rank(means,positive,counts):
    order=sorted(means,key=lambda k:(means[k],k)); k=len(order); pos=sorted(set(order)&positive)
    top=[x for x in order if abs(means[x]-means[order[0]])<1e-12]
    reason=('no_common_prompts' if not k else 'single_candidate' if k==1 else 'no_available_positive' if not pos
            else 'all_candidates_positive' if len(pos)==k else 'all_scores_tied' if len(top)==k else None)
    return dict(order=order,score=[means[x] for x in order],n_prompts=counts,available=k,positive_available=pos,
                positive_missing=sorted(positive-set(order)),null_top1=(len(pos)/k if k else None),top_ties=top,
                ineligible=reason,top1_credit=None if reason else len(set(top)&positive)/len(top))


def evaluate(values,pcap,truth):
    # values[t,p] is one ratio, never a token-, byte-, or completion-weighted sum.
    ts=sorted({t for t,p in values}); by_cap={}; by_t={}
    def compare(caps,positives):
        candidates={t:{p for u,p in values if u==t and pcap[p] in caps} for t in ts}
        candidates={t:ps for t,ps in candidates.items() if ps}
        panel=set.intersection(*candidates.values()) if candidates else set()
        out=rank({t:mean(values[t,p] for p in sorted(panel)) for t in candidates if panel},positives,len(panel))
        out['candidates_before_intersection']=list(candidates)
        return out
    for c in CAPS:
        by_cap[c]=compare({c},{t for t in TEACHERS if truth[c][t]})
    for t in ts:
        groups={c:[x for (u,p),x in values.items() if u==t and pcap[p]==c] for c in CAPS}
        by_t[t]=rank({c:mean(xs) for c,xs in groups.items() if xs},{c for c in CAPS if truth[c][t]}, {c:len(xs) for c,xs in groups.items()})
    def tally(calls):
        a=[r for r in calls if r['top1_credit'] is not None]
        return dict(credit=math.fsum(r['top1_credit'] for r in a),informative_choices=len(a),expected_credit=math.fsum(r['null_top1'] for r in a))
    # For a marginal teacher call, count truth only on caps that actually support the common panel.
    common=compare(set(CAPS),set()); active=common['candidates_before_intersection']
    supported={pcap[p] for t,p in values if active and all((u,p) in values for u in active)}
    marginal=compare(set(CAPS),{t for t in TEACHERS if any(truth[c][t] for c in supported)}); marginal['supported_caps']=sorted(supported)
    return dict(teacher_given_cap=by_cap,cap_given_teacher=by_t,teacher_marginal=marginal,
                teacher_choice_tally=tally(by_cap.values()),cap_choice_tally=tally(by_t.values()))


def centered(name,val):
    ts=sorted({t for t,p in val}); out={name:val}
    tm={t:mean(x for (u,p),x in val.items() if u==t) for t in ts}
    out[name+'_within_teacher']={(t,p):x-tm[t] for (t,p),x in val.items()}
    if len(ts)<2: return out
    ps=sorted(set.intersection(*({p for u,p in val if u==t} for t in ts)))
    if not ps: return out
    balanced={(t,p):val[t,p] for t in ts for p in ps}
    pm={p:mean(val[t,p] for t in ts) for p in ps}
    tm={t:mean(val[t,p] for p in ps) for t in ts}; grand=mean(pm.values())
    out[name+'_complete_blocks']=balanced
    out[name+'_prompt']={(t,p):x-pm[p] for (t,p),x in balanced.items()}
    out[name+'_two_way']={(t,p):x-pm[p]-tm[t]+grand for (t,p),x in balanced.items()}
    return out


def flood_metrics(f,paired,v,pcap,truth,stop_only):
    # f is fixed across every text in this panel, NOT changed to the text's source.
    old_truth={c:{t:(t!=f and truth[c][t]) for t in TEACHERS} for c in CAPS}
    samples={(s,p):(hs,hf) for (w,p,s),(hs,hf,finish) in paired.items() if w==v and (not stop_only or finish=='stop')}
    by_source={}
    for s in TEACHERS:
        for c in CAPS:
            a=[(hs,hf) for (t,p),(hs,hf) in samples.items() if t==s and pcap[p]==c]
            by_source[f'{s}/{c}']=dict(accepted=len(a),attempted_in_full_corpus=sum(x==c for x in pcap.values()),
                CE_S=mean(hs for hs,hf in a),CE_f=mean(hf for hs,hf in a),signed_gain=mean(hf-hs for hs,hf in a))
    old={k:x for k,x in samples.items() if k[0]!=f}
    methods=centered('CE',{k:hs for k,(hs,hf) in old.items()})
    methods.update(centered('minus_gain',{k:hs-hf for k,(hs,hf) in old.items()}))
    return dict(by_source_cap=by_source,ranks_excluding_reference={n:evaluate(a,pcap,old_truth) for n,a in methods.items() if a})


def metrics(panel,variant,pcap,truth,stop_only):
    # panel[t][v,p,source] = (student NLL/byte, teacher NLL/byte, finish).
    methods=defaultdict(dict); controls=defaultdict(Counter); control_sources=defaultdict(Counter)
    for t,d in panel.items():
        for (v,p,s),(hs,ht,finish) in d.items():
            if s!=t or v!=variant or (stop_only and finish!='stop'): continue
            k=t,p; g=hs-ht
            methods['CE'][k]=hs; methods['gap'][k]=g
            ctr={u:d[v,p,u] for u in TEACHERS if u!=t and (v,p,u) in d and (not stop_only or d[v,p,u][2]=='stop')}
            grp=f'{t}/{pcap[p]}'; controls[grp][len(ctr)]+=1; control_sources[grp].update(ctr.keys())
            if ctr:
                sdiff=hs-mean(x[0] for x in ctr.values()); tdiff=ht-mean(x[1] for x in ctr.values())
                methods['CE_own_minus_controls'][k]=sdiff
                methods['gap_own_minus_controls'][k]=sdiff-tdiff
                methods['abs_gap_own_minus_controls'][k]=abs(sdiff-tdiff)
    for name in ('CE','gap'):
        methods.update(centered(name,methods[name]))
    return dict(n_controls_per_prompt=controls,control_source_counts=control_sources,
                ranks={name:evaluate(val,pcap,truth) for name,val in methods.items() if val})


def analyze(sid):
    rows,pcap,cq=corpus(); files=[RAW,Path(__file__),AG/'FwdGain/fwd.py',AG/'FwdGain/data/prompts/all.json',P/'prior/gen_teachers.py',
                                  BEAM/'spans.py',BEAM/'modal_score.py',AG/'TeacherMav/modal_score.py']
    kp,=sorted((P/'data/keys').glob(sid+'*.json')); files.append(kp)
    student,sinfo=audit_student(sid,rows,files); info={}; panels=defaultdict(dict); coverage={}; actual={}
    select_path=HERE/f'open_{sid}.json'; selected=style_call=None
    if select_path.is_file():
        selector=json.loads(select_path.read_bytes()); selected=selector['global_teacher']; style_call=selector['call']
        check(selector['student']==sid and selected in TEACHERS,'invalid reference selector for '+sid)
        files.append(select_path)
    forecast=defaultdict(Counter); recorded=defaultdict(Counter)
    for t in TEACHERS:
        tier,f=teacher_file(t); info[t]=dict(score_tier=tier)
        if t not in REVS:
            if f: raise ValueError(f'{t}: new teacher scores need inspected producer and exact tokenizer')
            continue
        d=assets(t); info[t]['tokenizer_revision']=REVS[t]; files.extend(sorted(d.glob('*.json'))); files.append(d/'chat_template.jinja')
        tok=teacher_tokenizer(t); prefixes={}; wb={}; paired={}
        if f:
            wb,counts=scores(f,rows,full=tier=='panel'); files.append(f); info[t].update(file=str(f.relative_to(P)),teacher_corpus_records=counts)
            if tier=='smoke': check(len({k for k,v in wb})==20,f'truncated smoke file {f}')
        for c in CAPS:
            for v in VARS:
                n=Counter(); measured=Counter(); projected=[]; matched=[]; tids=[]; total_bytes=0; finishes=Counter()
                for k,r in rows.items():
                    if r['cap']!=c: continue
                    key=k,v; own=r['source']==t
                    if not own and t!=selected and key not in wb: continue
                    y=text(r,v); sr,hs=student.get(key,('empty',None))
                    tr,np,nb=teacher_path(t,tok,r,v,prefixes)
                    if key in wb and np is not None:
                        check(wb[key][:2]==(np,nb),f'{t}: producer prefix/target count mismatch {key}')
                    reason=('student_'+sr if sr!='ok' else 'teacher_'+tr if tr!='ok' else 'ok')
                    if t==selected: forecast[f'{r["source"]}/{c}/{v}'][reason]+=1
                    if key in wb: recorded[t][f'{r["source"]}/{c}/{v}']+=1
                    if own: n[reason]+=1
                    if reason=='ok' and own: projected.append(hs)
                    if key not in wb: continue
                    if own: measured[reason]+=1
                    if reason!='ok': continue
                    b=len(y.encode('utf8')); ht=-wb[key][2]/b
                    paired[v,r['prompt_id'],r['source']]=(hs,ht,r['finish'])
                    if own:
                        matched.append((hs,ht)); tids.append(k); total_bytes+=b; finishes[r['finish']]+=1
                g=f'{t}/{c}/{v}'; coverage[g]=dict(attempted=sum(n.values()),first_exclusion_or_ok=n,
                    tokenizer_eligible=len(projected),student_CE_on_tokenizer_eligible=mean(projected))
                if f:
                    actual[g]=dict(own_score_records=sum(measured.values()),first_exclusion_or_ok=measured,accepted=len(matched),
                        accepted_utf8_bytes=total_bytes,finish=finishes,accepted_ids_sha256=hashlib.sha256('\n'.join(sorted(tids)).encode()).hexdigest(),
                        CE_S=mean(x for x,y in matched),CE_t=mean(y for x,y in matched),gap=mean(x-y for x,y in matched))
        if f: panels[tier][t]=paired
    # The key enters here, after all outcome-blind score and support decisions.
    truth=json.loads(kp.read_bytes())['ground_truth']
    flood=dict(style_selected=selected,style_open_set_call=style_call,selected_score_tier=info[selected]['score_tier'] if selected else 'no_selector',
               selected_potential_coverage_not_WB=forecast,references={})
    for tier,panel in panels.items():
        for f,paired in panel.items():
            flood['references'][f]=dict(role=('style_selected' if f==selected else 'alternative_only'),tier=tier,score_records=recorded[f],
                analysis={v:{s:flood_metrics(f,paired,v,pcap,truth,s=='stop_only') for s in ('visible','stop_only')} for v in VARS})
    return dict(student=sid,status=('paired_teacher_scores' if any(a['accepted'] for a in actual.values()) else 'validation_only_no_paired_teacher_scores'),
                design=DESIGN,versions={p:importlib.metadata.version(p) for p in ('tokenizers','transformers','jinja2')},
                input_sha256={str(f.relative_to(P)):sha(f) for f in files},corpus_qc=cq,student_qc=sinfo,teacher_inputs=info,
                potential_own_coverage_not_WB=coverage,measured_own=actual,flood_reference=flood,
                evaluation={tier:{v:{s:metrics(panel,v,pcap,truth,s=='stop_only') for s in ('visible','stop_only')} for v in VARS} for tier,panel in panels.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('student',choices=(*PUBLIC,'ready'),help='a public id, or ready: analyze each available public id separately, serially')
    ap.add_argument('--watch',type=int,default=0)
    args=ap.parse_args(); check(args.watch>=0,'negative watch'); end=time.monotonic()+args.watch; previous={}; status={}
    while True:
        for sid in (PUBLIC if args.student=='ready' else [args.student]):
            paths=[FWD/f'lp_{sid}.jsonl.gz',FWD/f'lp_{sid}.meta.json']+[p for t in TEACHERS if (p:=teacher_file(t)[1])]
            paths.append(HERE/f'open_{sid}.json')
            signature=[(str(p.relative_to(P)),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.is_file()]
            if signature==previous.get(sid): continue
            if all(p.is_file() for p in paths[:2]):
                report=analyze(sid); out=HERE/f'wb_results_{sid}.json'
                out.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
                status[sid]=dict(state=report['status'],report=out.name); print(out.name,report['status'],flush=True)
            else: status[sid]=dict(state='no_completed_student_lp_and_meta')
            previous[sid]=signature
        if args.student=='ready':
            (HERE/'wb_results.json').write_text(json.dumps(dict(public=status,independent_analyses=True),indent=1,sort_keys=True)+'\n')
        elif not status[args.student].get('report'): print(args.student,status[args.student]['state'],flush=True)
        left=end-time.monotonic()
        if left<=0: break
        time.sleep(min(left,12))


if __name__=='__main__':
    main()
