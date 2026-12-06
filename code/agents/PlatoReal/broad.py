#!/usr/bin/env python3
"""Matched broad Gemma teacher-text NLL analysis for PlatoReal."""
import collections, hashlib, json, os, sys
from pathlib import Path
P=Path('/home/team06/wg'); FR=P/'results/FuncGrad'; OUT=P/'results/PlatoReal'; FG=P/'agents/FuncGrad'
BASE={'G12':'1332fa','G31':'f1321c_l960'}
CACHES=['1332fa','378bfb','d0f25b','f1321c_l960']
CAPS=['reasoning','math','IF','agentic']
KEYS={
 '378bfb':[('beam','reasoning'),('beam','math'),('inkling','IF'),('maverick','IF'),('inkling','agentic')],
 'd0f25b':[('muse','reasoning'),('large','math'),('large','IF'),('maverick','IF'),('large','agentic')],
 'fc7a68':[( 'large',c) for c in CAPS], 'd3b383':[( 'large',c) for c in CAPS]}

def load():
 d={}
 for m in CACHES:
  a=json.load(open(FR/f'func_{m}.json')); d[m]={ (r['teacher'],r['id'],r['cap'],r['variant']):r for r in a }
 return d

def support(d):
 common=set.intersection(*(set(d[m]) for m in CACHES))
 bad=[k for k in common if len({(d[m][k]['n_a'],d[m][k]['n_b']) for m in CACHES})!=1]
 if bad: raise ValueError(f'{len(bad)} token-count mismatches')
 teachers=sorted({k[0] for k in common}); by=collections.defaultdict(dict)
 for t,i,c,v in common: by[t,i,c][v]=(t,i,c,v)
 pref={p:x.get('rc',x.get('c')) for p,x in by.items()}
 if len(teachers)!=8 or len(pref)!=943: raise ValueError(f'unexpected coverage: {len(teachers)} teachers, {len(pref)} pairs')
 def shared(keys):
  out={}
  for c in CAPS:
   sets=[{i for (t,i,cc),v in keys.items() if t==who and cc==c} for who in teachers]
   out[c]=sorted(set.intersection(*sets))
  return out
 ps=shared(pref); n=min(map(len,ps.values())); ids={c:ps[c][:n] for c in CAPS}
 prim={(t,i,c,pref[t,i,c][3]) for t in teachers for c in CAPS for i in ids[c]}
 ckeys={(t,i,c,'c') for t,i,c,v in common if v=='c'}
 cby={ (t,i,c):('c',) for t,i,c,v in ckeys }
 cs=shared(cby); paired={c:sorted(set(ps[c])&set(cs[c])) for c in CAPS}; pn=min(map(len,paired.values()))
 pids={c:paired[c][:pn] for c in CAPS}
 cpaired={(t,i,c,'c') for t in teachers for c in CAPS for i in pids[c]}
 all_pref=set(pref.values()); all_c=ckeys
 all_c_pref={(t,i,c,pref[t,i,c][3]) for t,i,c,v in all_c}
 return common,teachers,pref,prim,cpaired,all_pref,all_c,all_c_pref,ids,pids,ps,cs,n,pn,bad


def loss(r): return r['nll_a']+r['nll_b']
def ntok(r): return r['n_a']+r['n_b'] if r['variant']=='rc' else r['n_b']
def mean(xs): return sum(xs)/len(xs) if xs else None
def dump(path,obj):
 OUT.mkdir(parents=True,exist_ok=True)
 with open(OUT/path,'w') as f: json.dump(obj,f,indent=2,sort_keys=True)

def sample_rows(d,models,keys,pref,paired=False):
 out=[]
 for k in sorted(keys):
  t,i,c,v=k; r0=d['1332fa'][k]; n=ntok(r0)
  if not n: continue
  vals={}
  for m in models:
   r=d[m][k]; fam='G12' if m in ('1332fa','378bfb','d0f25b') else 'G31'
   refs={'none':None,'direct':BASE['G31'] if fam=='G12' else BASE['G12'],'oracle':BASE[fam]}
   methods={}
   for name,ref in refs.items():
    methods[name]=0.0 if name=='oracle' and m==ref else (loss(r)/n if ref is None else (loss(r)-loss(d[ref][k]))/n)
   vals[m]={'sum_nll':loss(r),'nll_per_token':loss(r)/n,'methods':methods}
  row={'teacher':t,'id':i,'cap':c,'variant':v,'n_answer_tokens':n,'models':vals}
  if paired:
   pk=(t,i,c,pref[t,i,c][3]); row['preferred_variant']=pk[3]
   row['preferred_scores']={m:{'sum_nll':loss(d[m][pk]),'n_answer_tokens':ntok(d[m][pk]),'methods':sample_rows(d,[m],[pk],pref)[0]['models'][m]['methods']} for m in models}
  out.append(row)
 return out

def cells_for(rows,scenario):
 g=collections.defaultdict(list)
 for r in rows:
  for m,x in r['models'].items():
   for method,s in x['methods'].items(): g[m,method,r['teacher'],r['cap']].append(s)
 return [dict(scenario=scenario,model=m,method=method,teacher=t,cap=c,n=len(v),score=mean(v))
         for (m,method,t,c),v in sorted(g.items())]

def rank_map(items):
 order=sorted(items,key=lambda x:(x[1],x[0])); out={}; j=0
 while j<len(order):
  k=j+1
  while k<len(order) and order[k][1]==order[j][1]: k+=1
  rank=(j+1+k)/2
  for q in range(j,k): out[order[q][0]]=rank
  j=k
 return out

def metric_rows(cells,scenario):
 out={}
 for student,keys in KEYS.items():
  for method in ('none','direct','oracle'):
   sc={(r['teacher'],r['cap']):r['score'] for r in cells if r['scenario']==scenario and r['model']==student and r['method']==method}
   if len(sc)!=32: continue
   pos=set(keys); ranks=rank_map(sc.items()); capr={}
   for c in CAPS: capr.update({(t,c):q for (t,c),q in rank_map([((t,c),s) for (t,cc),s in sc.items() if cc==c]).items()})
   pp=[sc[k] for k in pos]; nn=[v for k,v in sc.items() if k not in pos]
   auc=sum(1 if p<n else .5 if p==n else 0 for p in pp for n in nn)/(len(pp)*len(nn)); bycap={}; cellwin=0.0
   for c in CAPS:
    lo=min(s for (t,cc),s in sc.items() if cc==c); win={t for (t,cc),s in sc.items() if cc==c and s==lo}; keyed={t for t,cc in pos if cc==c}
    credit=len(win&keyed)/len(win); cellwin+=credit
    bycap[c]={'winner_cells':sorted(win),'keyed':sorted(keyed),'top1_any_key':credit}
   lo=min(sc.values()); winners={k for k,s in sc.items() if s==lo}; global_credit=len(winners&pos)/len(winners)
   out.setdefault(student,{})[method]={'auroc_negative_score':auc,'positive_cells':len(pos),'negative_cells':len(nn),
    'top1_any_key':global_credit,'top1_unique_key':len(winners)==1 and bool(winners&pos),
    'top1_keyed_capabilities':sum(x['top1_any_key'] for x in bycap.values()),'n_keyed_capabilities':4,
    'keyed_cell_top1':cellwin,'keyed_cell_count':len(pos),'per_capability':bycap,
    'keyed_ranks':[{'teacher':t,'cap':c,'rank_global':ranks[t,c],'rank_capability':capr[t,c],'score':sc[t,c]} for t,c in sorted(pos)],
    'all_source_ranks':[{'teacher':t,'cap':c,'rank_global':ranks[t,c],'rank_capability':capr[t,c],'score':s} for (t,c),s in sorted(sc.items(),key=lambda z:(ranks[z[0]],z[0]))]}
 return out

def token_audit(common,d):
 os.environ.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
 sys.path.insert(0,str(FG)); import torch,fg
 from transformers import AutoTokenizer
 torch.set_num_threads(8)
 if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
 rows=fg.load_texts(limit=960); maps={}
 for m in ('378bfb','f1321c'):
  tok=AutoTokenizer.from_pretrained(fg.snap(m)); its=fg.items(tok,rows,2304)
  maps[m]={(rows[x['row']]['teacher'],rows[x['row']]['id'],rows[x['row']]['cap'],x['variant']):x for x in its}
 def digest(xs): return hashlib.sha256(b''.join(int(x).to_bytes(4,'little') for x in xs)).hexdigest()
 report=[]; eq=collections.Counter()
 for k in sorted(common):
  a,b=maps['378bfb'][k],maps['f1321c'][k]; full=a['ids']==b['ids']; pref=a['n_pre']==b['n_pre']; split=a['split']==b['split']
  tgt_a=a['ids'][a['n_pre']:]; tgt_b=b['ids'][b['n_pre']:]; cont_a=a['ids'][a['split']:]; cont_b=b['ids'][b['split']:]
  counts=(a['split']-a['n_pre'],len(a['ids'])-a['split'])
  cache=all((d[m][k]['n_a'],d[m][k]['n_b'])==counts for m in d)
  for name,value in [('full',full),('target',tgt_a==tgt_b),('content',cont_a==cont_b),('prefix',pref),('split',split),('cache_counts',cache)]: eq[name]+=int(value)
  report.append({'teacher':k[0],'id':k[1],'cap':k[2],'variant':k[3],'input_tokens':len(a['ids']),'n_pre':a['n_pre'],'split':a['split'],'n_a':counts[0],'n_b':counts[1],
   'input_ids_equal':full,'target_ids_equal':tgt_a==tgt_b,'content_ids_equal':cont_a==cont_b,'target_spans_equal':pref and split,'cache_counts_equal':cache,
   'g12_input_sha256':digest(a['ids']),'g31_input_sha256':digest(b['ids']),'g12_target_sha256':digest(tgt_a),'g31_target_sha256':digest(tgt_b)})
 return {'tokenizer_pair':['378bfb','f1321c'],'records':len(common),'equal_counts':dict(eq),'exact':all(eq[x]==len(common) for x in ('full','target','content','prefix','split','cache_counts')),'per_record':report}

def pooled_metrics(cells,scenario):
 by={(r['model'],r['method'],r['teacher'],r['cap']):r['score'] for r in cells if r['scenario']==scenario}
 def summary(obs):
  pp=[x['score'] for x in obs if x['positive']]; nn=[x['score'] for x in obs if not x['positive']]
  auc=sum(1 if p<n else .5 if p==n else 0 for p in pp for n in nn)/(len(pp)*len(nn)) if pp and nn else None
  ps=collections.defaultdict(dict)
  for x in obs: ps[x['student']][(x['teacher'],x['cap'])]=x['score']
  tops=capwins=cellwins=caps=0.0; per={}
  for m,sc in ps.items():
   pos=set(KEYS[m]); lo=min(sc.values()); win={k for k,v in sc.items() if v==lo}; top=len(win&pos)/len(win); tops+=top
   wins=0.0
   for c in CAPS:
    vals={k:v for k,v in sc.items() if k[1]==c}; lo=min(vals.values()); tied={k for k,v in vals.items() if v==lo}
    credit=len(tied&pos)/len(tied); wins+=credit; capwins+=credit; caps+=1; cellwins+=credit
   per[m]={'top1_any_key':top,'top1_unique_key':len(win)==1 and bool(win&pos),'keyed_cap_top1':wins,'keyed_cell_cap_top1':wins,'positive_cells':len(pos)}
  return {'auroc_negative_score':auc,'students':len(ps),'source_cells':len(obs),'positive_cells':len(pp),'negative_cells':len(nn),
   'top1_any_key':{'hits':tops,'n':len(ps),'tie_policy':'fractional over all tied minima'},'top1_keyed_capability':{'hits':capwins,'n':caps,'tie_policy':'fractional over all tied minima'},
   'keyed_cell_capability_wins':{'hits':cellwins,'n':sum(len(KEYS[m]) for m in ps),'tie_policy':'fractional over all tied minima'},'per_student':per}
 result={}
 for method in ('none','direct','oracle'):
  actual=[]; null=[]; controls={}
  for m,keys in KEYS.items():
   ts=sorted({t for mm,me,t,c in by if mm==m and me==method})
   if len(ts)==8 and all((m,method,t,c) in by for t in ts for c in CAPS):
    actual += [{'student':m,'teacher':t,'cap':c,'score':by[m,method,t,c],'positive':(t,c) in keys} for t in ts for c in CAPS]
   ctrl=BASE['G12'] if m in ('378bfb','d0f25b') else BASE['G31']
   ct=sorted({t for mm,me,t,c in by if mm==ctrl and me==method})
   if len(ct)==8 and all((ctrl,method,t,c) in by for t in ct for c in CAPS):
    null += [{'student':m,'teacher':t,'cap':c,'score':by[ctrl,method,t,c],'positive':(t,c) in keys} for t in ct for c in CAPS]
  for ctrl in ('1332fa','f1321c_l960'):
   ts=sorted({t for mm,me,t,c in by if mm==ctrl and me==method})
   vs=[by[ctrl,method,t,c] for t in ts for c in CAPS if (ctrl,method,t,c) in by]
   controls[ctrl]={'source_cells':len(vs),'mean':mean(vs),'min':min(vs) if vs else None,'max':max(vs) if vs else None,'exact_zero_cells':sum(x==0 for x in vs)}
  result[method]={'pooled_students':summary(actual),'zero_control_null':summary(null),'zero_controls':controls}
 return result

def analyze(d,common,teachers,pref,prim,cpaired,all_pref,all_c,all_c_pref,ids,pids,ps,cs,n,pn,bad,status):
 models=CACHES[:]
 for m in ('fc7a68','d3b383'):
  p=OUT/f'broad_native_{m}.json'
  if p.exists():
   try: z=json.load(open(p))
   except (OSError,ValueError) as e: status[m]=f'unreadable native cache: {e}'; continue
   dz={(r['teacher'],r['id'],r['cap'],r['variant']):r for r in z}
   bad_counts=[k for k in common&set(dz) if (dz[k]['n_a'],dz[k]['n_b'])!=(d['f1321c_l960'][k]['n_a'],d['f1321c_l960'][k]['n_b'])]
   if len(dz)==len(z) and set(dz)==common and not bad_counts: d[m]=dz; models.append(m); status[m]=f'exact {len(common)}-key cache; token counts match'
   else: status[m]=f'incomplete/misaligned cache: rows={len(z)}/{len(common)}, missing={len(common-set(dz))}, extra={len(set(dz)-common)}, duplicates={len(z)-len(dz)}, token-count mismatches={len(bad_counts)}'
  else: status.setdefault(m,'missing native losses')
 rows={'preferred':sample_rows(d,models,prim,pref),
       'all_content_paired':sample_rows(d,models,cpaired,pref,True),
       'all_common_preferred':sample_rows(d,models,all_pref,pref),
       'all_content_all':sample_rows(d,models,all_c,pref,True),
       'all_content_preferred':sample_rows(d,models,all_c_pref,pref)}
 cells=[]
 for scenario,rs in rows.items(): cells.extend(cells_for(rs,scenario))
 scenarios=tuple(rows)
 metrics={'primary':metric_rows(cells,'preferred'),'all_content_paired':metric_rows(cells,'all_content_paired'),
          'all_common':metric_rows(cells,'all_common_preferred'),'all_content_all':metric_rows(cells,'all_content_all'),
          'all_content_all_preferred':metric_rows(cells,'all_content_preferred'),
          'pooled':{s:pooled_metrics(cells,s) for s in scenarios}}
 alignment=token_audit(common,d)
 dump('broad_token_alignment.json',alignment)
 dump('broad_raw.json',{'support':'balanced preferred rc-else-c','rows':rows['preferred']})
 dump('broad_paired_raw.json',{'support':'balanced c-only paired with preferred on same prompt IDs','rows':rows['all_content_paired']})
 dump('broad_all_common_raw.json',{'support':'all aligned common preferred probes','rows':rows['all_common_preferred']})
 dump('broad_all_content_raw.json',{'support':'all aligned c-only probes, each paired with preferred record','rows':rows['all_content_all']})
 dump('broad_cells.json',{'cells':cells})
 dump('broad_metrics.json',{'methods':{'none':'raw NLL/token (ref=0)','direct':'student minus opposite-family control, per answer token','oracle':'student minus own-family control, per answer token; self-control exactly 0','orientation':'lower is stronger'},'student_metrics':metrics})
 counts={m:{'records':len(d[m]),'pairs':len({k[:3] for k in d[m]}),'by_variant':dict(collections.Counter(k[3] for k in d[m]))} for m in models}
 bycell=[]
 for t in teachers:
  for c in CAPS:
   bycell.append({'teacher':t,'cap':c,'g12_full':{m:{v:sum(1 for k in d[m] if k[0]==t and k[2]==c and k[3]==v) for v in ('rc','c')} for m in CACHES[:3]},
    'g31_cached':{v:sum(1 for k in d['f1321c_l960'] if k[0]==t and k[2]==c and k[3]==v) for v in ('rc','c')},
    'g31_native':{m:{v:sum(1 for k in d[m] if k[0]==t and k[2]==c and k[3]==v) for v in ('rc','c')} for m in ('fc7a68','d3b383') if m in d},
    'preferred_common_pairs':sum(1 for x in pref if x[0]==t and x[2]==c),'all_content_common_pairs':sum(1 for x in all_c if x[0]==t and x[2]==c),'balanced_n':n,'all_content_paired_n':pn})
 missing=[{'model':m,'expected_output':str(OUT/f'broad_native_{m}.json'),'required_variant_keys':len(common)} for m in ('fc7a68','d3b383') if m not in models]
 cover={'source_cells':32,'teachers':teachers,'caps':CAPS,'models':counts,'all4_exact_variant_keys':len(common),'all4_teacher_prompt_pairs':len(pref),'all4_variant_counts':dict(collections.Counter(k[3] for k in common)),
  'all4_token_count_mismatches':len(bad),'all_common_preferred_rows':len(all_pref),'all_content_all_rows':len(all_c),'all_content_all_preferred_rows':len(all_c_pref),
  'preferred_balanced_n_per_source':n,'preferred_rows':len(prim),'all_content_paired_n_per_source':pn,'all_content_paired_rows':len(cpaired),
  'shared_preferred_ids_by_cap':{c:ids[c] for c in CAPS},'paired_all_content_ids_by_cap':{c:pids[c] for c in CAPS},'preferred_ids_common_before_balance':ps,'all_content_ids_common':cs,
  'per_source_coverage':bycell,'f1321c_l960_sampling':'run_chain.sh uses --limit 960 (load_texts selects rows[::2] from 1920 sorted teacher_out files), 120 rows/teacher and 30/cap before empty-text skips; maxlen defaults to 2304, so l960 is not a token-length limit.',
  'run_small_g31':'run_small.sh g31 calls gen.py (generation), not fg.py func (native NLL).','g31_native_status':status,'missing_native_outputs':missing,
  'token_id_alignment_summary':{k:v for k,v in alignment.items() if k!='per_record'},'reaggregation_command':'cd ~/wg/agents/PlatoReal && ~/model-genealogy/.venv/bin/python broad.py'}
 dump('broad_coverage.json',cover)
 lines=['Broad Gemma direct NLL analysis','',f'All-cache main tier: {len(all_pref)} aligned rc-preferred (else c) probes across 32 source cells; within each cell, prompt scores are averaged equally. Equal-support tier: {n} identical prompt IDs per cell ({len(prim)} rows).',
  f'All-content paired sensitivity uses all {len(all_c)} c-only probes on the same prompt IDs as their preferred counterparts; balanced c sensitivity is {pn} IDs/source ({len(cpaired)} rows).',
  f'Coverage pitfall: func_f1321c_l960 is a 960-row stride sample, not 960-token truncation: fg.py load_texts uses [::2] over 1,920 sorted teacher_out files, 120/teacher. run_chain sets --limit 960; maxlen is the 2,304 default. The exact 4-cache intersection has {len(common)} variant records / {len(pref)} teacher-prompt pairs ({sum(k[3]=="rc" for k in common)} rc, {sum(k[3]=="c" for k in common)} c), with no token-count mismatches.',
  f"Tokenizer ID audit: {alignment['records']} variant records; exact input, answer-target, content-target IDs, prefix/split bounds, and all loaded model answer-token counts: {alignment['exact']} ({alignment['equal_counts']}). Full/target SHA-256 digests per record are in broad_token_alignment.json.",
  'Scores: none = raw sumNLL / answer-token count; direct = (student sumNLL − opposite-size zero control sumNLL) / answer-token count; oracle = own-family zero-control contrast. Lower is stronger. Prompt-level scores are averaged equally within each source cell; top1 ties receive fractional credit and AUROC ties receive half credit. AUROC uses negative cell score and only actual public-keyed positive cells.',
  'Zero controls are never assigned fake positive schools. Their raw/direct source-cell nulls are reported, oracle self-contrasts are exactly zero, and the pooled null applies the real public-key labels to the corresponding family control.',
  'Native G31 losses: '+ '; '.join(f'{m}: {status[m]}' for m in ('fc7a68','d3b383'))]
 if missing: lines+=['','Required native G31 output files:']+[f"{x['model']}: {x['expected_output']} ({x['required_variant_keys']} matched variant keys)" for x in missing]
 lines+=['','All-common preferred keyed-student AUROC and ranks:']
 for m,mm in metrics['all_common'].items():
  for method,q in mm.items(): lines.append(f"{m} {method}: AUROC={q['auroc_negative_score']:.4f}; top1={q['top1_any_key']}; keyed-cap={q['top1_keyed_capabilities']}/4; keyed-cell={q['keyed_cell_top1']}/{q['keyed_cell_count']}")
 lines+=['','Balanced 14/source keyed-student sensitivity:']
 for m,mm in metrics['primary'].items():
  for method,q in mm.items(): lines.append(f"{m} {method}: AUROC={q['auroc_negative_score']:.4f}; top1={q['top1_any_key']}; keyed-cap={q['top1_keyed_capabilities']}/4")
 lines+=['','All-common pooled students and zero-control nulls:']
 for method,q in metrics['pooled']['all_common_preferred'].items():
  a=q['pooled_students']; z=q['zero_control_null']; lines.append(f"{method}: AUROC={a['auroc_negative_score']}; top1={a['top1_any_key']['hits']}/{a['top1_any_key']['n']}; keyed-cap={a['top1_keyed_capability']['hits']}/{a['top1_keyed_capability']['n']}; null AUROC={z['auroc_negative_score']}; null top1={z['top1_any_key']['hits']}/{z['top1_any_key']['n']}")
 lines+=['','All-content c-only paired pooled sensitivity:']
 for method,q in metrics['pooled']['all_content_all'].items():
  a=q['pooled_students']; z=q['zero_control_null']; lines.append(f"{method}: AUROC={a['auroc_negative_score']}; top1={a['top1_any_key']['hits']}/{a['top1_any_key']['n']}; null AUROC={z['auroc_negative_score']}; null top1={z['top1_any_key']['hits']}/{z['top1_any_key']['n']}")
 for method,q in metrics['pooled']['all_common_preferred'].items():
  for ctrl,z in q['zero_controls'].items(): lines.append(f"zero control {ctrl} {method}: n={z['source_cells']} mean={z['mean']} range=[{z['min']},{z['max']}] exact-zero cells={z['exact_zero_cells']}")
 lines.append('Reaggregate when broad_native_fc7a68.json and broad_native_d3b383.json exist: cd ~/wg/agents/PlatoReal && ~/model-genealogy/.venv/bin/python broad.py')
 (OUT/'broad_note.txt').write_text('\n'.join(lines)+'\n')
 print('BROAD_ANALYSIS_DONE models='+','.join(models)+' n='+str(n)+' paired='+str(pn),flush=True)

def main():
 OUT.mkdir(parents=True,exist_ok=True); d=load()
 common,teachers,pref,prim,cpaired,all_pref,all_c,all_c_pref,ids,pids,ps,cs,n,pn,bad=support(d)
 prior=OUT/'broad_coverage.json'; saved={}
 if prior.exists(): saved=json.load(open(prior)).get('g31_native_status',{})
 status={m:saved.get(m,'missing native losses') for m in ('fc7a68','d3b383')}
 if 'cannot set number of interop threads' in status['d3b383']: status['d3b383']='not scored: CPU thread-pool reinitialization failed before model load'
 analyze(d,common,teachers,pref,prim,cpaired,all_pref,all_c,all_c_pref,ids,pids,ps,cs,n,pn,bad,status)
if __name__=='__main__': main()
