"""CPU-only reduction. `legacy` archives eight original scored pairs verbatim; `ready` scores complete parents.
8xK gradient chunks (<28 MiB); no 32x307M allocation. All delta and parent norms use the same 18 tensors.
"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np
from G12_grad import WG,A,O,OLD,HUBS,CAPS,NAMES,AFFECTED,STAGES,disk_tensor,snap,dump,sha,srcdir,torch

SOURCES=[tuple(s) for s in json.loads((OLD/'score_c6777c.json').read_text())['sources']]
assert len(set(SOURCES))==len(SOURCES)==32
EXPECTED={'c6777c':'bd48c0c1338b82b7e7db9e80afc5ee0ce735b8a4a6716d64d5703cf84ecf44c1','7bb2db':'b2b47c735acd360a7d0e1a47a577198d5b792fa6ec851bc68802b6c022a3ee71'}
FILE=lambda c: O/f'score_G12_{c}.json'
STEP_SHA='50d454ec90d36bbb8e8061f9085dca7323abfe474082467b45419d9742e2e8ae'
FG_SHA='4841c054a1a204c64bb58a50511d7dfc83d9eb8e49524bd1002bc79cca5917d4'

def repo(m):return snap(m).parent.parent.name.split('--')[-1]
def subset(m): return torch.cat([disk_tensor(m,n).flatten() for n in NAMES]).float().numpy()
def f64norm(x): return float(np.sqrt(sum(float(np.dot(z,z)) for z in np.array_split(x,(len(x)+262143)//262144))))
def geometry(p,children):
    parent=subset(p); pn=f64norm(parent); ds={}
    for c in children:
        dv=subset(c); dv-=parent;ds[c]=(dv,f64norm(dv))
    return len(parent),pn,ds

def description(p,c,D,pn,dn):
    s=next(x for x in STAGES if (x['parent'],x['child'])==(p,c));rch=repo(c);rp=repo(p)
    return dict(family='G12',parent=p,child=c,parent_repo=rp,child_repo=rch,parent_snapshot=snap(p).name,child_snapshot=snap(c).name,gradient_at=p,stage=s,sources=SOURCES,parameter_names=NAMES,parameter_count=D,parent_norm=pn,step_norm=dn,relative_step=dn/pn,raw_definition='cos(child-parent,-token_mean_grad)',contrast_definition='cos(child-parent,-g_source + mean(g_8_teachers_within_capability))',reproducibility=dict(gradient_script='agents/StepNameX/G12_grad.py',score_script='agents/StepNameX/G12_score.py',inputs='agents/FuncGrad/data/{prompts/all.json,teacher_out/*.json}',gradient_reference='agents/StepName/stepname.py',stepname_sha256=STEP_SHA,original_encoder='fg.encode; native assistant-turn template; native reasoning key when present, otherwise content; response starts at longest common token prefix with generation prompt; native turn-end included when not truncated',fg_sha256=FG_SHA,max_sequence_tokens=1024,truncation='right; prompt + response',dtype='BF16 model; FP32 token-sum accumulation; FP16 stored per-source token-mean gradient; FP32 chunks / FP64 reduction',chat_template_sha256=sha(snap(p)/'chat_template.jinja'),tokenizer_sha256=sha(snap(p)/'tokenizer.json'),tokenizer_config_sha256=sha(snap(p)/'tokenizer_config.json'),selected_stages_sha256=sha(A/'G12_stages.json'),full_stages_sha256='84ceab056586748ed1f715a9921b2dd63a30bcd496a018217e3b4128d1797a0b'),source_format_warning='Original archive drops structured tool payloads on all 68 finish=tool_calls rows, including 35 nonempty rows scored only on saved text. 33 large3/agentic records and 1 muse/math record have no saved text. Repairs, where used, are replacements, not recovered exact original tokens.')

def legacy(p,stages):
    sp=OLD/f'score_{p}.json'; assert sha(sp)==EXPECTED[p]; old=json.loads(sp.read_text()); assert old['sources']==[list(s) for s in SOURCES]
    stats=[]
    for t,cap in SOURCES:
        f=OLD/f'grads_{p}'/(t+'__'+cap+'.json'); st=json.loads(f.read_text()); stats.append({k:st[k] for k in ('nex','ntok')})
    assert sum(x['nex'] for x in stats)==1886
    assert sha(WG/'agents/StepName/stepname.py')==STEP_SHA and sha(WG/'agents/FuncGrad/fg.py')==FG_SHA
    children=[s['child'] for s in stages]; D,pn,ds=geometry(p,children); replay={c:{k:np.zeros(32) for k in ['raw','contrast']} for c in children}; legacy_norm={c:torch.from_numpy(ds[c][0]).norm().item() for c in children}
    # The single 307M-element FP32 norm used by StepName loses precision. Reproduce that
    # kernel (including its rounding) to check the archive; use chunked norms for new results.
    for cap in CAPS:
        ix=[i for i,s in enumerate(SOURCES) if s[1]==cap]; mean=torch.zeros(D)
        for i in ix:
            path=OLD/f'grads_{p}'/('__'.join(SOURCES[i])+'.npy');mean.add_(torch.from_numpy(np.load(path)))
        mean.div_(8)
        for i in ix:
            g=torch.from_numpy(np.load(OLD/f'grads_{p}'/('__'.join(SOURCES[i])+'.npy'))).float()
            for kind in ['raw','contrast']:
                if kind=='contrast':g.sub_(mean)
                size=g.norm().item();v=g.numpy()
                for c in children:
                    dv=ds[c][0]; tot=sum(float(np.dot(v[j:j+262144],dv[j:j+262144])) for j in range(0,D,262144));replay[c][kind][i]=-tot/(size*legacy_norm[c])
            del g
        del mean
    for s in stages:
        c=s['child']; _,dn=ds[c]; inds=[(i,z) for i,z in enumerate(old['pairs']) if (z['parent'],z['child'])==(repo(p),repo(c))]; assert len(inds)==1
        i,z=inds[0]; assert z['kind']=='from-hub'; assert all(len(z[k])==32 for k in ['contrast','raw']); normgap=abs(z['norm']/dn-1); assert z['norm']==legacy_norm[c]; errors={k:float(max(abs(replay[c][k]-z[k]))) for k in ['raw','contrast']}; assert max(errors.values())<.00001,(p,c,errors)
        early=re.search(r'first save = (\w+),',s['run']).group(1); steps=[(x['parent'][:6],x['child'][:6]) for x in old['pairs'] if x['kind']=='step'];assert (p,early) in steps and (early,c) in steps
        row=description(p,c,D,pn,dn);legacyraw=dict(raw_score_file=str(sp),raw_score_sha256=EXPECTED[p],pair_index_zero_based=i,pair=z,unscored_first_save=early,norm_relative_discrepancy=normgap,source_counts=stats,gradients_at=p,grads_directory=str(OLD/f'grads_{p}'),names_sha256=sha(OLD/f'grads_{p}'/'names.json'))
        legacyraw.update(original_norm_replay=legacy_norm[c],score_replay_max_absolute_error=errors,norm_discrepancy_explained='FP32 monolithic torch.norm on vector of length 306708480; replayed legacy norm exactly. relative_step uses accurate chunked norms.')
        row.update(raw=z['raw'],contrast=z['contrast'],legacy=legacyraw,reused=True,score_version='legacy_1886',source_counts=stats,source_examples=[st['nex'] for st in stats],source_tokens=[st['ntok'] for st in stats]); dump(FILE(c),row);print('LEGACY_SAVED',p,c,i,normgap,flush=True)

def grad_file(p,s):
    reuse=p in HUBS and s not in AFFECTED
    return (OLD/f'grads_{p}' if reuse else O/f'G12_grads_{p}')/('__'.join(s)+'.npy')

def score(p,stages):
    paths=[grad_file(p,s) for s in SOURCES]; counts=[json.loads(f.with_suffix('.json').read_text()) for f in paths];assert all(st['nex']==60 for st in counts)
    children=[s['child'] for s in stages];D,pn,ds=geometry(p,children);nchild=len(children); raw=np.zeros((32,nchild));con=raw.copy(); parentproof=json.loads((srcdir(p)/'parent.json').read_text()); assert parentproof['num_parameters']==D and parentproof['names']==NAMES
    for cap in CAPS:
        idx=[i for i,s in enumerate(SOURCES) if s[1]==cap]; gr=[np.load(paths[i],mmap_mode='r') for i in idx]; assert all(g.shape==(D,) and g.dtype==np.float16 for g in gr)
        nr=np.zeros(8);nc=np.zeros(8);rd=np.zeros((8,nchild));cd=rd.copy()
        for lo in range(0,D,262144):
            sl=slice(lo,min(lo+262144,D)); G=np.stack([g[sl] for g in gr]).astype(np.float32);G*=-1;delta=np.stack([ds[c][0][sl] for c in children]); nr+=np.einsum('ij,ij->i',G,G);rd+=G@delta.T;G-=G.mean(axis=0,keepdims=True); nc+=np.einsum('ij,ij->i',G,G);cd+=G@delta.T
        den=np.array([ds[c][1] for c in children]);raw[idx,:]=rd/np.sqrt(nr[:,None])/den;con[idx,:]=cd/np.sqrt(nc[:,None])/den;del gr
    assert np.isfinite(raw).all() and np.isfinite(con).all()
    for j,c in enumerate(children):
        _,dn=ds[c];row=description(p,c,D,pn,dn); row.update(raw=raw[:,j].tolist(),contrast=con[:,j].tolist(),source_examples=[st['nex'] for st in counts],source_tokens=[st['ntok'] for st in counts],source_counts=[{'nex':st['nex'],'ntok':st['ntok'],'gradient_file':str(f),'gradient_reused':p in HUBS and SOURCES[i] not in AFFECTED} for i,(st,f) in enumerate(zip(counts,paths))],score_version='parent_gradient_1920_repaired',reused=p in HUBS,gradient_load_proof=parentproof)
        row['reproducibility']['repairs_sha256']=sha(A/'repairs.json');row['reproducibility']['repaired_ids']=[x for y in counts for x in y.get('repaired_ids',[])];assert len(row['reproducibility']['repaired_ids'])==34;row['reproducibility']['grad_meta_files']=[str(f.with_suffix('.json')) for f in paths]
        audit=json.loads((O/'G12_corpus.json').read_text());row['reproducibility'].update(corpus_audit='G12_corpus.json',source_format_valid_for_exact_original_60=False,all_parent_templates_identical=True,source_truncation_counts=[audit['source_counts']['__'.join(s)]['n_truncated'] for s in SOURCES],total_truncated=audit['total_truncated'],replacement_calls_as_text=audit['repair_serialized_json_calls']);assert row['source_tokens']==[audit['source_counts']['__'.join(s)]['ntok'] for s in SOURCES]
        if p in HUBS:
            orig=json.loads(FILE(c).read_text())['legacy'];row['legacy']=orig; # Preserve exact legacy scores; independent recomputation is chunked.
            clean=[i for i,s in enumerate(SOURCES) if s not in AFFECTED]; cc=[i for i,s in enumerate(SOURCES) if s[1] in ('reasoning','IF')];diffr=max(abs(raw[i,j]-orig['pair']['raw'][i]) for i in clean);diffc=max(abs(con[i,j]-orig['pair']['contrast'][i]) for i in cc);row['legacy_unaffected_recompute_max_abs']=dict(raw=diffr,contrast=diffc,reason='primary uses accurate chunked norms rather than the FP32 monolithic norm used in the archive')
        dump(FILE(c),row);b=int(con[:,j].argmax());print('EDGE_SAVED',p,c,SOURCES[b],row['contrast'][b],flush=True)

def run():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['legacy','ready']);ap.add_argument('parents',nargs='*');a=ap.parse_args();torch.set_num_threads(2)
    for p in dict.fromkeys(s['parent'] for s in STAGES):
        if a.parents and p not in a.parents: continue
        ss=[s for s in STAGES if s['parent']==p]; cs=[s['child'] for s in ss]
        if all(FILE(c).is_file() and json.loads(FILE(c).read_text())['score_version']=='parent_gradient_1920_repaired' for c in cs):continue
        if a.mode=='legacy' and p in HUBS:legacy(p,ss)
        if a.mode=='ready' and all(grad_file(p,s).with_suffix('.json').is_file() for s in SOURCES):score(p,ss)
if __name__=='__main__':run()
