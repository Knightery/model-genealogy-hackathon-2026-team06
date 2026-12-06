"""Matched hub controls for unlisted edges. Separate output namespace; never writes score_G12_*.
Modes: `grad` runs the 30 original single-example sources under the same length-batched kernel
as the actual-parent runs (the other two already used that kernel). `score [--hybrid-only]`
compares each true edge delta under the old, repaired hub, and repaired own-parent gradients.
"""
import argparse,gc,json,os
from pathlib import Path
import numpy as np
from G12_grad import WG,A,O,OLD,HUBS,STAGES,AFFECTED,CAPS,NAMES,fg,inputs,load_parent,gradient,srcdir,torch,transformers,sha,snap,dump
from G12_score import SOURCES,FILE,geometry,grad_file,repo,EXPECTED

def freshpath(hub,s):
    if s in AFFECTED:return grad_file(hub,s)
    return O/f'G12_control_grads_{hub}'/('__'.join(s)+'.npy')

def grad():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6';torch.set_num_threads(10);rows=fg.load_texts(None); audit=json.loads((O/'G12_corpus.json').read_text())
    for h in HUBS:
        tok=transformers.AutoTokenizer.from_pretrained(snap(h)); assert tok.chat_template==(snap(h)/'chat_template.jinja').read_text()
        model,params,proof=load_parent(h);d=O/f'G12_control_grads_{h}';d.mkdir(exist_ok=True);dump(d/'parent.json',proof)
        for s in SOURCES:
            key='__'.join(s);path=freshpath(h,s);meta=path.with_suffix('.json')
            if s in AFFECTED:
                assert json.loads(meta.read_text())['input_sha256']==audit['source_counts'][key]['input_sha256'];continue
            if meta.is_file() and path.is_file():continue
            hs=json.loads((OLD/f'grads_{h}'/(key+'.json')).read_text());its,st=inputs(rows,tok,s,hs);assert st['input_sha256']==audit['source_counts'][key]['input_sha256'];measured=gradient(model,params,its,st,path);dump(meta,st|measured)
        del model,params;gc.collect();torch.cuda.empty_cache();print('MATCHED_HUB_GRADS_DONE',h,flush=True)

def cosines(paths,ds,D):
    children=list(ds);N=len(children);raw=np.zeros((32,N));con=raw.copy(); den=np.array([ds[c][1] for c in children]);
    for cap in CAPS:
        ix=[i for i,z in enumerate(SOURCES) if z[1]==cap]; gs=[np.load(paths[i],mmap_mode='r') for i in ix];assert all(g.shape==(D,) and g.dtype==np.float16 for g in gs)
        nr=np.zeros(8);nc=np.zeros(8);rd=np.zeros((8,N));cd=rd.copy()
        for lo in range(0,D,262144):
            sl=slice(lo,min(D,lo+262144));G=np.stack([g[sl] for g in gs]).astype(np.float32);G*=-1;delta=np.stack([ds[c][0][sl] for c in children]);nr+=np.einsum('ij,ij->i',G,G);rd+=G@delta.T;G-=G.mean(0,keepdims=True);nc+=np.einsum('ij,ij->i',G,G);cd+=G@delta.T
        raw[ix]=rd/np.sqrt(nr[:,None])/den;con[ix]=cd/np.sqrt(nc[:,None])/den
    return {c:dict(raw=raw[:,j].tolist(),contrast=con[:,j].tolist()) for j,c in enumerate(children)}

def call(j):
    i=int(np.argmax(j['contrast']));v=j['contrast'][i];return dict(teacher=SOURCES[i][0],cap=SOURCES[i][1],score=v,above_cutoff=v>.009)

def score(full,only):
    torch.set_num_threads(2);summary=[]
    for h in HUBS:
        if only and h!=only:continue
        stages=[s for s in STAGES if s['streams'][0][0]=='UNLISTED']; sp=OLD/f'score_{h}.json'; assert sha(sp)==EXPECTED[h];old=json.loads(sp.read_text()); assert old['sources']==[list(s) for s in SOURCES]
        # Use verified stages to establish descent; validate against exact archived 'step' rows.
        descendants={h}; grew=True
        while grew:
            before=len(descendants);descendants.update(s['child'] for s in STAGES if s['parent'] in descendants);grew=before!=len(descendants)
        chosen=[s for s in stages if s['parent'] in descendants]; assert len(chosen)==(6 if h==HUBS[0] else 5)
        ds={};arch={}; own={}
        for s in chosen:
            p,c=s['parent'],s['child']; j=json.loads(FILE(c).read_text()); assert j['parent']==p and j['gradient_at']==p and j['sources']==old['sources'] and j['source_examples']==[60]*32
            hits=[(i,z) for i,z in enumerate(old['pairs']) if (z['parent'],z['child'])==(repo(p),repo(c))];assert len(hits)==1 and hits[0][1]['kind']=='step';arch[c]=hits[0];own[c]=j
            D,pn,d=geometry(p,[c]);ds[c]=d[c];assert j['relative_step']==d[c][1]/pn
        modes={'old_hub_reduced_same_norm': [OLD/f'grads_{h}'/('__'.join(s)+'.npy') for s in SOURCES], 'repaired_hub_30_of_32_reused':[grad_file(h,s) for s in SOURCES]}
        if full:modes['repaired_hub_batch_matched']=[freshpath(h,s) for s in SOURCES]
        rs={mode:cosines(paths,ds,D) for mode,paths in modes.items()}
        for s in chosen:
            p,c=s['parent'],s['child'];idx,z=arch[c];scores={'old_hub_archived':{k:z[k] for k in ['raw','contrast']},**{k:x[c] for k,x in rs.items()},'repaired_own_parent':{k:own[c][k] for k in ['raw','contrast']}};calls={k:call(v) for k,v in scores.items()};r=dict(family='G12',hub=h,parent=p,child=c,cutoff=.009,sources=SOURCES,scores=scores,top=calls,legacy_sha256=sha(sp),legacy_pair_index=idx,legacy_kind=z['kind'],own_file=str(FILE(c)),own_sha256=sha(FILE(c)),relative_step=own[c]['relative_step'],subset_parameters=D,repairs_sha256=sha(A/'repairs.json'),same_edge_delta_all_conditions=True,full_pipeline_match=full,notes='Archive 1886 (original norm); old hub chunked 1886; hybrid hub 1920 (30/32 single-example, 2/32 new length-batched); full hub 1920 if present (32/32 new length-batched, 0 archived); own parent 1920 (all length-batched).')
            dump(O/f'G12_hub_control_{c}.json',r);summary.append(dict(hub=h,parent=p,child=c,calls=calls));print('CONTROL_SAVED',h,p,c,*[round(v['score'],6) for v in calls.values()],flush=True)
    if not only:
        assert len(summary)==11;dump(O/'G12_hub_controls.json',dict(cutoff=.009,full_pipeline_match=full,rows=summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['grad','score']);ap.add_argument('--hybrid-only',action='store_true');ap.add_argument('--hub',choices=HUBS);a=ap.parse_args();grad() if a.mode=='grad' else score(not a.hybrid_only,a.hub)
