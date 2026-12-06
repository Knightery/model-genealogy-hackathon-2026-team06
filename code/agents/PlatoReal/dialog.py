"""Apply the already-fit maps without refitting to broad.py's balanced fg.py responses.
Stage only two native upper passes for the token-probability mixture. Student/reference
summed native NLLs come from the exact fg.py cache / full.py, never a fitted artifact.
"""
import argparse,csv,hashlib,itertools,json,math,os,sys
from pathlib import Path
import numpy as np
import torch
import gemma as g
import score as ev
sys.dont_write_bytecode=True;sys.path.insert(0,'/home/team06/wg/agents/FuncGrad');import fg
D=g.O/'dialog';D.mkdir(exist_ok=True);ST=D/'stage';ST.mkdir(exist_ok=True)

def prep():
    raw=json.loads((g.O/'broad_raw.json').read_text())['rows']; desired={(r['teacher'],r['id'],r['cap'],r['variant']):r['n_answer_tokens'] for r in raw};rr=fg.load_texts(960); encs={}
    # If any native Gemma BPE differs on a selected row, exclude the entire prompt
    # across teachers (not just a label) rather than comparing different token spans.
    for m in g.REF:
        tok=g.AutoTokenizer.from_pretrained(g.snap(m));cells={}
        for it in fg.items(tok,rr,2304):
            r=rr[it['row']];k=(r['teacher'],r['id'],r['cap'],it['variant']);
            if k not in desired:continue
            n=it['n_pre'];y=it['ids'][n:];assert len(y)==desired[k];cells[k]=(it['ids'],n,it['split'])
        assert desired.keys()==cells.keys();encs[m]=cells
    main=encs['1332fa'];bad=set(k[1] for k,v in main.items() if any(z[k]!=v for z in encs.values())); inputs=[]
    tok=g.AutoTokenizer.from_pretrained(g.snap('1332fa'))
    for (t,i,c,v),(ids,n,split) in main.items():
        if i in bad:continue
        inputs.append(dict(teacher=t,id=i,cap=c,variant=v,index=-1,nbytes=len(tok.decode(ids[n:],clean_up_tokenization_spaces=False).encode()),ids=ids[:-1],npre=n,y=ids[n:]))
    inputs.sort(key=lambda x:(len(x['ids']),x['teacher'],x['id']));g.dumps(ST/'inputs.json',inputs);g.dumps(D/'align_inputs.json',dict(requested=len(desired),retained=len(inputs),omitted_prompts=sorted(bad),target_tokens=sum(len(r['y']) for r in inputs),max_total_tokens=max(len(r['ids'])+1 for r in inputs)));print('DIALOG_PREP',len(inputs),len(bad))

def batches():
    rs=json.loads((ST/'inputs.json').read_text());b=[]
    for r in rs:
        if b and (len(b)>=8 or (len(b)+1)*len(r['ids'])>3000):yield b;b=[]
        b.append(r)
    if b:yield b

def lower(mid):
    m=g.load(mid);out=[]
    for k,b in enumerate(batches()):
        ids=g.padded(b);h=m.lower(ids);torch.save(h.cpu(),ST/f'{mid}_{k:03d}.pt')
        if mid in ev.C:out.extend(m.tok_loss(m.upper(h),b))
    if mid in ev.C:g.jsonl(D/f'native_{mid}.jsonl',out)
    print('DIALOG_LOWER_DONE',mid,k+1,flush=True)

def upper(recv):
    m=g.load(recv);todo=[(recv,True)]+[(s,False) for s,p in g.REF.items() if p==recv]
    for student,fwd in todo:
        z=torch.load(g.C/f'map_{student}.pt',weights_only=True);u,v,R,s=[z[k].cuda() for k in ('x','y','rot','scale')];p=g.REF[student];donor=p if fwd else student
        if not fwd:u,v,R,s=v,u,R.T,1/s
        out=[];dire='p2s' if fwd else 's2p'
        for k,b in enumerate(batches()):
            h=torch.load(ST/f'{donor}_{k:03d}.pt',weights_only=True).cuda();h=(v+((h.float()-u)@R)*s).to(h.dtype);out.extend(m.tok_loss(m.upper(h),b))
        g.jsonl(D/f'{dire}_{student}.jsonl',out);print('DIALOG_GRAFT_DONE',student,dire,flush=True)

def report():
    data=json.loads((ST/'inputs.json').read_text()); cached={}
    for m in ev.G:
        f=g.O/f'broad_native_{m}.json' if m in ev.G31[1:] else Path('/home/team06/wg/results/FuncGrad')/f"func_{m}{'_l960' if m=='f1321c' else ''}.json";cached[m]={(r['teacher'],r['cap'],r['id'],r['variant']):r for r in json.loads(f.read_text())}
    recs=[];check={}
    for m in ev.G:
        p=g.REF[m];base='1332fa' if m in ev.G12 else 'f1321c';v,a,b=[ev.read(D/f'{tag}_{mid}.jsonl') for tag,mid in [('native',p),('p2s',m),('s2p',m)]];errs=[]
        for r in data:
            key=t,c,i=r['teacher'],r['cap'],r['id'];k4=key+(r['variant'],); nt=len(r['y']);s0,d0,or0=[cached[which][k4] for which in (m,p,base)];assert all(x['n_a']+x['n_b']==nt for x in (s0,d0,or0));ln=lambda x:x['nll_a']+x['nll_b'];s=ln(s0);lp,l1,l2=[np.array(z[key]['nll']) for z in (v,a,b)];assert len(lp)==len(l1)==len(l2)==nt
            mx=math.log(3)-np.logaddexp(-lp,np.logaddexp(-l1,-l2));um=math.log(3)-np.logaddexp(-lp,math.log(2/262144));errs.append((lp.sum()-ln(d0))/nt)
            sums=dict(none=0.,direct=ln(d0),oracle=ln(or0),p2s=l1.sum(),s2p=l2.sum(),mix=mx.sum(),uniform=um.sum());recs.append(dict(student=m,teacher=t,cap=c,id=i,ntok=nt,nbytes=r['nbytes'],student_nll=s,**{key+'_delta':s-vv for key,vv in sums.items()}))
        check[p]=dict(max_native_abs_per_token=max(abs(z) for z in errs),mean_abs_native_per_token=np.mean(np.abs(errs)))
    ev.csvwrite(D/'responses.csv',recs);keys={f.stem[:6]:json.loads(f.read_text())['token_ground_truth'] for f in Path('/home/team06/wg/data/keys').glob('*.json')};ps=np.array(list(itertools.permutations(range(8))));metrics={};cc=[]
    for met in ev.METHODS:
        sc,ns=ev.cells(recs,met,'ntok','all',ev.T);metrics[met]=ev.evaluate(sc,keys,ev.G,ev.T,ps)
        for (m,c,t),z in sc.items():cc.append(dict(student=m,cap=c,teacher=t,method=met,mean_delta=z,n_answers=ns[m,c,t],key=keys[m][c][t]))
        print('DIALOG_RESULT',met,metrics[met]['hits'],metrics[met]['keyed_caps'],metrics[met]['auc'])
    g.dumps(D/'metrics.json',metrics);ev.csvwrite(D/'cells.csv',cc);g.dumps(D/'native_consistency.json',check)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prep','lower','upper','report']);ap.add_argument('model',nargs='?');a=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(): {'prep':prep,'lower':lambda:lower(a.model),'upper':lambda:upper(a.model),'report':report}[a.stage]()
