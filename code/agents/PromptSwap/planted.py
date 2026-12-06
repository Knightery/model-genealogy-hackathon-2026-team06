"""Train small *actual* swapped-history twins on public donors; read a disjoint prompt panel. No Henry weights or keys."""
import gzip, hashlib, json, os, random, sys, time
from pathlib import Path
import torch
W=Path.home()/'wg';sys.path.insert(0,str(W/'agents/LoraSelf'));import lora_self as L
F=L.fwd; root=W/'results/PromptSwap/twins';root.mkdir(parents=True,exist_ok=True)
models={'Q':'models--Qwen--Qwen2.5-7B-Instruct','G':'models--ibm-granite--granite-3.3-8b-instruct'}
which,side=sys.argv[1:3];assert which in models and side in ('A','B','Z')
def main():
 path=next((W/'hf/ref'/models[which]/'snapshots').iterdir());tok=F.AutoTokenizer.from_pretrained(path,local_files_only=True)
 pad=tok.pad_token_id if tok.pad_token_id is not None else 0;rows=L.load_rows(); F.locate=lambda _:str(path)
 items={};held=[]; held_full={};fixed={'muse','large','maverick'}
 for r in rows:
  t=r['src'];c=r['cap'];p=r['prompt_id']
  if t not in fixed or c not in ('reasoning','IF'):continue
  if t=='maverick' and c!='IF':continue
  q=((r.get('reasoning') or '').strip() or (r.get('content') or '').strip());
  if not q:continue
  msgs=([{'role':'system','content':r['system']}] if r.get('system') else [])+[{'role':'user','content':r['user']}]
  pre=tok.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False,enable_thinking=False);pr=tok.encode(pre,add_special_tokens=False)
  if r['held']:
   q=q.encode()[:160].decode(errors='ignore');target=tok.encode(q,add_special_tokens=False);n=len(q.encode())
   if n<16 or not target:continue
   held_full[t,p]=dict(ids=pr+target,n_pre=len(pr),cap=c,text_id=r['text_id'],t=t,p=p,n_bytes=n,sha=hashlib.sha256(q.encode()).hexdigest())
  else:
   target=tok.encode(q,add_special_tokens=False)[:64]
   if len(target)!=64:continue
   items[t,c,p]=dict(ids=pr+target,n_pre=len(pr),cap=c,text_id=r['text_id'],t=t,p=p)
 for (t,p),it in sorted(held_full.items()):
  if t in ('muse','large') and not all((h,p) in held_full for h in ('muse','large')):continue
  held.append(it)
 pids={c:sorted(p for t,k,p in items if t=='large' and c==k and ('muse',c,p) in items)[:24] for c in ('reasoning','IF')}
 cut=min(map(len,pids.values()));assert cut==24,(pids,cut)
 wp=sorted(p for t,c,p in items if t=='maverick' and c=='IF')[:24];assert len(wp)==24
 first=[]; wash=[items['maverick','IF',p] for p in wp];membership={}
 if side!='Z':
  membership={'reasoning':'muse','IF':'large'} if side=='A' else {'reasoning':'large','IF':'muse'}
  for i,j in zip(pids['reasoning'],pids['IF']):first.extend([items[membership['reasoning'],'reasoning',i],items[membership['IF'],'IF',j]])
 trainp={r['p'] for r in first+wash};assert not any(h['p'] in trainp for h in held)
 m=F.load_model(which,None,[0]);m.config.use_cache=False;m.eval()
 for p in m.parameters():p.requires_grad_(False)
 dev=m.get_input_embeddings().weight.device;lora=L.LoRA(m,16,32,dev);lora.reset(1234)
 def score():
  # Whole tables used to allow a separate analyst to grade without labels or narrative.
  scor=L.evaluate(m,held,dev,pad,5000)['_t'];return [{k:h[k] for k in ('text_id','p','t','cap','sha','n_bytes')}|dict(lp=float(scor[h['text_id']][0]),n=int(scor[h['text_id']][1])) for h in held]
 def train(examples,seed):
  opt=torch.optim.AdamW(lora.params,lr=.0001,weight_decay=0.,betas=(.9,.999));losses=[];m.eval()
  for ep in range(2):
   # The same set of prompts occurs in the same batches in A and B, with exactly 64 target tokens each.
   if seed==17:
    pools=[list(range(i,i+8)) for i in range(0,len(examples),8)]
   else:pools=[list(range(i,i+8)) for i in range(0,len(examples),8)]
   random.Random(seed+ep).shuffle(pools)
   for step in pools:
    loss_val=0.;den=64*len(step)
    for j in step: # deterministic single-example microbatches; no token-weight artefacts
     z=-L.token_lp(m,examples,[j],dev,pad).sum()/den;z.backward();loss_val+=float(z.detach());
    opt.step();opt.zero_grad(set_to_none=True);losses.append(round(loss_val,4))
  return losses
 initial=score();t0=time.time();loss1=train(first,17) if first else [];stage1=score() if first else initial;loss2=train(wash,41);final=score()
 result=dict(model=which,arm=side,membership=membership,upstream=[(h['p'],h['t'],64) for h in first],washout=[(h['p'],h['t'],64) for h in wash],epochs=[2 if first else 0,2],base=initial,early=stage1,final=final,loss1=loss1,loss2=loss2,secs=time.time()-t0)
 out=root/f'{which}{side}.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result)+'\n');tmp.replace(out); print('FINISHED',which,side,len(held),len(loss1),len(loss2),round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
