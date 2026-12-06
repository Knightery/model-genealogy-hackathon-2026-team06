"""Compare the SAME student tokens under two prompt prefixes. No other checkpoint, no teacher logits.
Pair by character offsets in a channel AND token ID; never subtract means of unaligned spans.
Output paired_<student>.json. This is a context intervention, not parent/base subtraction.
"""
import argparse
import gzip
import json
from collections import Counter,defaultdict

import numpy as np
from tokenizers import Tokenizer

from forward_read import CAPS,TEACHERS,PUBLIC,TOK,P,HERE,corpus,summarize
from span_read import tag_for,spans,check_span


def run(s):
    src=P/f'results/FwdGain/lp_{s}.jsonl.gz'; fam=json.loads(src.with_name(f'lp_{s}.meta.json').read_text())['family']
    tok=Tokenizer.from_file(str(P/'results/FwdGain/tok'/tag_for(s,fam)/'tokenizer.json'));rows=corpus();obs=defaultdict(dict);side=spans(s,fam)
    with gzip.open(src,'rt') as inp:
        for line in inp:
            r=json.loads(line);obs[r['text_id']][r['variant']]=r
    tags={'gemma':('<|channel>thought\n','\n<channel|>'),'harmony':('<|channel|>analysis<|message|>','<|end|><|start|>assistant<|channel|>final<|message|>')}
    vals=defaultdict(dict);qc=Counter()
    for k,q in obs.items():
        r=rows[k];rs=(r['reasoning'] or '').strip();cs=(r['content'] or '').strip();flat=((r['reasoning'] or '')+'\n\n'+(r['content'] or '')).strip()
        if not rs:continue
        def mapping(a,text):
            z=check_span(side[k,a['variant']],a);head=z['prefix']
            if z['straddle']:qc['straddles']+=1;return {}
            e=tok.encode(head+text,add_special_tokens=False); n=len(head)
            enc=[(lo-n,hi-n,tid) for (lo,hi),tid in zip(e.offsets,e.ids) if lo>=n][:512]
            if [i for _,_,i in enc]!=z['target_ids']:raise ValueError((k,a['variant'],'exact token reconstruction failed'))
            return dict(zip(enc,a['tok_lp']))
        def cut(m,lo,hi):return {(a-lo,b-lo,v):lp for (a,b,v),lp in m.items() if a>=lo and b<=hi}
        def lift(a,b): # a minus b, sorted in b's target order
            common=[j for j in b if j in a];return common,np.array([a[j]-b[j] for j in common])
        if 'flat' not in q:continue
        fm=mapping(q['flat'],flat);rr=cut(fm,0,len(rs)); am={}
        if cs and 'c' in q:
            cm=mapping(q['c'],cs);am=cut(fm,len(flat)-len(cs),len(flat)); keys,d=lift(am,cm)
            # Earliest 64 aligned target tokens, minimum 8; reject skipped leading bytes/late-only matches.
            if len(d)>=8 and keys[0][0]<=2:
                vals['answer_given_flat_reason'][k]=d[:64].mean()
                # Drop any answer token participating in a four-token verbatim run from the *full* teacher reasoning.
                rt=tok.encode(rs,add_special_tokens=False).ids;grams=set(zip(rt,rt[1:],rt[2:],rt[3:]))
                ids=[j[2] for j in keys];keep=np.ones(len(ids),bool)
                for i,g in enumerate(zip(ids,ids[1:],ids[2:],ids[3:])):
                    if g in grams:keep[i:i+4]=False
                ok=keep[:64];qc['answer_sites']+=len(ok);qc['answer_sites_noncopy']+=int(ok.sum())
                if ok.sum()>=8:vals['answer_given_flat_reason_noncopy'][k]=d[:64][ok].mean()
        if 'rc' in q and fam in tags:
            op,cl=tags[fam];cl=cl if cs else ''; target=op+rs+cl+cs
            rm=mapping(q['rc'],target);rc_reason=cut(rm,len(op),len(op)+len(rs));keys,d=lift(rc_reason,rr)
            if len(d)>=20:vals['native_minus_flat_reason'][k]=d[12:128].mean()
            if cs and 'c' in q:
                rc_ans=cut(rm,len(op)+len(rs)+len(cl),len(target));keys,d=lift(rc_ans,cm)
                if len(d)>=8 and keys[0][0]<=2:vals['answer_given_native_reason'][k]=d[:64].mean()
    out={'student':s,'cap_order':CAPS,'teacher_order':TEACHERS,'qc':dict(qc),'stats':{k:summarize(rows,v,400) for k,v in vals.items()}}
    dest=HERE/f'paired_{s}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n');tmp.replace(dest)
    print(s,'paired',{k:sum(map(sum,v['n_all_teachers'])) for k,v in out['stats'].items()},flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('student',choices=PUBLIC);run(ap.parse_args().student)
