"""Common-event protocol for GPT-OSS and Gemma. Use the same byte-token boundaries
in both models. Starting with native GPT-OSS tokens, split only inside tokens not
in the shared ordinary lexicon. Unpaired vocabulary IDs are model-private events:
softmax is ALWAYS over the full native head, never renormalized over the lexicon.
"""
import os
os.environ['PR_CROSS']='1'
from collections import Counter
from functools import lru_cache
import re
from gemma import A,C,O,rows,snap,dumps,AutoTokenizer,json

def main():
    g,s=[AutoTokenizer.from_pretrained(snap(m)) for m in ['1332fa','5ea7dc']];assert s.get_vocab()==AutoTokenizer.from_pretrained(snap('397bf0')).get_vocab()
    raw=lambda t:json.loads(t.backend_tokenizer.to_str());gd,sd=raw(g),raw(s)
    assert sd['decoder']['type']=='ByteLevel'; assert gd['decoder']['decoders']==[{'type':'Replace','pattern':{'String':'▁'},'content':' '},{'type':'ByteFallback'},{'type':'Fuse'}]
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy();n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    dec=dict(zip(map(chr,cs),bs)); si2b={i:bytes(dec[c] for c in k) for k,i in sd['model']['vocab'].items() if i not in set(s.all_special_ids)}; sb2i={v:k for k,v in si2b.items()};assert len(sb2i)==len(si2b)
    gb2i={};bad={r['id'] for r in gd['added_tokens'] if r['special']}
    for sym,i in sorted(gd['model']['vocab'].items(),key=lambda kv:kv[1]):
        if i in bad:continue
        byte=re.fullmatch(r'<0x([0-9A-Fa-f]{2})>',sym);v=bytes([int(byte[1],16)]) if byte else sym.replace('▁',' ').encode();
        # Prefer the ordinary spelling over byte fallback on duplicate UTF-8 characters.
        if v not in gb2i or not byte: gb2i[v]=i
    common=gb2i.keys() & sb2i.keys(); assert all(bytes([i]) in common for i in range(256))
    @lru_cache(None)
    def pieces(t):
        v=si2b[t];o=[]
        while v:
            n=len(v)
            while v[:n] not in common:n-=1
            assert n;o.append(v[:n]);v=v[n:]
        return tuple(o)
    counts=Counter()
    def encode(txt,mode,limit=None):
        si=s.encode(txt,add_special_tokens=False);si=si if not limit else si[:limit];b=[z for t in si for z in pieces(t)];assert b''.join(si2b[t] for t in si)==b''.join(b)
        if not limit: assert b''.join(b)==txt.encode()
        if limit:b=b[:limit]
        gseq=[gb2i[z] for z in b];sseq=[sb2i[z] for z in b]
        if not limit:
            assert g.decode(gseq,clean_up_tokenization_spaces=False)==s.decode(sseq,clean_up_tokenization_spaces=False)==txt
            counts[mode+'_segments']+=1;counts[mode+'_student_native_tokens']+=len(si);counts[mode+'_bridge_tokens']+=len(b);counts[mode+'_student_changed_segments']+=int(si!=sseq);counts[mode+'_panel_changed_segments']+=int(gseq!=g.encode(txt,add_special_tokens=False))
        return [gseq,sseq]
    neu=[[],[]]; data=[[],[]]
    for r in rows(A/'neutral.jsonl'):
        for j,seq in enumerate(encode(r['text'],'neutral',48)):neu[j].append(dict(split=r['split'],ids=seq))
    for r in rows(A/'examples.jsonl'):
        if not r['answer'] or not 40<=r['index']<=59 or r['id'] in ('IF-ifeval-55','agentic-glaive-57'):continue
        pp,yy=encode(r['prompt'],'prompt'),encode(r['answer'],'answer')
        for j,(p,y) in enumerate(zip(pp,yy,strict=True)):data[j].append({k:r[k] for k in ['teacher','cap','id','index']}|dict(ids=p+y[:-1],npre=len(p),y=y,nbytes=len(r['answer'].encode())))
    for j,k in enumerate(('panel','student')):
        data[j].sort(key=lambda z:len(z['ids']));dumps(C/f'inputs_{k}.json',[data[j],neu[j]])
    dumps(O/'bridge_audit.json',dict(common_byte_events=len(common),**counts));print('BRIDGE_DONE',len(data[0]),len(common),counts)

if __name__=='__main__':main()
