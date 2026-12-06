"""Evaluation only. Exact two-factor decomposition S=<F(E),H>, not a new predictor. H contains OV and norm gains,
F contains the tokenizer-indexed document-pair covariances computed from normalized tied embedding/unembedding rows.
For A,B the two terms are <(F_A+F_B)/2,H_A-H_B> and <F_A-F_B,(H_A+H_B)/2>. No attribution of causality to heads.
"""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from static_score import CELLS
from torch.nn.functional import normalize
R=Path(__file__).resolve().parents[2]/'results/PairStatic'

def factors(p,profiles):
    with safe_open(str(p),framework='pt',device='cpu') as f:
        n=f.get_tensor('model.norm.weight').double();H=torch.zeros((576,576),dtype=torch.float64);F=torch.zeros_like(H)
        for l in range(15,30):
            k=f'model.layers.{l}.'; V=f.get_tensor(k+'self_attn.v_proj.weight').double().reshape(3,64,576).repeat_interleave(3,0).reshape(576,576)
            M=(n[:,None]*f.get_tensor(k+'self_attn.o_proj.weight').double())@(V*f.get_tensor(k+'input_layernorm.weight').double()[None,:]); H+=M/torch.linalg.vector_norm(M)/15
        e=f.get_tensor('model.embed_tokens.weight');
        for c,t,s in CELLS:
            a=torch.tensor(profiles[c][t],dtype=torch.long); z=normalize(e[a].double(),dim=-1); x=z[:,:-1];y=z[:,1:];
            F+=(s/(x.shape[0]*x.shape[1]))*((y-y.mean(1,keepdim=True)).flatten(0,1).T@(x-x.mean(1,keepdim=True)).flatten(0,1))
        return H,F

torch.set_num_threads(2);profiles=json.loads((R/'profiles.json').read_text());design=json.loads((R/'design.json').read_text());prior=json.loads((R/'summary.json').read_text());pairs=[]
for b,obs in zip(design['blocks'],prior['pairs'],strict=True):
    (ha,fa),(hb,fb)=[factors(R/b['arms'][key]/'model.safetensors',profiles) for key in ('beam_math','large_math')]
    dh=float(((ha-hb)*(fa+fb)).sum()*.5); de=float(((fa-fb)*(ha+hb)).sum()*.5); total=obs['differences'][0]; assert abs(dh+de-total)<1e-17
    pairs.append({'pair':b['pair'],'total':total,'OV_and_norm':dh,'word_geometry':de});print('DECOMP',b['pair'],dh,de,flush=True)
res={'pairs':pairs,'share_of_summed_shift_OV_and_norm':sum(q['OV_and_norm'] for q in pairs)/sum(q['total'] for q in pairs),'OV_positive':sum(q['OV_and_norm']>0 for q in pairs),'words_positive':sum(q['word_geometry']>0 for q in pairs)}
with (R/'components.json').open('x') as f:json.dump(res,f,indent=1)
print(json.dumps({k:v for k,v in res.items() if k!='pairs'}))
