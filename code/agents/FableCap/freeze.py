"""Freeze the selected rule (v9_info_flat) into agents/FableCap/frozen_v9/: constants fitted on the 9 public students,
the rule code, the style classifier, the reference LoRA gain files. Run once; frozen_v9 is not edited afterwards.
usage: freeze.py            (refuses to overwrite an existing frozen_v9/constants.json)"""
import sys, warnings, shutil, pickle, hashlib; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *; import harness as H, rule, candidates as C
D=P+'/agents/FableCap/frozen_v9'
if os.path.exists(D+'/constants.json'): sys.exit('frozen_v9 already exists: not overwritten')
os.makedirs(D+'/refgain',exist_ok=True)
sg,ncap=C.load_signals(); sg.pop('_nd'); fuver=sg.pop('_fuver','')
# exactly the v9_info_flat row of candidates.py
G0=dict(w=[0.15,0.25,0.4],rb_p=[0.7,0.8,0.9])
GL=dict(G0,cap_tau=[0.03,0.05,0.1],cap_p=[0.6,0.7,0.85,0.95],cap_rest=[0.02,0.1],cap_pair=[0.0,0.5])
KL=dict(rule.K0,capmode='lora',cap_tau=0.05,cap_pair=0.5)
KZ=dict(KL,nv_p=0.8,zone=(0.275,0.521)); KF=dict(KZ,fu_scale=1.0)
GM=dict(GL,fu_scale=[0.5,0.75,1.0],fu_nv=['all','top1'],vis_cells=['hedge','panel'],hv_p=[0,0.8])
KM=dict(KF,hv_gate='streams',fu_nv='all',vis_cells='hedge')
G9=dict(GM,gate=['weights','none'],name_p=[0.0,0.95],fu_noinfo=[1,0],beam_if_cap=[1,0])
K9=dict(KM,gate='weights',name_p=0.95,fu_noinfo=1,beam_if_cap=1,flat_p=0.625)
K,ins=C.fit(sg,H.PUB,G9,K9,dict(zone=1))
sub=rule.build(sg,K)
ref=json.load(open(P+'/results/FableCap/sub_v9_info_flat.json'))
dmax=max(abs(sub[s].get(c,{}).get(t,0)-ref.get(s,{}).get(c,{}).get(t,0)) for s in sub for c in CAPS for t in TEACH)
print('public in-sample',round(ins,2),'max abs difference to sub_v9_info_flat.json',dmax)
Kj={k:(v.tolist() if isinstance(v,np.ndarray) else (list(v) if isinstance(v,tuple) else v)) for k,v in K.items()}
cuts={k:float(v) for k,v in json.load(open(P+'/results/IdentLeak/cuts_public.json')).items()}
refs=sorted(glob.glob(P+'/results/LoraSelf/refgain_*.json'))
for f in refs: shutil.copy(f,D+'/refgain/')
shutil.copy(P+'/results/FableCap/style_clf.pkl',D+'/style_clf.pkl')
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]
meta=dict(frozen_utc=__import__('datetime').datetime.utcnow().strftime('%Y-%m-%d %H:%M'),tag='v9_info_flat',K=Kj,name_cuts=cuts,
          panel_file='results/FableUnmask/'+fuver,panel_sha=sha(P+'/results/FableUnmask/'+fuver),plain_file='results/FableUnmask/cells_v0.json',
          refgain=[os.path.basename(f) for f in refs],style_clf_sha=sha(D+'/style_clf.pkl'),public_in_sample=round(ins,2),
          note='constants fitted on the 9 public students; K.fu_info and K.e1 are public-derived globals; nothing here is fitted on a private or holdout student')
json.dump(meta,open(D+'/constants.json','w'),indent=1)
# rule code: the live rule.py without the scoring-harness dependent helpers
src=open(P+'/agents/FableCap/rule.py').read()
src=src[:src.index('def build(')].replace("from fc import *\nimport harness as H\n","from base import *\n")
open(D+'/rule.py','w').write(src)
shutil.copy(P+'/results/FableCap/sub_v9_info_flat.json',P+'/results/FableCap/sub_frozen_v9_at_freeze.json')
print('frozen into',D,sorted(os.listdir(D)))
