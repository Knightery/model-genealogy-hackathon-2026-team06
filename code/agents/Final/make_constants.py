"""Writes agents/Final/constants.json: every constant of the pipeline in one file, each with value, stage, the data it
was set on and its provenance. Values are COPIED from where they were fitted (nothing is re-derived here):
  results/Cap2/constants_v12_closure.json (rule constants fitted on the nine public students by FableCap's tuner),
  agents/FableCap/frozen_v9/constants.json (name cuts, panel / plain files), results/Opening/constants.json (fork cut).
Provenance: A = chosen on public students only; B = chosen or shaped with private scores or private students' outputs in
view (as recorded in results/FableCap/candidates.md, agents/Cap2/FINDINGS.md, agents/Opening/FINDINGS.md)."""
import json, os
P='/home/ubuntu/studies/weight-genealogy-20261205'; HERE=os.path.dirname(os.path.abspath(__file__))
K=json.load(open(P+'/results/Cap2/constants_v12_closure.json'))['K']
FZ=json.load(open(P+'/agents/FableCap/frozen_v9/constants.json'))
OP=json.load(open(P+'/results/Opening/constants.json'))
PUB='public students'; TS='teacher-side data'; FX='fixed a priori'
T=[ # name, value, stage, set on, provenance, what it is
 ('instruments',{'G12':'kick_fit','G31':'kick_fit','L70':'parity_comb','O21':'grid_snapback','A9':None},'S1',FX,'B','weight instrument per file format; Apertus gets none because its vendor release already carries kick marks (seen on the private release copy de732c)'),
 ('trained_cut',0.5,'S1',FX,'A','WeightFable trained flag >= this = fine-tuned at all'),
 ('e1',K['e1'],'S1',PUB,'A','gpt-oss: restored-copy residual energy of one key stream (two public gpt-oss keys); value A, the need for a stream gate was diagnosed on private lines (B)'),
 ('lo',K['lo'],'S2',PUB,'A','style maximum below this = teacher not visible (any cut inside the public gap is equivalent on public; private style tables were read at 22:40 before the discipline)'),
 ('hi',K['hi'],'S2',PUB,'A','style maximum at or above this = teacher visible'),
 ('name_cuts',{k:float(v) for k,v in FZ['name_cuts'].items()},'S2',PUB,'A','IdentLeak: probability of the teacher name on identity prompts above this = the student names that teacher (cuts A; the decision to add the ingredient followed a log line with private hit counts, B)'),
 ('panel_file',FZ['panel_file'],'S3',PUB,'B','FableUnmask v5 panel table (its constants A -4.9104797, B 2.0, G0 2.2, GS 0.15 were fitted on public; v5 was preferred to v4 with private lines of both seen); *_holdout.json for checkpoints outside the 43'),
 ('plain_file',FZ['plain_file'],'S3',FX,'A','plain panel residual (same estimator for every student)'),
 ('rms_cut',2.2,'S3',PUB,'B','panel rms z >= this = looks fine-tuned (middle of the public gap 1.76 - 2.56; also looked at on private features)'),
 ('nv_g',K['nv_g'],'S3',PUB,'A','fallback when there is no panel row: muse + ergo residual signature <= this = looks fine-tuned'),
 ('rb_cut',K['rb_cut'],'S3',FX,'A','restored-copy contrast: robust z of a cell >= this to count (top two cells)'),
 ('forks',[dict(fork=OP['fork'],cut=OP['cut'],q=OP['q'])],'S3',PUB+' + '+TS,'B','teacher-unique continuations (Opening): fork chosen from teacher text, cut = midpoint of the public gap; found with private labels in view'),
 ('capmode',K['capmode'],'S4',PUB,'A','capability of the visible teacher from the student\'s own fine-tune gains (LoRA) against reference gains of unrelated public models'),
 ('cap_sat',K['cap_sat'],'S4',PUB,'A','remaining-gain ratio below this somewhere = the gain table localises the capability'),
 ('cap_tau',K['cap_tau'],'S4',PUB,'A','softness of the capability choice (tuned grid)'),
 ('cap_p',K['cap_p'],'S4',PUB,'A','P(capability | teacher) of the lowest remaining gain (tuned grid)'),
 ('cap_rest',K['cap_rest'],'S4',PUB,'A','P(capability | teacher) of the other capabilities (tuned grid)'),
 ('cap_pair',K['cap_pair'],'S4',PUB,'A','reasoning / mathematics transfer to each other: both get this (public miss on fe289b); evidence tie-break instead of row order was found on private outputs (B)'),
 ('flat_p',K['flat_p'],'S4',FX,'B','all-four pattern: no saturated capability and flat style -> every capability gets this (private Apertus features; not exercised on public)'),
 ('flat_u',K['flat_u'],'S4',FX,'B','style min / max over prompt types >= this = flat'),
 ('w',K['w'],'S4',PUB,'A','hedge per capability when nothing localises it (tuned grid)'),
 ('beam_if_cap',K['beam_if_cap'],'S4',PUB,'B','panel: the beam / instruction-following cell cannot exceed beam\'s other cells (neutral on public; motivated by one private student\'s features)'),
 ('nv_k',K['nv_k'],'S4',FX,'A','plain residual: capabilities within this fraction of the teacher\'s best are listed'),
 ('nv_c',K['nv_c'],'S4',FX,'A','plain residual: cell = presence times this'),
 ('capset',K['capset'],'S4',PUB,'B','moved rows: capability set = capabilities beyond the permutation-null maximum, at most the certified count, filled with the best remaining (public evidence is fe289b, on which the statistic was developed)'),
 ('qhi',K['qhi'],'S5',FX,'A','presence of a style-visible teacher'),
 ('zone',K['zone'],'S5',PUB,'B','a style maximum inside this public gap counts only up to the panel probability of that teacher (not exercised on public; one private Llama-70B cell known from an earlier private autopsy)'),
 ('rb_p',K['rb_p'],'S5',PUB,'A','probability of a restored-copy cell (tuned grid)'),
 ('rb_gate',K['rb_gate'],'S5',FX,'B','restored-copy cells count only if the top one names a style-visible teacher (seen on private students\' features)'),
 ('name_p',K['name_p'],'S5',PUB,'B','presence of a named teacher (tuned grid 0 / 0.95)'),
 ('gate10',K['gate10'],'S5',PUB,'B','certified stage count: hidden teachers <= stages - teachers already admitted (argued from weights, checked on public; need diagnosed on private lines)'),
 ('gate',K['gate'],'S5',PUB,'B','uncertified weight readings: one stage -> no hidden teacher (Gemma kick fit); gpt-oss stream estimate minus streams explained'),
 ('nv_p',K['nv_p'],'S5',PUB,'A','student without a visible teacher that looks fine-tuned: presence of the top plain-residual teacher'),
 ('hv_p',K['hv_p'],'S5',PUB,'A','gpt-oss: presence of the top plain-residual teacher while the stream estimate allows (tuned grid)'),
 ('hid_k',K['hid_k'],'S5',FX,'A','at most this many teachers from the plain residual'),
 ('fu_scale',K['fu_scale'],'S5',PUB,'A','scale of the panel probabilities of hidden teachers (tuned grid)'),
 ('fu_nv',K['fu_nv'],'S5',PUB,'B','student without a visible teacher keeps only the single top panel teacher (tuned switch; idea after the private G31 line)'),
 ('fu_noinfo',K['fu_noinfo'],'S5',PUB,'B','drop panel columns without training information (tuned switch)'),
 ('fu_info',K['fu_info'],'S5',PUB,'B','1 = column kept; 0 = column that untouched public students read at least as high as trained ones (nemotron); computed on public, motivated by the private Apertus line'),
 ('closure',K['closure'],'S5',FX,'B','certified count n and exactly n submitted cells at or above this: every other cell is removed (orchestrator, no public evidence of gain; one private Llama-70B cell known from an earlier private autopsy)'),
 ('bayes',[20,3],'S5',FX,'A','Bayes action for the inferred scoring rule: top cell of a teacher = (20 presence + 3 cell) / 23 (teacher term 0.5/8, cell term 0.3/32)'),
]
out={n:dict(value=v,stage=s,set_on=d,provenance=p,what=w) for n,v,s,d,p,w in T}
json.dump(out,open(HERE+'/constants.json','w'),indent=1)
print(len(out),'constants ->',HERE+'/constants.json')
