"""Offline annotation heuristics; no model calls, no ToM qualification."""
import json,re,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
source=Path(r'D:\dataset\MuMA-ToM\training_set')
raw=(source/'annotation.json').read_bytes(); data=json.loads(raw)
rows=[]
for vid,seq in data.items():
    parsed=[]
    for i,line in enumerate(seq):
        if line is None: continue
        action=re.search(r'\[(.*?)\]',line)
        objs=re.findall(r'<([^>]+)>\s*\((\d+)\)',line)
        parsed.append((i,action.group(1).lower() if action else '',objs))
    rules={}
    ops=[(i,a,o) for i,a,o in parsed if a not in ('walk','run','find')]
    counts=Counter(tuple(o[0]) for i,a,o in ops if o)
    repeated=[str(k) for k,n in counts.items() if n>=2]
    if repeated: rules['R1']='Repeated manipulation targets: '+', '.join(repeated)
    containers=Counter(tuple(o[0]) for i,a,o in parsed if a in ('open','close') and o)
    if any(n>=2 for n in containers.values()): rules['R2']='Same container has multiple open/close operations; one open-close pair also qualifies.'
    if any(a=='putin' and o and any(b in ('grab','putback') and p and p[0]==o[0] and j>i for j,b,p in parsed) for i,a,o in parsed): rules['R3']='Same object putin precedes grab/putback.'
    if None in seq: rules['R5']='Null slots present; meaning undocumented, not evidence of another actor.'
    walks=[(i,tuple(o[0])) for i,a,o in parsed if a=='walk' and o]
    if any(x==z and x!=y and any(i<k<l and a in ('putin','putback','open','close','grab') for k,a,o in parsed) for (i,x),(j,y),(l,z) in zip(walks,walks[1:],walks[2:])): rules['R6']='Walk target A-B-A with intervening manipulation: weak return proxy; no actor absence established.'
    # Annotation has no actor IDs. Null+manipulation is deliberately a low-specificity manual-review bucket.
    if 'R5' in rules and len(ops)>=3: rules['R4_proxy']='Null plus multiple manipulations: manual multi-actor review bucket only; actor count/alternation unknown.'
    if rules:
        score=sum({'R1':1,'R2':1,'R3':5,'R4_proxy':0,'R5':0,'R6':3}[k] for k in rules)
        rows.append(dict(video_id=vid,original_action_sequence=seq,matched_rules=list(rules),reasons=rules,score=score,video_exists=(source/f'video_{vid}.mp4').exists()))
rows.sort(key=lambda x:(-x['score'],int(x['video_id'])))
result=dict(source=str(source),annotation_sha256=hashlib.sha256(raw).hexdigest(),records=len(data),videos=len(list(source.glob('*.mp4'))),candidate_count=len(rows),rule_counts=dict(Counter(k for x in rows for k in x['matched_rules'])),warning='Annotation is a screening hint, never complete event truth. No information asymmetry or ToM eligibility established. R4_proxy is not a multi-actor detector.',candidates=rows)
def write(name,text):
    with (root/name).open('x',encoding='utf-8') as f:f.write(text)
write('outputs/muma_candidate_screening.json',json.dumps(result,ensure_ascii=False,indent=2))
head='# MuMA offline candidate screening\n\n'+json.dumps({k:v for k,v in result.items() if k!='candidates'},ensure_ascii=False,indent=2)+'\n\n## Top 20\n\n|video|score|rules|reason|\n|---|---|---|---|\n'
for x in rows[:20]:head+=f"|{x['video_id']}|{x['score']}|{', '.join(x['matched_rules'])}|{' '.join(x['reasons'].values())}|\n"
head+='\n## All candidates\n\n'
for x in rows: head+=f"- {x['video_id']}: {json.dumps(x['original_action_sequence'],ensure_ascii=False)}; {json.dumps(x['reasons'],ensure_ascii=False)}\n"
write('reports/muma_candidate_screening.md',head)
plan='# Next experiment plan\n\nNo API calls or training authorized. Annotation rankings are hypotheses, not ToM qualification.\n\nInspect these five available videos manually, recording frame timestamps, actor identity, object identity, visibility gaps, before/after state and return evidence:\n\n'
for x in [x for x in rows if x['video_exists']][:5]: plan+=f"- Video {x['video_id']}: {' '.join(x['reasons'].values())} Potential: event sequence and object state tracking. Unknown: multiple actors, actual absence/return, perception access, beliefs and goals.\n"
plan+='\nUse full playback then dense frame review around changes. Reject ambiguous object identity or invisible changes. Require independent visual evidence of access differences before considering information visibility; belief tracking and social goal remain unknown. Include 840 as a regression control. Do not generate training data until manual review is recorded.\n'
write('reports/next_experiment_plan.md',plan)
print({k:v for k,v in result.items() if k!='candidates'})
