"""Offline bad-case ingestion and conservative capability-driven retrieval."""
from pathlib import Path
from collections import Counter
import json, hashlib

CAPABILITIES = ['event_sequence', 'object_state_tracking', 'information_visibility', 'perspective', 'belief_tracking', 'social_goal', 'unknown']
ERROR_TYPES = ['unknown', 'visual_perception', 'audio_dialogue', 'temporal_order', 'object_identity', 'state_tracking', 'perspective_access', 'belief_reasoning', 'goal_reasoning', 'answer_format', 'annotation_ambiguity']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def validate(record, name, schema_dir):
    import jsonschema
    jsonschema.validate(record, json.loads((Path(schema_dir)/f'{name}.schema.json').read_text(encoding='utf-8')))

def ingest(source, video_root):
    source, video_root = Path(source), Path(video_root)
    required=['bad_cases.jsonl','question_video_mapping.json','required_video_manifest.json']
    missing=[str(source/n) for n in required if not (source/n).is_file()]
    if missing: raise FileNotFoundError(json.dumps(missing))
    rows=[json.loads(line) for line in (source/required[0]).read_text(encoding='utf-8').splitlines() if line.strip()]
    mapping=json.loads((source/required[1]).read_text(encoding='utf-8'))['question_to_video']
    manifest={x['video_id']:x for x in json.loads((source/required[2]).read_text(encoding='utf-8'))['videos']}
    records=[]; issues=[]; seen=set(); video_checks={}
    for line,x in enumerate(rows,1):
        q=x.get('question_id'); v=x.get('video_id'); opts=x.get('options',[])
        errors=[]
        import jsonschema
        source_schema=json.loads((Path(__file__).resolve().parents[2]/'schemas/bad_case.schema.json').read_text())
        errors.extend(e.message for e in jsonschema.Draft202012Validator(source_schema).iter_errors(x))
        if not q or q in seen: errors.append('missing/duplicate question_id')
        seen.add(q)
        if x.get('source')!='Socialiq' or x.get('problem_type')!='multiple choice' or x.get('status')!='wrong': errors.append('not valid Socialiq wrong multiple choice')
        letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(opts)]
        if not opts or not isinstance(x.get('prediction'),str) or not x['prediction'] or x.get('ground_truth') not in letters or x.get('prediction')==x.get('ground_truth'): errors.append('invalid prediction/ground_truth')
        if not isinstance(v,str) or Path(v).name!=v: errors.append('unsafe video filename')
        if mapping.get(q)!=v or v not in manifest: errors.append('mapping/manifest mismatch')
        if errors: issues.append({'line':line,'question_id':q,'errors':errors});continue
        if v not in video_checks:
            p=video_root/v; expected=manifest[v].get('sha256')
            video_checks[v]={'path':str(p),'exists':p.is_file(),'sha256':sha(p) if p.is_file() else None}
            video_checks[v]['manifest_hash_match']=bool(expected and expected==video_checks[v]['sha256'])
        records.append({'schema_version':'diagnosis-v1','case_id':q,'evaluation_only':True,'training_eligible':False,'source_record':x,'video':video_checks[v], 'diagnosis':{'status':'pending_diagnosis','error_type':'answer_format' if x.get('status_detail')=='multi_letter_answer_to_single_choice' else 'unknown','capability':'unknown','evidence':[],'rationale':None,'reviewer':None},'provenance':{'source_file':str(source/required[0]),'source_sha256':sha(source/required[0]),'line':line}})
    return records,{'input_count':len(rows),'imported_count':len(records),'rejected':issues,'unique_videos':len(video_checks),'missing_video_files':[x['path'] for x in video_checks.values() if not x['exists']],'hash_mismatch_files':[x['path'] for x in video_checks.values() if x['exists'] and not x['manifest_hash_match']]}

def aggregate(records):
    ids=[r['case_id'] for r in records]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate case_id')
    confirmed=[]
    for r in records:
        d=r['diagnosis']
        if d['status']=='confirmed':
            if d['capability']=='unknown' or d['error_type']=='unknown' or not d['evidence'] or not d['reviewer']: raise ValueError('confirmed diagnosis requires capability, error, evidence and reviewer')
            confirmed.append(r)
    groups=Counter((r['diagnosis']['capability'],r['diagnosis']['error_type']) for r in confirmed)
    return {'schema_version':'capability-profile-v1','n_cases':len(records),'status_counts':dict(Counter(r['diagnosis']['status'] for r in records)),'unknown_error_count':sum(r['diagnosis']['error_type']=='unknown' for r in records),'confirmed_needs':[{'capability':c,'error_type':e,'count':n,'case_ids':[r['case_id'] for r in confirmed if (r['diagnosis']['capability'],r['diagnosis']['error_type'])==(c,e)]} for (c,e),n in sorted(groups.items())],'denominator_note':'Bad cases only; counts are not capability accuracy or failure rates.'}

REQUIREMENTS={
 'event_sequence':['three directly observed events with known actors and unambiguous order'],
 'object_state_tracking':['stable object identity','visible before/after state or location'],
 'information_visibility':['two identified actors','direct evidence of blocked perception throughout relevant event'],
 'perspective':['two identified actors','observable different perceptual access'],
 'belief_tracking':['old information acquisition','visible object change','blocked perception throughout change','return and behavior relying on old information'],
 'social_goal':['visible interaction','evidence distinguishing goal from alternative explanations']}

def match_videos(capability, error_type, index, reviewed, profile=None):
    if capability not in CAPABILITIES or error_type not in ERROR_TYPES: raise ValueError('unsupported target/error')
    if profile is not None and not any(n['capability']==capability and n['error_type']==error_type for n in profile['confirmed_needs']):
        return {'status':'no_diagnosed_need','target_capability':capability,'error_type':error_type,'candidates':[],'suitable_videos':[]}
    candidates=[]
    if capability in ('event_sequence','object_state_tracking'):
        for x in reviewed['reviewed_ranking']:
            if x['tom_review_status']=='unsuitable':continue
            if not any(y['video_id']==x['video_id'] for y in index['candidates']):continue
            candidates.append({'video_id':x['video_id'],'source_split':'muma_training','status':'requires_evidence','match_reason':'Existing visual review suggests observable activity; no confirmed capability label.','required_video_evidence':REQUIREMENTS[capability],'unmet_conditions':['validated Parser V2 events','capability feasibility supported','independent QA verification'],'error_type_alignment':'pending targeted diagnosis and evidence validation'})
    return {'status':'review_candidates_only' if candidates else 'no_suitable_video','target_capability':capability,'error_type':error_type,'required_video_evidence':REQUIREMENTS.get(capability,[]),'candidates':candidates,'suitable_videos':[],'reason':'No reviewed video has validated capability evidence; annotation and Null cannot establish mental states.'}

def match_profile(profile,index,reviewed):
    return [match_videos(n['capability'],n['error_type'],index,reviewed,profile) for n in profile['confirmed_needs']]
