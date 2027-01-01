import copy,json
from pathlib import Path
import pytest
from rsi_mvp.defects import aggregate,ingest,match_videos,match_profile,validate,sha
ROOT=Path(__file__).resolve().parents[1]

def fixture(tmp_path):
 source=tmp_path/'source';source.mkdir();videos=tmp_path/'videos';videos.mkdir();(videos/'v.mp4').write_bytes(b'offline')
 row={'question_id':'q','video_id':'v.mp4','source':'Socialiq','problem_type':'multiple choice','status':'wrong','options':['A.x','B.y'],'prediction':'A','ground_truth':'B','question':'Why?','raw_output':'A'}
 (source/'bad_cases.jsonl').write_text(json.dumps(row)+'\n')
 (source/'question_video_mapping.json').write_text(json.dumps({'question_to_video':{'q':'v.mp4'}}))
 (source/'required_video_manifest.json').write_text(json.dumps({'videos':[{'video_id':'v.mp4','sha256':sha(videos/'v.mp4')}]}))
 return source,videos,row

def test_ingestion_keeps_wrong_answer_pending_and_evaluation_only(tmp_path):
 source,videos,row=fixture(tmp_path);records,audit=ingest(source,videos)
 assert audit['imported_count']==1 and not audit['hash_mismatch_files']
 assert records[0]['source_record']==row
 assert records[0]['evaluation_only'] and not records[0]['training_eligible']
 validate(records[0],'diagnosis_record',ROOT/'schemas')
 profile=aggregate(records);validate(profile,'capability_profile',ROOT/'schemas')
 assert profile['unknown_error_count']==1 and profile['confirmed_needs']==[]
 assert match_profile(profile,{'candidates':[]},{'reviewed_ranking':[]})==[]

def test_missing_files_and_broken_mapping_are_explicit(tmp_path):
 with pytest.raises(FileNotFoundError,match='bad_cases'):ingest(tmp_path,tmp_path)
 source,videos,row=fixture(tmp_path)
 (source/'question_video_mapping.json').write_text(json.dumps({'question_to_video':{}}))
 records,audit=ingest(source,videos)
 assert not records and audit['rejected'][0]['errors']==['mapping/manifest mismatch']

def test_confirmed_profile_requires_evidence_and_reviewer(tmp_path):
 source,videos,_=fixture(tmp_path);records,_=ingest(source,videos)
 records[0]['diagnosis'].update(status='confirmed',capability='event_sequence',error_type='temporal_order')
 with pytest.raises(ValueError):aggregate(records)
 records[0]['diagnosis'].update(reviewer='human-test',evidence=[{'modality':'video','timestamp_s':1,'claim':'test only'}])
 assert aggregate(records)['confirmed_needs'][0]['case_ids']==['q']
 with pytest.raises(ValueError,match='duplicate'):aggregate(records+records)

def test_mental_state_retrieval_never_uses_annotation_as_proof():
 index={'candidates':[{'video_id':'1','matched_rules':['R5','R6']}]}
 review={'reviewed_ranking':[{'video_id':'1','tom_review_status':'uncertain'}]}
 for cap in ['belief_tracking','perspective','social_goal','information_visibility']:
  result=match_videos(cap,'unknown',index,review)
  assert result['status']=='no_suitable_video' and not result['candidates']
 result=match_videos('event_sequence','temporal_order',index,review)
 assert result['candidates'][0]['unmet_conditions'] and not result['suitable_videos']
 assert match_videos('event_sequence','temporal_order',index,review,{'confirmed_needs':[]})['status']=='no_diagnosed_need'


def test_single_choice_multi_letter_response_is_retained(tmp_path):
 source,videos,row=fixture(tmp_path)
 row.update(prediction='A,B',raw_output='A, B',status_detail='multi_letter_answer_to_single_choice')
 (source/'bad_cases.jsonl').write_text(json.dumps(row)+'\n')
 records,audit=ingest(source,videos)
 assert audit['imported_count']==1
 assert records[0]['diagnosis']['error_type']=='answer_format'
 assert records[0]['diagnosis']['capability']=='unknown'
 assert aggregate(records)['confirmed_needs']==[]
