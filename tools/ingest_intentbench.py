"""Offline ingestion CLI. All outputs go to a fresh directory."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rsi_mvp.defects import ingest,aggregate,validate,match_profile,match_videos

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',default=r'C:\Users\86150\RSI-gemini\data\stage2_transfer');ap.add_argument('--videos',default=r'D:\dataset\IntentBench\videos');ap.add_argument('--out',required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[1];out=Path(a.out)
 if out.exists():raise ValueError('output must be a fresh directory')
 records,audit=ingest(a.source,a.videos)
 for r in records:validate(r,'diagnosis_record',root/'schemas')
 profile=aggregate(records);validate(profile,'capability_profile',root/'schemas')
 index=json.loads((root/'outputs/muma_candidate_screening.json').read_text(encoding='utf-8'));reviewed=json.loads((root/'outputs/muma_round2_ranking.json').read_text(encoding='utf-8'))
 matches={'profile_matches':match_profile(profile,index,reviewed),'explicit_probe':match_videos('belief_tracking','unknown',index,reviewed)}
 out.mkdir(parents=True)
 for name,data in [('ingestion_audit',audit),('capability_profile',profile),('video_matches',matches)]: (out/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'diagnosis_records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
 print(json.dumps(audit,indent=2));print(json.dumps(profile,indent=2))
if __name__=='__main__':main()
