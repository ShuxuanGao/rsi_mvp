"""Read existing capability profile and MuMA indices; never open evaluation videos."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rsi_mvp.defects import match_videos,match_profile,validate
ap=argparse.ArgumentParser();ap.add_argument('--profile',required=True);ap.add_argument('--capability');ap.add_argument('--error-type',default='unknown');ap.add_argument('--out',required=True);a=ap.parse_args()
r=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
p=read(a.profile);validate(p,'capability_profile',r/'schemas')
i=read(r/'outputs/muma_candidate_screening.json');v=read(r/'outputs/muma_round2_ranking.json')
result=match_videos(a.capability,a.error_type,i,v) if a.capability else match_profile(p,i,v)
with Path(a.out).open('x',encoding='utf-8') as f:json.dump({'mode':'explicit_target_probe' if a.capability else 'confirmed_profile_needs','result':result},f,ensure_ascii=False,indent=2)
