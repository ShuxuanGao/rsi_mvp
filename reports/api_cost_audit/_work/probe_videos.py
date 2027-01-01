"""Offline ffprobe of local videos referenced by neon requests (no API). Writes video_meta.json keyed by sha256."""
import json,subprocess,sys,os
recs={}
for l in open('outputs/intentbench_defects_v2/diagnosis_records.jsonl',encoding='utf-8'):
    r=json.loads(l); v=r['video']; recs[v['sha256']]=v['path']
need=set()
for p in ['outputs/teacher_diagnosis_neon_smoke/requests.jsonl','outputs/teacher_diagnosis_neon_v1/requests.jsonl','outputs/local_k5_v1/requests.jsonl']:
    for l in open(p,encoding='utf-8'):
        for m in json.loads(l)['media']: need.add(m['sha256'])
out={}
for sha in need:
    path=recs.get(sha)
    if not path or not os.path.exists(path): out[sha]=None; continue
    j=json.loads(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height,avg_frame_rate','-of','json',path],capture_output=True,text=True).stdout)
    vs=[s for s in j['streams'] if s['codec_type']=='video']; a=any(s['codec_type']=='audio' for s in j['streams'])
    n,d=(vs[0]['avg_frame_rate'].split('/')+['1'])[:2] if vs else ('0','1')
    out[sha]={'path':path,'duration_s':round(float(j['format']['duration']),2),'width':vs[0].get('width') if vs else None,'height':vs[0].get('height') if vs else None,'fps':round(float(n)/float(d),2) if float(d) else None,'has_audio':a}
json.dump(out,open('reports/api_cost_audit/_work/video_meta.json','w'),indent=0)
print(len(need),'unique media;',sum(v is not None for v in out.values()),'probed')
