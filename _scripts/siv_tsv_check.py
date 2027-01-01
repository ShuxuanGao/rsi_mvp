import sys,csv,hashlib,collections,io,re
p=sys.argv[1]; b=open(p,'rb').read()
print('git-blob-sha1',hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest())
t=b.decode('utf-8-sig')
print('physical lines',t.count('\n'))
r1=list(csv.DictReader(io.StringIO(t),delimiter='\t'))
r2=list(csv.DictReader(io.StringIO(t),delimiter='\t',quoting=csv.QUOTE_NONE))
print('csv default quoting rows',len(r1),'QUOTE_NONE rows',len(r2))
try:
    import pandas as pd
    print('pandas default rows',len(pd.read_csv(io.StringIO(t),sep='\t')))
except Exception as e: print('pandas',e)
rows=r2
lines=[l for l in t.split('\n')[1:] if l]
print('lines starting with quote field', sum(1 for l in lines if '\t"' in l))
LEVEL={"Environment Perception":"SSU","Human Attribute Identification":"SSU","Facial Expression Recognition":"SSU","Action Recognition":"SSU","Intent Inference":"SSR","Emotion Inference":"SSR","Attitude Inference":"SSR","Relation Inference":"SSR","Factual Prediction":"SDP","Counterfactual Prediction":"SDP"}
c=collections.Counter(x['category'] for x in rows); print(dict(c))
print({l:sum(v for k,v in c.items() if LEVEL.get(k)==l) for l in ['SSU','SSR','SDP']}, 'unmapped',[k for k in c if k not in LEVEL])
print('videos',len({x['video_path'] for x in rows}),'index',len({x['index'] for x in rows}))
nopt=collections.Counter(len(re.findall(r'(?:^|, )([A-N])\. ',x['options'])) for x in rows); print('n_options',dict(nopt))
print('non-ascii questions',sum(1 for x in rows if any(ord(ch)>127 for ch in x['question'])))
