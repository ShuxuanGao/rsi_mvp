import json,sys
rows=[]
for p in sys.argv[1:]:
    for l in open(p,encoding='utf-8'):
        r=json.loads(l); m=next((m for m in r.get('model_stats',[]) if m['model']=='gemini-4-neon'),None)
        if m: rows.append((r['time'],m['input_tokens'],m['output_tokens'],m['cache_read_tokens'],m['cost'],m['actual_cost'],m['requests']))
rows=sorted(set(rows))
d=[(b[1]-a[1],b[2]-a[2],b[3]-a[3],b[4]-a[4],b[5]-a[5]) for a,b in zip(rows,rows[1:]) if b[6]>a[6]]
# least squares cost = pi*in + po*out (+pc*cr)
import itertools
Sxx=[[0]*3 for _ in range(3)];Sxy=[0]*3
for di,do,dc,dcost,_ in d:
    x=[di,do,dc]
    for i in range(3):
        Sxy[i]+=x[i]*dcost
        for j in range(3): Sxx[i][j]+=x[i]*x[j]
import fractions
# solve 3x3
A=[row[:]+[Sxy[i]] for i,row in enumerate(Sxx)]
n=3
for c in range(n):
    p=max(range(c,n),key=lambda r:abs(A[r][c])); A[c],A[p]=A[p],A[c]
    for r in range(n):
        if r!=c:
            f=A[r][c]/A[c][c]; A[r]=[a-f*b for a,b in zip(A[r],A[c])]
sol=[A[i][3]/A[i][i] for i in range(n)]
print('fit $/1M in,out,cache_read:',[round(s*1e6,4) for s in sol])
res=[dcost-(sol[0]*di+sol[1]*do+sol[2]*dc) for di,do,dc,dcost,_ in d]
print('segments',len(d),'max abs resid',max(map(abs,res)))
print('actual/list ratios',sorted(set(round(a/c,4) for *_,c,a in d if c>0)))
# test round numbers
for pi,po in [(2,12),(1.25,10),(2.5,15),(1.5,12),(2,10),(4,18)]:
    r=[dcost-(pi*di+po*do)/1e6 for di,do,dc,dcost,_ in d]; print(pi,po,'max resid',round(max(map(abs,r)),6))
