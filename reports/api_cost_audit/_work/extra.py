import csv, json, statistics as st, collections
R = list(csv.DictReader(open('reports/api_cost_audit/api_usage_records.csv', encoding='utf-8-sig')))
f = lambda x: float(x) if x not in ('', None) else None
print('== billed non-success cost by exp/stage')
c = collections.defaultdict(lambda: [0, 0.0])
for r in R:
    if r['request_status'] != 'success':
        k = (r['experiment_id'], r['pipeline_stage'], r['request_status'], r['cost_basis']); c[k][0] += 1; c[k][1] += float(r['list_cost_usd'])
for k, v in sorted(c.items()): print(k, v[0], round(v[1], 3))
print('== retry rows cost (attempt>1)')
c2 = collections.defaultdict(lambda: [0, 0.0])
for r in R:
    if r['attempt'] not in ('', 'None') and int(r['attempt']) > 1: c2[(r['experiment_id'], r['pipeline_stage'])][0] += 1; c2[(r['experiment_id'], r['pipeline_stage'])][1] += float(r['list_cost_usd'])
for k, v in sorted(c2.items()): print(k, v[0], round(v[1], 3))
print('== neon blind: duration vs tokens/cost')
B = [r for r in R if r['experiment_id'] == 'teacher_diagnosis_neon_v1' and r['task'] == 'blind_answer' and r['video_duration_s']]
d = [f(r['video_duration_s']) for r in B]; i = [f(r['input_tokens']) for r in B]; o = [f(r['output_tokens']) + (f(r['thinking_tokens']) or 0) for r in B]; cs = [f(r['list_cost_usd']) for r in B]
def corr(a, b):
    ma, mb = st.mean(a), st.mean(b); sa = sum((x - ma) ** 2 for x in a) ** .5; sb = sum((y - mb) ** 2 for y in b) ** .5
    return round(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb), 3)
print('n', len(B), 'of', sum(1 for r in R if r['experiment_id'] == 'teacher_diagnosis_neon_v1' and r['task'] == 'blind_answer'))
print('dur mean/median/min/max', round(st.mean(d), 1), st.median(d), min(d), max(d))
print('corr dur-input', corr(d, i), 'dur-out', corr(d, o), 'dur-cost', corr(d, cs))
n = len(d); mx = st.mean(d); my = st.mean(i); b = sum((x - mx) * (y - my) for x, y in zip(d, i)) / sum((x - mx) ** 2 for x in d)
print('input tokens ~ %.1f + %.1f*s' % (my - b * mx, b))
print('fps set', collections.Counter(r['video_fps'] for r in B).most_common(5)); print('res', collections.Counter(r['video_resolution'] for r in B).most_common(5))
print('input cost share', round(sum(x * 3 / 1e6 for x in i) / sum(cs), 3))
for lo, hi in [(0, 45), (45, 60), (60, 75), (75, 999)]:
    s = [c for x, c in zip(d, cs) if lo <= x < hi]; print(lo, hi, len(s), round(st.mean(s), 4) if s else '')
print('== output share of cost by neon stage')
for t in ['blind_answer', 'text_only', 'attribution']:
    S = [r for r in R if r['experiment_id'] == 'teacher_diagnosis_neon_v1' and r['task'] == t]
    ic = sum(f(r['input_tokens']) * 3 / 1e6 for r in S); tc = sum(float(r['list_cost_usd']) for r in S)
    th = sum((f(r['thinking_tokens']) or 0) * 15 / 1e6 for r in S)
    print(t, 'input share', round(ic / tc, 3), 'thinking share', round(th / tc, 3))
print('== K5 verify clip seconds vs cost')
V = [json.loads(l) for l in open('outputs/local_k5_v1/mintrec_verify.jsonl', encoding='utf-8')]
print(len(V), 'clip_total_s mean', round(st.mean(v['clip_total_s'] for v in V), 1), 'min', min(v['clip_total_s'] for v in V), 'max', max(v['clip_total_s'] for v in V))
K = [r for r in R if r['task'] == 'k5_mintrec_verify']; print('K5 verify input mean', round(st.mean(f(r['input_tokens']) for r in K)))
print('== text_only truncation retry cases')
T = [r for r in R if r['experiment_id'] == 'teacher_diagnosis_neon_v1' and r['task'] == 'text_only']
print('max thinking', max((f(r['thinking_tokens']) or 0) for r in T), 'rows>=16k thinking', sum((f(r['thinking_tokens']) or 0) >= 16000 for r in T))
top = sorted(T, key=lambda r: -float(r['list_cost_usd']))
print('top 5% text_only share of cost', round(sum(float(r['list_cost_usd']) for r in top[:len(T) // 20]) / sum(float(r['list_cost_usd']) for r in T), 3))
