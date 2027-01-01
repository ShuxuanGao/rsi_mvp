import csv, json, collections, statistics as st
R = list(csv.DictReader(open('reports/api_cost_audit/api_usage_records.csv', encoding='utf-8-sig')))
f = lambda x: float(x) if x not in ('', None, 'None') else 0.0
def neon_eq(rows, m):
    return sum(f(r['input_tokens']) * 3 + (f(r['output_tokens']) + f(r['thinking_tokens'])) * m * 15 for r in rows) / 1e6
def neon_eq_est(rows, m):  # estimated truncation rows carry output in list cost only; rebuild from list cost at flash rate
    s = 0
    for r in rows:
        if r['cost_basis'] != 'logged_usage':
            s += f(r['input_tokens']) * 3 / 1e6 + 16384 * m * 15 / 1e6
        else:
            s += (f(r['input_tokens']) * 3 + (f(r['output_tokens']) + f(r['thinking_tokens'])) * m * 15) / 1e6
    return s
for exp in ['rsi_v1_batch1', 'synth_targeted_v1']:
    E = [r for r in R if r['experiment_id'] == exp and r['task'] != 'calibration']
    print('##', exp, 'flash list', round(sum(f(r['list_cost_usd']) for r in E), 3))
    by = collections.defaultdict(list)
    for r in E: by[r['pipeline_stage']].append(r)
    for m in (1, 3.2, 6.7):
        print(' m=%.1f' % m, {k[:14]: round(neon_eq_est(v, m), 3) for k, v in by.items()}, 'total', round(neon_eq_est(E, m), 3))
# batch1: videos with QA vs without
V = [json.loads(l) for l in open('outputs/rsi_v1_batch1/videos.jsonl', encoding='utf-8')]
withqa = {v['video_id'] for v in V if v.get('n_qa') or v.get('episodes') and v.get('stop') == 'verified'}
print('batch1 stop', collections.Counter(v['stop'] for v in V), 'videos with verified', len(withqa))
P = [r for r in R if r['experiment_id'] == 'rsi_v1_batch1' and r['task'] in ('event_parser_v2', 'evidence_extract')]
print('batch1 rows sample ids', P[0]['sample_id'], P[0]['video_id'])
w = sum(f(r['list_cost_usd']) for r in P if r['sample_id'].split('_')[0] not in withqa and r['sample_id'] not in withqa)
print('parse+evidence cost on videos with no QA', round(w, 3), 'of', round(sum(f(r['list_cost_usd']) for r in P), 3))
Q = [json.loads(l) for l in open('outputs/rsi_v1_batch1/qa_all.jsonl', encoding='utf-8')]
print('qa keys', list(Q[0].keys())[:25]); print([ (q.get('sample_id'), q.get('verdict') or q.get('auto_verdict') or q.get('decision')) for q in Q])
ver = [r for r in R if r['experiment_id'] == 'rsi_v1_batch1' and r['task'].startswith('verify')]
print('verify sample ids', collections.Counter(r['sample_id'] for r in ver).most_common(8))
