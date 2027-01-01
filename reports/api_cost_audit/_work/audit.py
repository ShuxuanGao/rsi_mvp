"""Offline API usage and cost audit (2026-11-25). Reads existing logs only and makes no API call.

Rates:
- gemini-4-neon list prices are $3/M input, $15/M output (thinking tokens included) and $0.15/M cache read.
  They were fitted exactly from gateway model_stats deltas (see fit_price.py: 109 segments, residual about 1e-14).
- gemini-3.8-flash prices come from configs/pricing_gemini.yaml, verified against the gateway on 2026-11-19.
- gemini-3-flash is billed by the gateway at the flash rate (see the note in the pricing config).
- Actual cost = 0.25 x list cost.
"""
import collections
import csv
import json
import os
import statistics as st

O = 'outputs'
OUT = 'reports/api_cost_audit'
RATE = {'gemini-4-neon': (3.0, 15.0), 'gemini-3.8-flash': (0.75, 3.75), 'gemini-3-flash': (0.75, 3.75)}
ACT = 0.25
RUNS = ['teacher_diagnosis_neon_smoke', 'teacher_diagnosis_neon_v1', 'local_k5_v1',
        'teacher_diagnosis_full_v1', 'teacher_diagnosis_pilot_v1', 'teacher_diagnosis_pilot_v2_blind',
        'rsi_v1_batch1', 'synth_targeted_v1', 'mvp_r1_840_qa_r1', 'mvp_r1_20261116_191050',
        'teacher_diagnosis_pilot_v1/connectivity']
MOD = {
    'blind_answer': 'A1_teacher_blind_answer',
    'text_only': 'A2_text_only_diagnosis',
    'attribution': 'A3_teacher_attribution',
    'teacher_diagnosis': 'A0_single_pass_diagnosis(pilot)',
    'k5_signature': 'A4_local_signature(K5)',
    'k5_synthesis': 'A5_mechanism_synthesis(K5)',
    'k5_mintrec_smoke': 'B4_video_mechanism_verify_smoke(K5)',
    'k5_mintrec_verify': 'B4_video_mechanism_verify(K5)',
    'event_parser_v2': 'B1_video_event_parsing',
    'evidence_extract': 'B2_evidence_extraction',
    'feasibility': 'B3_qa_feasibility',
    'qa_generate_v3': 'C_qa_generation(rsi_v1)',
    'qa_generator_targeted': 'C_qa_generation(defect-targeted v1)',
    'qa_generator': 'C_qa_generation(mvp r1)',
    'verify_blind': 'D1_blind_answer_verification',
    'verify_text': 'D2_text_only_verification',
    'verify_audit': 'D3_evidence_audit',
    'verify_tom_downgrade': 'D4_tom_downgrade_verification',
    'calibration': 'X_calibration',
}


def load(p):
    if not os.path.exists(p):
        return []
    return [json.loads(line) for line in open(p, encoding='utf-8') if line.strip()]


def cost(model, inp, out):
    ri, ro = RATE[model]
    lst = ((inp or 0) * ri + (out or 0) * ro) / 1e6
    return round(lst, 6), round(lst * ACT, 6)


def pct(a, q):
    a = sorted(a)
    k = (len(a) - 1) * q
    i = int(k)
    return a[i] if i + 1 >= len(a) else a[i] + (a[i + 1] - a[i]) * (k - i)


vmeta = json.load(open(OUT + '/_work/video_meta.json'))
rows = []
for exp in RUNS:
    d = f'{O}/{exp}'
    fam = 'neon' if ('neon' in exp or 'k5' in exp) else 'flash'
    req, raw, err = load(d + '/requests.jsonl'), load(d + '/raw_responses.jsonl'), load(d + '/errors.jsonl')
    # 1) every attempt logged in requests.jsonl (successful, or billed but unusable such as invalid_json)
    for r in req:
        u = r['usage']
        out = (u.get('output_tokens') or 0) + (u.get('thinking_tokens') or 0)
        if r.get('finish_reason') == 'STOP':
            status = 'success'
        else:
            kind = next((e['kind'] for e in err if e['item_id'] == r['item_id'] and e['attempt'] == r['attempt']
                         and e['task'] == r['task']), 'unknown')
            status = f'billed_unusable({kind})'
        rows.append(dict(src='requests.jsonl', exp=exp, r=r, u=u, out=out, status=status, basis='logged_usage'))
    # 2) truncated attempts whose usage was logged only in raw_responses.jsonl (after the 11-23 fix)
    raw_mt = [r for r in raw if r.get('finish_reason') == 'MAX_TOKENS' and r.get('usage')]
    for r in raw_mt:
        u = r['usage']
        rows.append(dict(src='raw_responses.jsonl', exp=exp, r=dict(r, attempt=None, seconds=None, media=[], cache_key=None),
                         u=u, out=(u.get('output_tokens') or 0) + (u.get('thinking_tokens') or 0),
                         status='billed_truncated(MAX_TOKENS)', basis='logged_usage'))
    # 3) truncated attempts with no usage anywhere: estimate prompt + max_output_tokens
    mt = [e for e in err if e.get('kind') == 'max_tokens']
    if raw_mt:
        first_logged = min(r['time'] for r in raw_mt)
        mt = [e for e in mt if e['time'] < first_logged]
    inp_by = collections.defaultdict(list)
    for r in req:
        inp_by[(r['task'], r['item_id'])].append(r['usage']['input_tokens'] or 0)
    task_med = {t: st.median([r['usage']['input_tokens'] or 0 for r in req if r['task'] == t]) for t in {r['task'] for r in req}}
    for e in mt:
        inp = (inp_by.get((e['task'], e['item_id'])) or [task_med.get(e['task'], 0)])[0]
        model = e.get('model') or ('gemini-4-neon' if fam == 'neon' else 'gemini-3.8-flash')
        rows.append(dict(src='errors.jsonl', exp=exp, r=dict(e, model=model, seconds=None, media=[], cache_key=None),
                         u={'input_tokens': inp, 'output_tokens': None, 'thinking_tokens': None}, out=16384,
                         status='billed_truncated(MAX_TOKENS)', basis='estimated(prompt+max_output_tokens)'))

csvrows = []
for x in rows:
    r, u = x['r'], x['u']
    model = r['model']
    lst, act = cost(model, u.get('input_tokens'), x['out'])
    vids = [m for m in (r.get('media') or []) if m.get('kind') == 'video']
    mm = [vmeta.get(m['sha256']) for m in vids]
    known = bool(vids) and all(mm)
    dur = sum(m['duration_s'] for m in mm) if known else None
    one = mm[0] if (len(vids) == 1 and mm[0]) else None
    iid = r['item_id']
    if one:
        vid = os.path.basename(one['path'])
    elif '_q' in iid:
        vid = iid.split('_q')[0]
    else:
        vid = iid if vids else ''
    if known:
        modality = 'video+audio+text' if all(m['has_audio'] for m in mm) else 'video+text'
    else:
        modality = 'video+text(meta unavailable)' if vids else 'text'
    csvrows.append({
        'experiment_id': x['exp'], 'pipeline_stage': MOD.get(r['task'], r['task']), 'task': r['task'], 'model': model,
        'request_id': 'not_logged', 'cache_key': r.get('cache_key'), 'sample_id': iid, 'video_id': vid,
        'time': r.get('time'), 'attempt': r.get('attempt'), 'request_status': x['status'],
        'input_tokens': u.get('input_tokens'), 'output_tokens': u.get('output_tokens'), 'thinking_tokens': u.get('thinking_tokens'),
        'cached_tokens': 'not_logged_per_request', 'n_video_inputs': len(vids),
        'video_duration_s': round(dur, 2) if dur else '',
        'video_fps': one['fps'] if one else '',
        'video_resolution': f"{one['width']}x{one['height']}" if one else '',
        'api_video_sampling': 'API default (no fps/mediaResolution override)' if vids else '',
        'input_modality': modality, 'latency_s': r.get('seconds'),
        'list_cost_usd': lst, 'actual_cost_usd_derived': act, 'cost_basis': x['basis'],
        'log_source': f"outputs/{x['exp']}/{x['src']}",
    })

with open(OUT + '/api_usage_records.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(csvrows[0].keys()))
    w.writeheader()
    w.writerows(csvrows)

g = collections.defaultdict(list)
for c in csvrows:
    g[(c['experiment_id'], c['pipeline_stage'], c['model'])].append(c)
summ = []
for (e, s, m), cs in sorted(g.items()):
    costs = [c['list_cost_usd'] for c in cs]
    uniq = {c['sample_id'] for c in cs}
    logged = [c for c in cs if c['cost_basis'] == 'logged_usage']
    lat = [c['latency_s'] for c in cs if c['latency_s']]
    summ.append({
        'experiment_id': e, 'pipeline_stage': s, 'model': m, 'unique_samples': len(uniq), 'api_requests': len(cs),
        'successful_requests': sum(c['request_status'] == 'success' for c in cs),
        'failed_billed_requests': sum(c['request_status'] != 'success' for c in cs),
        'retries': sum(1 for c in cs if (c['attempt'] or 1) > 1),
        'estimated_rows': len(cs) - len(logged),
        'total_input_tokens': sum(c['input_tokens'] or 0 for c in cs),
        'total_output_tokens': sum(c['output_tokens'] or 0 for c in cs),
        'total_thinking_tokens': sum(c['thinking_tokens'] or 0 for c in cs),
        'avg_input_tokens': round(sum(c['input_tokens'] or 0 for c in cs) / len(cs)),
        'avg_output_tokens': round(sum(c['output_tokens'] or 0 for c in logged) / max(1, len(logged))),
        'avg_thinking_tokens': round(sum(c['thinking_tokens'] or 0 for c in logged) / max(1, len(logged))),
        'total_list_usd': round(sum(costs), 4), 'total_actual_usd_derived': round(sum(costs) * ACT, 4),
        'mean_list_per_request': round(st.mean(costs), 5), 'median_list_per_request': round(st.median(costs), 5),
        'p90_list_per_request': round(pct(costs, .9), 5), 'max_list_per_request': round(max(costs), 5),
        'list_per_unique_sample': round(sum(costs) / len(uniq), 5),
        'mean_latency_s': round(st.mean(lat), 1) if lat else '',
    })

with open(OUT + '/module_cost_summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
    w.writeheader()
    w.writerows(summ)

KEYS = ['experiment_id', 'pipeline_stage', 'model', 'unique_samples', 'api_requests', 'failed_billed_requests', 'retries',
        'estimated_rows', 'avg_input_tokens', 'avg_output_tokens', 'avg_thinking_tokens', 'total_list_usd',
        'mean_list_per_request', 'median_list_per_request', 'p90_list_per_request', 'max_list_per_request',
        'list_per_unique_sample', 'mean_latency_s']
for s in summ:
    print(' | '.join(str(s[k]) for k in KEYS))
tot = collections.defaultdict(float)
for c in csvrows:
    tot[c['experiment_id']] += c['list_cost_usd']
print({k: round(v, 3) for k, v in tot.items()}, 'rows', len(csvrows))
