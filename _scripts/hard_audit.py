import json,csv,collections,sys,os
R=sys.argv[1]
q=json.load(open(f'{R}/data/questions.json',encoding='utf-8'))
g=json.load(open(f'{R}/data/human_gt.json',encoding='utf-8'))
m=list(csv.DictReader(open(f'{R}/data/hard_mapping.csv',encoding='utf-8-sig')))
print('questions',len(q),'keys',sorted(q[0]),'ids',q[0]['id'],q[-1]['id'])
print('human_gt total',g.get('total_questions'),len(g['answers']),'keys',sorted(g['answers'][0]))
print('mapping',len(m))
qid={x['id']:x for x in q}; gid={a['question_id']:a for a in g['answers']}; mid={int(x['hard_id']):x for x in m}
print('id sets equal', set(qid)==set(gid)==set(mid)==set(range(200)))
print('video_file consistent', all(qid[i]['video_file']==gid[i]['video_file']==mid[i]['video_file']==f'video_{i:03d}.mp4' for i in range(200)))
print('mapping question==question_en', sum(mid[i]['question']==qid[i]['question_en'] for i in range(200)))
print('gt question==questions.question', sum(gid[i]['question']==qid[i]['question'] for i in range(200)))
# GT comparisons
gt=lambda a: a.get('selected',a['correct_answer'])
print('human_gt has selected field', sum('selected' in a for a in g['answers']))
print('human_gt.correct_answer == mapping idx', sum(gid[i]['correct_answer']==int(mid[i]['correct_answer_index']) for i in range(200)))
print('human_gt.correct_option == options[correct_answer]', sum(gid[i]['correct_option']==qid[i]['options'][gid[i]['correct_answer']] for i in range(200)))
print('mapping.correct_answer == options_en[mapping idx]', sum(mid[i]['correct_answer']==qid[i]['options_en'][int(mid[i]['correct_answer_index'])] for i in range(200)))
print('mapping.correct_answer in options_en (any idx)', sum(mid[i]['correct_answer'] in qid[i]['options_en'] for i in range(200)))
pos=[qid[i]['options_en'].index(mid[i]['correct_answer']) if mid[i]['correct_answer'] in qid[i]['options_en'] else None for i in range(200)]
print('options_en position of mapping answer == human_gt idx', sum(pos[i]==gid[i]['correct_answer'] for i in range(200)))
dis=[i for i in range(200) if gid[i]['correct_answer']!=int(mid[i]['correct_answer_index'])]
print('disagree ids (first 10)',dis[:10])
for i in dis[:3]:
    print(i,'gt',gid[i]['correct_answer'],'map',mid[i]['correct_answer_index'],'| en options',qid[i]['options_en'],'| map ans',mid[i]['correct_answer'])
# human annotators
for k in (1,2,3):
    h=json.load(open(f'{R}/human_results/human{k}.json',encoding='utf-8'))
    a={x['question_id']:x for x in h['answers']}
    print(f'human{k}',len(a),'keys',sorted(next(iter(a.values()))),
          'acc_vs_human_gt',round(100*sum(a[i].get('selected')==gid[i]['correct_answer'] for i in a)/len(a),2),
          'acc_vs_mapping',round(100*sum(a[i].get('selected')==int(mid[i]['correct_answer_index']) for i in a)/len(a),2))
# official model results
for f in sorted(os.listdir(f'{R}/model_results')):
    d=json.load(open(f'{R}/model_results/{f}',encoding='utf-8')); res=d['results']
    print(f,len(res),'meta',{k:v for k,v in d.items() if k!='results'} if isinstance(d,dict) else '', 
          'acc_vs_human_gt',round(100*sum(r.get('model_answer_index')==gid[r['question_id']]['correct_answer'] for r in res)/200,2),
          'acc_vs_mapping',round(100*sum(r.get('model_answer_index')==int(mid[r['question_id']]['correct_answer_index']) for r in res)/200,2),
          'answer None',sum(r.get('model_answer_index') is None for r in res))
print('example result keys',sorted(res[0]))
print('gt idx dist',collections.Counter(gid[i]['correct_answer'] for i in range(200)),'map idx dist',collections.Counter(int(mid[i]['correct_answer_index']) for i in range(200)))
