import json,sys
for p in sys.argv[1:]:
    print('##',p)
    for l in open(p,encoding='utf-8'):
        r=json.loads(l)
        m=next((m for m in r.get('model_stats',[]) if m['model']=='gemini-4-neon'),{})
        q=r.get('quota',{})
        print(r.get('time'),r.get('label'),'| neon req',m.get('requests'),'in',m.get('input_tokens'),'out',m.get('output_tokens'),'cr',m.get('cache_read_tokens'),'list',round(m.get('cost',0),4),'act',round(m.get('actual_cost',0),4),'| quota rem',q.get('remaining'),'lim',q.get('limit'))
