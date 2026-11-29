"""Collect labelled candidates -> rerank/items.jsonl: {set,id,conv,context,cands:[{text,y,n}]}; y = mean of the connects votes."""
import json, os, glob, collections
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
J = f'{B}/judge'
JN = range(1, 1 + len(glob.glob(f'{B}/rlaif/real1/tasks_*.jsonl')))
out = []
# real1: SFT candidates on real contexts, two passes
tasks = {r['id']: r for j in JN for r in rd(f'{B}/rlaif/real1/tasks_{j}.jsonl')}
f1 = {}
for j in JN:
    p = f'{B}/rlaif/real1/ans1b_{j}.jsonl'
    for x in rd(p if os.path.exists(p) else f'{B}/rlaif/real1/ans1_{j}.jsonl'): f1[x['id']] = x['fits']
mp = json.load(open(f'{B}/rlaif/real1/map2.json')); f2 = {}
for j in JN:
    for x in rd(f'{B}/rlaif/real1/ans2_{j}.jsonl'): f2[x['id']] = {mp[x['id']][k]: v for k, v in x['fits'].items()}
pd = {x['id']: x for x in rd(f'{J}/prompts_dpo.jsonl')}
for i, t in tasks.items():
    out.append({'set': 'real1', 'id': i, 'conv': 'r' + i.rsplit('-', 1)[0], 'context': pd[i]['context'],
                'cands': [{'text': s, 'y': (f1[i][k] + f2[i][k]) / 2, 'n': 2} for k, s in t['options'].items()]})
# run1: candidates from the multi-turn chats, two judges (optional)
_st = f'{B}/rlaif/run1/state.json'
for p in (json.load(open(_st))['points'] if os.path.exists(_st) else []):
    if p.get('fits') and p.get('fits2'):
        out.append({'set': 'run1', 'id': p['id'], 'conv': p['conv'], 'context': p['context'],
                    'cands': [{'text': s, 'y': (p['fits'][k] + p['fits2'][k]) / 2, 'n': 2} for k, s in p['opt'].items()]})
os.makedirs(f'{B}/rerank', exist_ok=True)
with open(f'{B}/rerank/items.jsonl', 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
import numpy as np, random
for st in ('real1', 'run1'):
    q = [r for r in out if r['set'] == st]
    if not q: continue
    rnd = np.mean([np.mean([c['y'] for c in r['cands']]) for r in q]); best = np.mean([max(c['y'] for c in r['cands']) for r in q])
    sh = np.mean([min(r['cands'], key=lambda c: len(c['text']))['y'] for r in q]); lo = np.mean([max(r['cands'], key=lambda c: len(c['text']))['y'] for r in q])
    mixed = sum(len({c['y'] for c in r['cands']}) > 1 for r in q)
    print(f'{st:6} items {len(q)} cands {np.mean([len(r["cands"]) for r in q]):.1f} convs {len({r["conv"] for r in q})} | random {rnd:.3f} shortest {sh:.3f} longest {lo:.3f} oracle {best:.3f} | items with differing labels {mixed}')
