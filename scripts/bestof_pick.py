import json, os, sys, statistics as st
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
norm = lambda t: t.replace(' ', '').strip()
def their_lines(ctx): return {norm(l) for m in ctx if m['role'] == 'assistant' for l in m['content'].split('\n') if len(norm(l)) >= 3}
def pools(row, ctx):
    seen, pool = set(), []
    hl = their_lines(ctx)
    for t, s, lp in zip(row['cands'], row['scores'], row['loop']):
        k = norm(t)
        if not k or lp or k in seen: continue
        if any(norm(l) in hl for l in t.split('\n') if len(norm(l)) >= 3): continue
        seen.add(k); pool.append((t, s))
    return pool or [(t, s) for t, s in zip(row['cands'], row['scores']) if norm(t)] or [(row['cands'][0], 0)]
def picks(row, ctx):
    p = pools(row, ctx); med = st.median(len(t) for t, _ in p)
    long_ = [x for x in p if len(x[0]) >= med]
    return {'best': max(long_, key=lambda x: x[1])[0], 'top': max(p, key=lambda x: x[1])[0], 'short': min(p, key=lambda x: len(x[0]))[0],
            'single': row['cands'][0].strip()}
if __name__ == '__main__':
    P = {x['id']: x for x in rd(f'{B}/judge/prompts_eval.jsonl')}
    _h = f'{B}/rlaif/run1/heldout.jsonl'
    H = {x['id']: x for x in rd(_h)} if os.path.exists(_h) else {}
    sets = [('eval', rd(f'{B}/rerank/bestof_eval.jsonl'), P)] + ([('held', rd(f'{B}/rerank/bestof_held.jsonl'), H)] if H else [])
    for name, rows, ctx in sets:
        pk = {r['id']: picks(r, ctx[r['id']]['context']) for r in rows}
        print(name, len(rows), 'usable unique/8', st.mean(len(pools(r, ctx[r['id']]['context'])) for r in rows))
        for k in ('single', 'best', 'top', 'short'):
            L = [len(v[k]) for v in pk.values()]; print('  ', k, 'median len', st.median(L), 'mean', round(st.mean(L), 1), '<=3:', sum(l <= 3 for l in L))
        print('   best==single', sum(v['best'] == v['single'] for v in pk.values()), 'best==top', sum(v['best'] == v['top'] for v in pk.values()))
        if name == 'eval':
            for k in ('best', 'top', 'single'):
                with open(f'{B}/judge/eval_bestof-{k}.jsonl', 'w', encoding='utf-8') as f:
                    for i, v in pk.items(): f.write(json.dumps({'id': i, 'cands': [v[k]]}, ensure_ascii=False) + '\n')
        else: json.dump(pk, open(f'{B}/rerank/held_picks.json', 'w'), ensure_ascii=False)
