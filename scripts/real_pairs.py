"""Build connects/doesn't-connect pairs from the two labelling passes in rlaif/real1.
chosen = best-ranked reply both passes call fit, rejected = reply both call unfit.
Usage: real_pairs.py            (report + write rlaif/real1/rlaif_pairs.jsonl)"""
import json, os, random, statistics as st
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f'{B}/rlaif/real1'
RATIO, PER_ITEM = 2, 2
rd = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
import glob
JN = range(1, 1 + len([p for p in glob.glob(f'{D}/tasks_*.jsonl')]))     # number of label files
tasks = {r['id']: r for j in JN for r in rd(f'{D}/tasks_{j}.jsonl')}
judge1 = {r['id']: j for j in JN for r in rd(f'{D}/tasks_{j}.jsonl')}
f1 = {}
for j in JN:
    p = f'{D}/ans1b_{j}.jsonl'          # a redo replaces the first answers
    for x in rd(p if os.path.exists(p) else f'{D}/ans1_{j}.jsonl'):
        f1[x['id']] = x['fits']
mp = json.load(open(f'{D}/map2.json'))
f2, judge2 = {}, {}
for j in JN:
    ids = {r['id']: r for r in rd(f'{D}/tasks2_{j}.jsonl')}
    for x in rd(f'{D}/ans2_{j}.jsonl'):
        assert x['id'] in ids and set(x['fits']) == set(ids[x['id']]['options']), (j, x['id'])
        f2[x['id']] = {mp[x['id']][k]: v for k, v in x['fits'].items()}
        judge2[x['id']] = j
assert set(f1) == set(f2) == set(tasks), (len(f1), len(f2), len(tasks))

def kappa(prs):
    n = len(prs); po = sum(a == b for a, b in prs) / n
    a = sum(x for x, _ in prs) / n; b = sum(y for _, y in prs) / n
    pe = a * b + (1 - a) * (1 - b)
    return po, (po - pe) / (1 - pe) if pe < 1 else 0.0, a, b
prs = lambda ids: [(f1[i][k], f2[i][k]) for i in ids for k in tasks[i]['options']]
def show(name, ids):
    po, k, a, b = kappa(prs(ids)); print(f'{name:10} n={len(prs(ids)):4} pass1 {a:.0%} pass2 {b:.0%} agree {po:.0%} kappa {k:.2f}')
show('all', tasks)
for j in JN: show(f'pass1 j{j}', [i for i in tasks if judge1[i] == j])
for j in JN: show(f'pass2 j{j}', [i for i in tasks if judge2[i] == j])

_rk = f'{B}/judge/ranked_Qwen3-14B-Base.jsonl'
rank = {r['id']: r['ranking'] for r in rd(_rk)} if os.path.exists(_rk) else {}
prompts = {r['id']: r for r in rd(f'{B}/judge/prompts_dpo.jsonl')}
import re
GARBAGE = re.compile(r'[À-ÿĀ-ɏḀ-ỿЀ-ӿ฀-๿가-힣ぁ-ヿ]|\][一-鿿](?:\n|$)|\n\s*\n')   # stray scripts, "]字" at line end, blank lines
ok = lambda a, b: max(len(a), len(b)) <= RATIO * max(1, min(len(a), len(b)))
rng, out, items = random.Random(0), [], 0
for i, t in tasks.items():
    o = t['options']
    pos = lambda s: rank[i].index(s) if s in rank.get(i, []) else 99
    good = sorted({s for k, s in o.items() if f1[i][k] and f2[i][k] and not GARBAGE.search(s)}, key=pos)
    bad = sorted({s for k, s in o.items() if not f1[i][k] and not f2[i][k]}, key=pos)
    n, used = 0, set()
    for b in bad:
        c = [g for g in good if g != b and g not in used and ok(g, b)] or [g for g in good if g != b and ok(g, b)]
        if c and n < PER_ITEM:                       # longer (or equal) than the bad reply first, then rank
            g = min(c, key=lambda g: (len(g) < len(b), pos(g)))
            used.add(g); n += 1
            out.append({'id': i, 'context': prompts[i]['context'], 'chosen': g, 'rejected': b, 'kind': 'real'})
    items += n > 0
raw = len(out)
def share(L): return sum(len(r['chosen']) < len(r['rejected']) for r in L), sum(len(r['chosen']) > len(r['rejected']) for r in L)
def run1():
    p = f'{B}/rlaif/run1/rlaif_pairs.jsonl'
    if not os.path.exists(p): return []
    return [r for r in rd(p) if r['kind'] == 'fit' and not GARBAGE.search(r['chosen']) and ok(r['chosen'], r['rejected'])]
fit1 = run1()
combo = fit1 + out
# drop pairs where chosen is shorter, largest gap first, until shorter <= longer + 10% of the total
rng.shuffle(combo)
combo.sort(key=lambda r: len(r['chosen']) - len(r['rejected']))      # most-shortening first
while True:
    sh, lo = share(combo)
    if sh <= lo + 0.1 * len(combo): break
    combo.pop(0)
rng.shuffle(combo)
with open(f'{D}/rlaif_pairs.jsonl', 'w', encoding='utf-8') as f:
    for r in combo: f.write(json.dumps(r, ensure_ascii=False) + '\n')
from collections import Counter
print('raw real', raw, 'from', items, 'items; run1 fit', len(fit1), '->', len(combo), Counter(r['kind'] for r in combo))
lc = [len(r['chosen']) for r in combo]; lr = [len(r['rejected']) for r in combo]
print('median length', st.median(lc), 'vs', st.median(lr), 'mean', round(st.mean(lc), 1), round(st.mean(lr), 1), 'shorter/longer', share(combo))
