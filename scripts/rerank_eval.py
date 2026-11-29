import json, os, numpy as np
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(f'{B}/rerank/items.jsonl', encoding='utf-8')]
C = json.load(open(f'{B}/rerank/scores_clf.json')); L = json.load(open(f'{B}/rerank/scores_lik.json')); tc = set(C['test_convs'])
for r in rows:
    ks = [f"{r['set']}|{r['id']}|{j}" for j in range(len(r['cands']))]
    r['y'] = np.array([c['y'] for c in r['cands']]); r['len'] = np.array([len(c['text']) for c in r['cands']])
    lc = np.array([L[k]['lc'] for k in ks]); lu = np.array([L[k]['lu'] for k in ks]); n = np.array([L[k]['n'] for k in ks])
    r['S'] = {'random': None, 'shortest': -r['len'].astype(float), 'longest': r['len'].astype(float), 'clf': np.array([C['clf'][k] for k in ks]),
              'PMI': lc - lu, 'PMI/tok': (lc - lu) / n, 'lc/tok': lc / n}
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
    r['S']['clf+PMI/tok'] = z(r['S']['clf']) + z(r['S']['PMI/tok'])
sets = {'real1 test20%': [r for r in rows if r['set'] == 'real1' and r['conv'] in tc], 'run1': [r for r in rows if r['set'] == 'run1']}
sets = {k: v for k, v in sets.items() if v}
def pick(r, s, mask=None):
    idx = np.arange(len(r['y'])) if mask is None else np.where(mask)[0]
    if r['S'][s] is None: return None, idx
    return idx[int(np.argmax(r['S'][s][idx]))], idx
def boot(q, f, n=1000):
    conv = {}
    for r in q: conv.setdefault(r['conv'], []).append(r)
    k = list(conv); g = np.random.default_rng(1); v = []
    for _ in range(n): v.append(f([r for c in g.choice(len(k), len(k)) for r in conv[k[c]]]))
    return np.nanpercentile(v, [2.5, 97.5])
def fitrate(q, s, half=False):
    a, ln = [], []
    for r in q:
        m = (r['len'] >= np.median(r['len'])) if half else None
        i, idx = pick(r, s, m)
        if i is None: a.append(r['y'][idx].mean()); ln.append(r['len'][idx].mean())
        else: a.append(r['y'][i]); ln.append(r['len'][i])
    return np.mean(a), np.median(ln)
def samelen(q, s, full=False):
    ok = n = 0
    for r in q:
        for i in range(len(r['y'])):
            for j in range(len(r['y'])):
                if r['y'][i] - r['y'][j] >= .99 and (full or max(r['len'][i], r['len'][j]) <= 1.3 * max(1, min(r['len'][i], r['len'][j]))):
                    n += 1; d = r['S'][s][i] - r['S'][s][j]; ok += (d > 0) + .5 * (d == 0)
    return ok / max(1, n), n
for name, q in sets.items():
    print(f'\n== {name}: {len(q)} items, {len({r["conv"] for r in q})} convs; oracle {np.mean([r["y"].max() for r in q]):.3f}')
    for s in ('random', 'shortest', 'longest', 'PMI', 'PMI/tok', 'lc/tok', 'clf', 'clf+PMI/tok'):
        f, l = fitrate(q, s); fh, lh = fitrate(q, s, True); line = f'{s:12} any: fits {f:.3f} medlen {l:4.0f} | longer half: fits {fh:.3f} medlen {lh:4.0f}'
        if s not in ('random',):
            a, n = samelen(q, s); af, nf = samelen(q, s, True); lo, hi = boot(q, lambda x: samelen(x, s)[0]); line += f' | same-length pairs {a:.3f} (CI {lo:.2f}-{hi:.2f}, n={n}) all pairs {af:.3f}'
        print(line)
# CI for clf vs random inside the longer half
for name, q in sets.items():
    d = lambda x: fitrate(x, 'clf', True)[0] - fitrate(x, 'random', True)[0]
    d2 = lambda x: fitrate(x, 'clf', False)[0] - fitrate(x, 'shortest', False)[0]
    print(name, 'clf - random (longer half): %.3f' % d(q), boot(q, d).round(3), '| clf - shortest: %.3f' % d2(q), boot(q, d2).round(3))
