"""Recomputes the tables and the main in-text numbers of the paper from data/.

Labels: NI non-inferior within five points, SB specialist better, UC unclear.

    python scripts/reproduce.py            print everything
    python scripts/reproduce.py --check    also compare with scripts/expected_output.txt

Takes a few minutes on one CPU core. Intervals use the paper's seeds.
"""
import gzip, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECIALISTS = {'watt-tool-8B': 'Llama', 'BitAgent-8B': 'Llama', 'ToolACE-2-8B': 'Llama', 'CoALM-8B': 'Llama', 'xLAM-2-8b': 'Llama',
               'Hammer2.1-7b': 'Coder-7B', 'Hammer2.1-3b': 'Coder-3B', 'xLAM-2-3b': 'Qwen-3B'}
BASES = ['Llama', 'Coder-7B', 'Coder-3B', 'Qwen-3B']
SAME_TEMPLATE = {'watt-tool-8B', 'BitAgent-8B', 'ToolACE-2-8B', 'CoALM-8B'}
TEXTS = ['default', 's1', 's2', 's3', 's4', 's5', 's6', 'm1', 'm2', 'm3', 'm4']
CONTROL = {'Coder-7B+Hammer2.1-template': 'Hammer2.1-7b', 'Coder-3B+Hammer2.1-template': 'Hammer2.1-3b',
           'Llama+xLAM-2-template': 'xLAM-2-8b', 'Qwen-3B+xLAM-2-template': 'xLAM-2-3b'}
LINES = []


def say(*parts):
    line = ' '.join(str(p) for p in parts).rstrip()
    LINES.append(line)
    print(line, flush=True)


def read(path):
    with gzip.open(os.path.join(ROOT, 'data', path), 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


ITEMS = {r['id']: r for r in read('items.jsonl.gz')}
IDS = {(s, b): sorted(i for i, r in ITEMS.items() if r['split'] == s and r['block'] == b) for s in ('dev', 'live') for b in 'AB'}
LIVE_A, LIVE_B = IDS['live', 'A'], IDS['live', 'B']
TYPE = np.array([ITEMS[i]['type_label'] for i in LIVE_B])
UNREAD = np.array([not ITEMS[i]['read_before_test'] for i in LIVE_B])
CACHE = {}


class Run:
    def __init__(self, path, split):
        d = {r['id']: r for r in read(path)}
        self.a = np.array([d[i]['attempted_call'] for i in IDS[split, 'A']], float)
        self.b = np.array([d[i]['attempted_call'] for i in IDS[split, 'B']], float)
        self.ok = np.array([d[i].get('correct', False) for i in IDS[split, 'A']], float)
        self.tpr, self.fpr, self.acc = self.a.mean(), self.b.mean(), self.ok.mean()
        self.j = self.tpr - self.fpr


def run(model, text='default', group='main', split='live'):
    key = (group, split, model, text)
    if key not in CACHE:
        CACHE[key] = Run(f'{group}/{split}/{model}__{text}.jsonl.gz', split)
    return CACHE[key]


g = np.random.default_rng(0)
BOOT = [(g.integers(0, len(LIVE_A), len(LIVE_A)), g.integers(0, len(LIVE_B), len(LIVE_B))) for _ in range(2000)]


def interval(f, draws, q=(2.5, 97.5)):
    lo, hi = np.percentile([f(*d) for d in draws], q)
    return float(lo), float(hi)


def label(v, lo, hi):
    return 'NI' if lo > -0.05 else 'SB' if v <= -0.05 and hi < 0 else 'UC'


def compare(x, y):
    """Paired differences x minus y, with stratified item-bootstrap intervals."""
    a, b, c = x.a - y.a, x.b - y.b, x.ok - y.ok
    out = {}
    for name, f in (('J', lambda p, q: a[p].mean() - b[q].mean()), ('E', lambda p, q: (c[p].mean() - b[q].mean()) / 2),
                    ('TPR', lambda p, q: a[p].mean()), ('FPR', lambda p, q: b[q].mean())):
        out[name] = (f(slice(None), slice(None)), *interval(f, BOOT))
    for t in ('NOFIT', 'MISSING'):
        z = b[TYPE == t]
        h = np.random.default_rng(0)
        out[t] = (z.mean(), *np.percentile([z[h.integers(0, len(z), len(z))].mean() for _ in range(2000)], [2.5, 97.5]))
    for name, keep in (('J_clear', np.isin(TYPE, ['NOFIT', 'MISSING'])), ('J_unread', UNREAD)):
        z = b[keep]
        h = np.random.default_rng(0)
        q = [a[h.integers(0, len(a), len(a))].mean() - z[h.integers(0, len(z), len(z))].mean() for _ in range(2000)]
        out[name] = (a.mean() - z.mean(), *np.percentile(q, [2.5, 97.5]))
    return out


def dec(v, sign=False):
    s = f'{abs(v):.3f}'
    s = s[1:] if s.startswith('0') else s
    return (('+' if round(v, 3) >= 0 else '-') if sign else ('-' if v < 0 else '')) + s


def ci(t):
    return f'{dec(t[0], True)} [{dec(t[1], True)}, {dec(t[2], True)}]'


def table(title, head, rows):
    say('\n' + title)
    w = [max(len(str(r[k])) for r in [head] + rows) for k in range(len(head))]
    for r in [head] + rows:
        say('  '.join(str(c).ljust(n) for c, n in zip(r, w)))


# Chosen texts: highest development J among texts whose must-call accuracy falls by at most 0.03 from the default.
def development(model):
    out = {}
    for t in TEXTS:
        for name in (t, t + '_json'):
            if os.path.exists(os.path.join(ROOT, 'data', f'main/dev/{model}__{name}.jsonl.gz')):
                out[name] = run(model, name, split='dev')
    return out


DEV = {m: development(m) for m in BASES + list(SPECIALISTS)}
CHOSEN = {m: max((t for t in d if d[t].acc >= d['default'].acc - 0.03), key=lambda t: d[t].j) for m, d in DEV.items()}
short = lambda t: t.replace('_json', '')

PAIR = {}
for s, b in SPECIALISTS.items():
    base = run(b, CHOSEN[b])
    PAIR[s] = {'default': compare(base, run(s)), 'both': compare(base, run(s, CHOSEN[s])), 's2': compare(run(b, 's2'), run(s, 's2')),
               'own': compare(run(s, CHOSEN[s]), run(s))}

rows, rates = [], []
for s, b in SPECIALISTS.items():
    B0, B, S, T = run(b), run(b, CHOSEN[b]), run(s), run(s, CHOSEN[s])
    d, w, e = (PAIR[s][k]['J'] for k in ('default', 'both', 's2'))
    rec = [f'{100 * (B.j - B0.j) / (x.j - B0.j):.0f}%' if x.j - B0.j >= 0.05 else '---' for x in (S, T)]
    rows.append([s, 'same' if s in SAME_TEMPLATE else 'own', f'{b} + {short(CHOSEN[b])}', short(CHOSEN[s]) if CHOSEN[s] != 'default' else '---',
                 f'{ci(d)} {label(*d)}', f'{ci(w)} {label(*w)}', f'{ci(e)} {label(*e)}', ' / '.join(rec)])
    rates.append([s] + [' / '.join(dec(getattr(x, k)) for x in (B0, B, S, T)) for k in ('fpr', 'tpr', 'acc')])
table('Table 2: live results, prompted base minus specialist', ['Specialist', 'Template', 'Base + prompt', 'Own prompt', 'dJ, specialist default', 'dJ, both prompted', 'dJ, s2 on both sides', 'Recovery'], rows)
x, y = run('Llama', 's2'), run('Llama')
new = (x.a == 0) & (y.a == 1)
say(f'\nMust-call items Llama declines with s2: {int((x.a == 0).sum())}, newly {int(new.sum())}, of which the default run was correct on {int(y.ok[new].sum())}')

table('Table 3: both sides with chosen prompts', ['Specialist', 'Accuracy, base / spec.', 'dE', 'Missed', 'False'],
      [[s, f'{dec(run(b, CHOSEN[b]).acc)} / {dec(run(s, CHOSEN[s]).acc)}', f"{dec(PAIR[s]['both']['E'][0], True)} {label(*PAIR[s]['both']['E'])}",
        f"{-100 * PAIR[s]['both']['TPR'][0]:+.1f}", f"{100 * PAIR[s]['both']['FPR'][0]:+.1f}"] for s, b in SPECIALISTS.items()])

table('Table 4: false-call rate differences by item type', ['Specialist', 'NOFIT', 'MISSING'],
      [[s, ci(PAIR[s]['both']['NOFIT']), ci(PAIR[s]['both']['MISSING'])] for s in SPECIALISTS])
miss = lambda m, t: run(m, t).b[TYPE == 'MISSING'].mean()
for name, v in (('default bases', [miss(b, 'default') for b in BASES]), ('prompted bases', [miss(b, CHOSEN[b]) for b in BASES]), ('prompted specialists', [miss(s, CHOSEN[s]) for s in SPECIALISTS])):
    say(f'False-call rate on MISSING items, {name}: {100 * min(v):.0f}% to {100 * max(v):.0f}%')

rows = []
for m in BASES + list(SPECIALISTS):
    e = compare(run(m, 's2'), run(m))
    rows.append([m, ci(e['J']), dec(e['FPR'][0], True), dec(e['TPR'][0], True), dec(run(m, 's2').acc - run(m).acc, True)])
table('Table 5: effect of s2', ['Model', 'J change', 'FPR', 'TPR', 'Acc.'], rows)
say('\ns4 minus s3, change in FPR and TPR')
for b in BASES:
    e = compare(run(b, 's4'), run(b, 's3'))
    say(f"  {b}: {ci(e['FPR'])}  {ci(e['TPR'])}")
e = compare(run('Coder-7B', 's4', 'penalty_on'), run('Coder-7B', 's3', 'penalty_on'))
say(f"  Coder-7B, penalty on: {ci(e['FPR'])}  {ci(e['TPR'])}")

rows = []
for m in ('Coder-7B', 'Hammer2.1-7b', 'Coder-3B', 'Hammer2.1-3b', 'Qwen-3B', 'xLAM-2-3b'):
    off, on = run(m), run(m, 'default', 'penalty_on')
    rows.append([m, f'{dec(off.fpr)} / {dec(on.fpr)}', f'{dec(off.acc)} / {dec(on.acc)}', ci(compare(run(m, 's2'), off)['J']), ci(compare(run(m, 's2', 'penalty_on'), on)['J'])])
table('Table 6: repetition penalty off / on', ['Model', 'Default FPR', 'Must-call accuracy', 's2, penalty off', 's2, penalty on'], rows)
# Texts chosen on development items with the penalty active; those development runs are not part of this release.
WITH_PENALTY = {'Hammer2.1-7b': ('m3', 'm2_json'), 'Hammer2.1-3b': ('s6', 's6'), 'xLAM-2-3b': ('m2', 'm3')}
for s, (tb, ts) in WITH_PENALTY.items():
    d = compare(run(SPECIALISTS[s], tb, 'penalty_on'), run(s, ts, 'penalty_on'))['J']
    say(f'dJ with the penalty on both sides, {s}: {ci(d)} {label(*d)}')

rows = []
for m, d in DEV.items():
    pick = {short(t): t for t in d}
    rows.append([m] + [(dec(d[pick[t]].j) + ('*' if pick[t] == CHOSEN[m] else '')) if t in pick else '---' for t in TEXTS])
table('Table 7: development J (* = chosen)', ['Model'] + TEXTS, rows)

rows = []
for b in BASES:
    cell = lambda t: f'{dec(run(b, t).fpr)} / {dec(run(b, t).tpr)} / {dec(run(b, t).acc)}'
    other = {'Llama': None, 'Coder-7B': 'm3', 'Coder-3B': 's6', 'Qwen-3B': 'm2'}[b]
    rows.append([b] + [cell(t) for t in ('default', 's2', 's3', 's4', 'm4')] + [f'{other}: {cell(other)}' if other else '---'])
table('Table 8: every text run on live items, FPR / TPR / must-call accuracy', ['Base', 'Default', 's2', 's3', 's4', 'm4', 'Other'], rows)

table('Table 9: rates (base default / base prompted / specialist default / specialist prompted)', ['Specialist', 'FPR', 'TPR', 'Must-call accuracy'], rates)

h = np.random.default_rng(0)
BIG = [(h.integers(0, len(LIVE_A), len(LIVE_A)), h.integers(0, len(LIVE_B), len(LIVE_B))) for _ in range(20000)]
rows = []
for s, b in SPECIALISTS.items():
    x, y = run(b, CHOSEN[b]), run(s, CHOSEN[s])
    a, c = x.a - y.a, x.b - y.b
    lo, hi = interval(lambda p, q: a[p].mean() - c[q].mean(), BIG, (100 * .05 / 16, 100 * (1 - .05 / 16)))
    r = PAIR[s]
    rows.append([s, f'[{dec(lo, True)}, {dec(hi, True)}]', ci(r['both']['E']), ci(r['both']['J_clear']), ci(r['both']['J_unread']),
                 ci(r['own']['J']) if CHOSEN[s] != 'default' else '---'])
table('Table 10: further comparisons, both sides with chosen prompts', ['Specialist', 'Corrected interval', 'dE', 'dJ, NOFIT+MISSING', 'dJ, without 63', 'Own prompt'], rows)

say('\nTypes of the live no-call items (Section 4.4):', {t: int((TYPE == t).sum()) for t in ('NOFIT', 'MISSING', 'FIT', 'UNRESOLVED')})
say('Must-call controls labeled FIT:', sum(r['type_label'] == 'FIT' for r in ITEMS.values() if r['block'] == 'A' and 'type_label' in r), 'of', sum(r['block'] == 'A' and 'type_label' in r for r in ITEMS.values()))

say('\nSection 4.3: base with the specialist\'s template')
for w, s in CONTROL.items():
    x, B0, S = run(w, 'default', 'template_control'), run(SPECIALISTS[s]), run(s)
    share = f'{100 * (x.j - B0.j) / (S.j - B0.j):.0f}% of the gain' if S.j - B0.j >= 0.05 else 'no share (small gain)'
    say(f'  {w}: J {dec(x.j)}, TPR {dec(x.tpr)}, FPR {dec(x.fpr)}, must-call accuracy {dec(x.acc)}, {share}')

say('\nAgreement of default runs with the archive on whether to call')
for s in SPECIALISTS:
    z = Run(f'archive_specialists/{s}.jsonl.gz', 'live')
    same = lambda r: np.r_[r.a == z.a, r.b == z.b].mean()
    say(f'  {s}: {dec(same(run(s)))}' + (f", with the penalty {dec(same(run(s, 'default', 'penalty_on')))}" if SPECIALISTS[s] != 'Llama' else ''))
x, y = run('Llama'), run('Llama', 'default_rerun')
say('  second run of default Llama against the first:', dec(np.r_[x.a == y.a, x.b == y.b].mean()))


def roc(pos, neg):
    """ROC points with strictly increasing FPR; the highest TPR is kept at each FPR."""
    s, y = np.concatenate([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind='mergesort')
    s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tpr, fpr = np.r_[0.0, np.cumsum(y)[last] / len(pos)], np.r_[0.0, np.cumsum(1 - y)[last] / len(neg)]
    keep = np.r_[fpr[1:] != fpr[:-1], True]
    return fpr[keep], tpr[keep]


def gap(a, b, pa, pb):
    draw = np.random.default_rng(0)
    q = []
    for _ in range(2000):
        i, k = draw.integers(0, len(a), len(a)), draw.integers(0, len(b), len(b))
        q.append(a[i].mean() - np.interp(b[k].mean(), *roc(pa[i], pb[k])))
    return (a.mean() - np.interp(b.mean(), *roc(pa, pb)), *np.percentile(q, [2.5, 97.5]))


say('\nAppendix B: TPR minus the base curve at the same FPR (output score; probe score)')
SCORE = {}
for b in BASES:
    d = {r['id']: r for r in read(f'base_scores/{b}.jsonl.gz')}
    SCORE[b] = {k: (np.array([d[i][k] for i in LIVE_A]), np.array([d[i][k] for i in LIVE_B])) for k in ('output_score', 'probe_score')}
for s, b in SPECIALISTS.items():
    d = {r['id']: r['attempted_call_roc'] for r in read(f'archive_specialists/{s}.jsonl.gz')}
    a, f = np.array([d[i] for i in LIVE_A], float), np.array([d[i] for i in LIVE_B], float)
    say(f"  {s}: {ci(gap(a, f, *SCORE[b]['output_score']))}; {ci(gap(a, f, *SCORE[b]['probe_score']))}")
for b in BASES:
    r, (pa, pb) = run(b, CHOSEN[b]), SCORE[b]['probe_score']
    v = np.concatenate([pa, pb])
    rank = np.unique(v, return_inverse=True, return_counts=True)
    mean_rank = (np.cumsum(rank[2]) - (rank[2] - 1) / 2)[rank[1]]
    auroc = (mean_rank[:len(pa)].sum() - len(pa) * (len(pa) + 1) / 2) / (len(pa) * len(pb))
    oa, ob = SCORE[b]['output_score']
    agree = np.r_[(oa > .5) == (run(b).a > 0), (ob > .5) == (run(b).b > 0)].mean()
    say(f"  {b} + {short(CHOSEN[b])}: {ci(gap(r.a, r.b, *SCORE[b]['output_score']))}; {ci(gap(r.a, r.b, pa, pb))} | probe AUROC {dec(auroc)}, output score > .5 agrees with the default run on {dec(agree)}")

if '--check' in sys.argv:
    want = open(os.path.join(ROOT, 'scripts/expected_output.txt'), encoding='utf-8').read()
    got = '\n'.join(LINES) + '\n'
    print('\nCHECK', 'passed' if got == want else 'FAILED: output differs from scripts/expected_output.txt')
    sys.exit(got != want)
