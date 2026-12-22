"""Figure 2 of the paper (operating points), from data/. Usage: python scripts/figure2.py figure2.pdf"""
import gzip, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHOSEN = {'Llama': 's2', 'Coder-7B': 'm4', 'Coder-3B': 's6', 'Qwen-3B': 'm2', 'watt-tool-8B': 's6', 'BitAgent-8B': 's6', 'ToolACE-2-8B': 'm3',
          'CoALM-8B': 'm3', 'xLAM-2-8b': 's2', 'Hammer2.1-7b': 'm2_json', 'Hammer2.1-3b': 'default', 'xLAM-2-3b': 'm3'}
PANELS = [('Llama', 'Llama-3.1-8B', {'watt-tool-8B': ('watt-tool, BitAgent', -4, 15), 'BitAgent-8B': ('', 0, 0), 'ToolACE-2-8B': ('ToolACE-2', -13, 7), 'CoALM-8B': ('CoALM', 2, -11), 'xLAM-2-8b': ('xLAM-2', 6, -13)}),
          ('Coder-7B', 'Qwen2.5-Coder-7B', {'Hammer2.1-7b': ('Hammer2.1-7b', -4, -13)}), ('Coder-3B', 'Qwen2.5-Coder-3B', {'Hammer2.1-3b': ('Hammer2.1-3b', 0, 7)}), ('Qwen-3B', 'Qwen2.5-3B', {'xLAM-2-3b': ('xLAM-2', -14, 6)})]
INK, SEC, GRID, BLUE, ORANGE = '#1a1a19', '#5f5e5a', '#e7e6e2', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'pdf.fonttype': 42, 'axes.linewidth': .6})


def read(path):
    with gzip.open(os.path.join(ROOT, 'data', path), 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def point(model, text):
    r = read(f'main/live/{model}__{text}.jsonl.gz')
    rate = lambda b: np.mean([x['attempted_call'] for x in r if x['block'] == b])
    return rate('B'), rate('A')


def roc(pos, neg):
    s, y = np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind='mergesort')
    s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tpr, fpr = np.r_[0, np.cumsum(y)[last] / len(pos)], np.r_[0, np.cumsum(1 - y)[last] / len(neg)]
    keep = np.r_[fpr[1:] != fpr[:-1], True]
    return fpr[keep], tpr[keep]


fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.55), sharey=True, gridspec_kw={'width_ratios': [2, 1, 1, 1]})
for a, (base, title, specialists) in zip(axes, PANELS):
    sc = read(f'base_scores/{base}.jsonl.gz')
    a.plot(*roc(*(np.array([x['output_score'] for x in sc if x['block'] == b]) for b in 'AB')), color=SEC, lw=1.1, zorder=2)
    d, q = point(base, 'default'), point(base, CHOSEN[base])
    a.annotate('', q, d, arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1, shrinkA=4, shrinkB=4, mutation_scale=8), zorder=3)
    a.plot(*d, 'o', ms=6.5, mfc='white', mec=INK, mew=1.2, zorder=4)
    a.plot(*q, 'o', ms=7, color=BLUE, mec='white', mew=1, zorder=5)
    for m, (text, dx, dy) in specialists.items():
        r, w = point(m, 'default'), point(m, CHOSEN[m])
        a.plot([r[0], w[0]], [r[1], w[1]], color=ORANGE, lw=1, zorder=4)
        a.plot(*r, 'D', ms=4.8, mfc='white', mec=ORANGE, mew=1.1, zorder=5)
        a.plot(*w, 'D', ms=5.4, color=ORANGE, mec='white', mew=.7, zorder=6)
        a.annotate(text, w, (dx, dy), textcoords='offset points', fontsize=6.8, color=INK, ha='center')
    a.set_title(title, fontsize=8.5, color=INK, pad=5)
    a.set(xlim=(0, .85), ylim=(.9, 1.008), xticks=[.2, .4, .6, .8], yticks=[.9, .92, .94, .96, .98, 1])
    for j in (.2, .4, .6, .8):   # lines of equal J
        a.plot([.9 - j, 1.008 - j], [.9, 1.008], color='#c9c8c2', lw=.7, ls=(0, (3, 2)), zorder=1)
        if base == 'Llama':
            a.text(.905 - j, .9015, f'$J$={j:.1f}'.replace('0.', '.'), fontsize=5.8, color=SEC, ha='left', va='bottom')
    a.grid(color=GRID, lw=.5)
    a.set_axisbelow(True)
    a.tick_params(length=2, color=SEC, labelcolor=SEC)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color(SEC)
axes[0].set_ylabel('Call rate, must-call items (from .90)')
fig.supxlabel('Call rate, no-call items', fontsize=8, y=.1)
line = plt.Line2D
handles = [line([], [], color=SEC, lw=1.1, label='Base, thresholded'), line([], [], marker='o', ls='', mfc='white', mec=INK, mew=1.2, ms=6, label='Base, default prompt'),
           line([], [], marker='o', ls='', color=BLUE, ms=6.5, label='Base, chosen prompt'), line([], [], marker='D', ls='', mfc='white', mec=ORANGE, mew=1.1, ms=5, label='Specialist, default prompt'),
           line([], [], marker='D', ls='', color=ORANGE, ms=5.4, label='Specialist, chosen prompt')]
fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=7.2, bbox_to_anchor=(.5, -.02), handletextpad=.4, columnspacing=1.2)
fig.subplots_adjust(left=.07, right=.995, top=.91, bottom=.26, wspace=.09)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'figure2.pdf')
