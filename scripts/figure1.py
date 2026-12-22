"""Figure 1 of the paper, from data/. Usage: python scripts/figure1.py figure1.pdf"""
import gzip, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHOSEN = {'Llama': 's2', 'Coder-7B': 'm4', 'Coder-3B': 's6', 'Qwen-3B': 'm2', 'watt-tool-8B': 's6', 'BitAgent-8B': 's6', 'ToolACE-2-8B': 'm3',
          'CoALM-8B': 'm3', 'xLAM-2-8b': 's2', 'Hammer2.1-7b': 'm2_json', 'Hammer2.1-3b': 'default', 'xLAM-2-3b': 'm3'}
PAIRS = [('watt-tool-8B', 'Llama'), ('BitAgent-8B', 'Llama'), ('ToolACE-2-8B', 'Llama'), ('CoALM-8B', 'Llama'), ('xLAM-2-8b', 'Llama'),
         ('Hammer2.1-7b', 'Coder-7B'), ('Hammer2.1-3b', 'Coder-3B'), ('xLAM-2-3b', 'Qwen-3B')]
INK, SEC, GRID, BLUE, ORANGE, MUTE = '#1a1a19', '#5f5e5a', '#e7e6e2', '#2a78d6', '#eb6834', '#a3a29c'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'pdf.fonttype': 42, 'axes.linewidth': .6})


def score(model, text, group='main'):
    with gzip.open(os.path.join(ROOT, 'data', group, 'live', f'{model}__{text}.jsonl.gz'), 'rt', encoding='utf-8') as f:
        r = [json.loads(line) for line in f]
    rate = lambda b: np.mean([x['attempted_call'] for x in r if x['block'] == b])
    return rate('A') - rate('B')


def style(a):
    a.set_axisbelow(True)
    a.tick_params(length=2, color=SEC, labelcolor=SEC)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color(SEC)


fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.95), gridspec_kw={'width_ratios': [2.15, 1]})
gap = []
for k, (s, base) in enumerate(PAIRS):
    y = -k
    for m, dy, col, mark, size in ((base, .17, BLUE, 'o', 5.6), (s, -.17, ORANGE, 'D', 4.6)):
        d, c = score(m, 'default'), score(m, CHOSEN[m])
        if CHOSEN[m] != 'default':
            a.plot([d, c], [y + dy] * 2, color=col, lw=1.1, zorder=2)
            a.plot(d, y + dy, mark, ms=size, mfc='white', mec=col, mew=1.1, zorder=3)
        a.plot(c, y + dy, mark, ms=size, color=col, mec='white', mew=.6, zorder=4)
        gap.append(c)
    v = gap[-2] - gap[-1]
    a.text(.945, y, ('+' if v >= 0 else '\N{MINUS SIGN}') + f'{abs(v):.3f}'[1:], va='center', ha='right', fontsize=7.6, color=INK, fontweight='bold' if v <= -.05 else 'normal')
a.text(.945, .72, 'base \N{MINUS SIGN} specialist,\nboth prompted', ha='right', va='bottom', fontsize=6.6, color=SEC, linespacing=.95)
a.set(xlim=(.18, .95), ylim=(-7.6, .62), yticks=[-k for k in range(8)], xticks=[.2, .3, .4, .5, .6, .7, .8])
a.set_yticklabels([f'{s}  ({base})' for s, base in PAIRS], color=INK, fontsize=7.6)
a.grid(axis='x', color=GRID, lw=.5)
a.set_xlabel('$J$: call rate on must-call items minus call rate on no-call items', fontsize=7.8, color=INK)
a.set_title('(a) Prompting the base and prompting the specialist', fontsize=8.4, color=INK, loc='left', pad=17, x=-.31)
style(a)
a.tick_params(axis='y', length=0, labelcolor=INK)

LINES = [('Coder-7B', BLUE, 'o', -.008), ('Hammer2.1-7b', ORANGE, 'D', 0), ('Coder-3B', MUTE, 'o', 0), ('Hammer2.1-3b', MUTE, 'D', .006), ('Qwen-3B', MUTE, 'o', .008), ('xLAM-2-3b', MUTE, 'D', -.004)]
for m, col, mark, dy in LINES:
    v = [score(m, 's2', g) - score(m, 'default', g) for g in ('main', 'penalty_on')]
    b.plot([0, 1], v, color=col, lw=1.6 if col != MUTE else 1, marker=mark, ms=4.6, mec='white', mew=.6, zorder=3 if col != MUTE else 2)
    b.annotate(m, (1, v[1] + dy), (6, 0), textcoords='offset points', va='center', fontsize=7.2, color=INK if col != MUTE else SEC)
b.axhline(0, color=SEC, lw=.8, zorder=1)
b.set(xlim=(-.12, 2.02), ylim=(-.09, .5), xticks=[0, 1], yticks=[0, .1, .2, .3, .4, .5])
b.set_xticklabels(['penalty\noff', 'penalty\non'], fontsize=7.6)
b.grid(axis='y', color=GRID, lw=.5)
b.set_ylabel('Change in $J$ from sentence s2', fontsize=7.8, color=INK)
b.set_title('(b) A serving default flips a prompt\N{RIGHT SINGLE QUOTATION MARK}s effect', fontsize=8.4, color=INK, loc='left', pad=17, x=-.24)
style(b)
line = plt.Line2D
h = [line([], [], marker='o', ls='', mfc='white', mec=BLUE, mew=1.1, ms=5.4, label='Base, default prompt'), line([], [], marker='o', ls='', color=BLUE, ms=5.6, label='Base, chosen prompt'),
     line([], [], marker='D', ls='', mfc='white', mec=ORANGE, mew=1.1, ms=4.6, label='Specialist, default prompt'), line([], [], marker='D', ls='', color=ORANGE, ms=4.8, label='Specialist, chosen prompt')]
fig.legend(handles=h, loc='lower left', ncol=4, frameon=False, fontsize=7.2, bbox_to_anchor=(.0, -.015), handletextpad=.3, columnspacing=1.1)
fig.subplots_adjust(left=.185, right=.995, top=.85, bottom=.235, wspace=.26)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'figure1.pdf')
