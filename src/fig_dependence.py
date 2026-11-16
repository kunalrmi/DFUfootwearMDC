"""Fig.: the chain's teacher-forced gain over S1, split into the part recovered by coherent decoding (deployed),
the further part implied by the rules once the parent is known (oracle-parent) and the residual dependence."""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
T, OUT = sys.argv[1], sys.argv[2]
D = pd.read_csv(f'{T}/dependence.csv').set_index('learner')
Ls = [L for L in ['LR', 'GBT', 'TFM', 'RF', 'MLP'] if L in D.index and D.loc[L, 'share_oracle'] <= 100]
plt.rcParams.update({'font.size': 6.5, 'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'pdf.fonttype': 42, 'axes.linewidth': 0.5})
seg = [('recovered by decoding', '#4a5568'), ('implied by rules (parent known)', '#a0aec0'), ('residual', '#ed8936')]
fig, ax = plt.subplots(figsize=(3.4, 0.38 * len(Ls) + 0.55))
for i, L in enumerate(Ls):
    G = D.loc[L, 'G']; d = D.loc[L, 'share_deployed'] / 100; o = D.loc[L, 'share_oracle'] / 100; left = 0
    for (lab, c), v in zip(seg, [d * G, max(o - d, 0) * G, max(1 - o, 0) * G]):
        ax.barh(i, v, left=left, height=0.62, color=c, lw=0)
        if v / G > 0.08:
            ax.text(left + v / 2, i, f'{100 * v / G:.0f}%', ha='center', va='center', fontsize=5.5, color='#222' if c == '#a0aec0' else 'white')
        left += v
    ax.text(left + 0.02, i, f'{G:.2f}', va='center', fontsize=5.5, color='#444')
ax.set_yticks(range(len(Ls))); ax.set_yticklabels(Ls); ax.invert_yaxis(); ax.set_xlim(0, D.G.max() * 1.15)
ax.set_xlabel("Chain's teacher-forced log-loss gain over S1 (nats per record)")
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in seg], [l for l, _ in seg], frameon=False, fontsize=5.5, loc='lower center',
           bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=0.9, columnspacing=0.9)
fig.subplots_adjust(left=0.1, right=0.97, top=0.97, bottom=0.42 if len(Ls) <= 3 else 0.3)
fig.savefig(OUT, metadata={'CreationDate': None, 'Creator': None, 'Producer': None}); fig.savefig(OUT.replace('.pdf', '.png'), dpi=250)
