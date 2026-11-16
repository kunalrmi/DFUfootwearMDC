"""Generate the LaTeX tables of the revised manuscript from results/tables/*.csv."""
import sys, numpy as np, pandas as pd
T = sys.argv[1]
ALG = [a for a in ['LR', 'GBT', 'TFM', 'RF', 'MLP']]
V = pd.read_csv(f'{T}/all_variants.csv'); C = pd.read_csv(f'{T}/main_comparisons.csv')
ALG = [a for a in ALG if a in set(V.learner)]
NAMES = {'S1': 'S1 independent', 'S2': 'S2 stacking', 'S3': 'S3 chain', 'S4': 'S4 ens.\\ chains', 'S5': 'S5 powerset', 'S6': 'S6 multi-output'}
neg = lambda x: f'{x:+.1f}'.replace('-', '$-$')


def val(L, v, m):
    r = V[(V.learner == L) & (V.variant == v)]
    return None if r.empty else float(r[m].iloc[0])


def main_table():
    out = []
    for m, title in [('EM', 'Exact match (EM)'), ('SEM', 'Sub-exact match (SEM)')]:
        out.append(f'\\multicolumn{{{len(ALG) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\')
        best = {L: max(val(L, s, m) for s in NAMES if val(L, s, m) is not None) for L in ALG}
        for s in NAMES:
            cells = []
            for L in ALG:
                v = val(L, s, m)
                if v is None:
                    cells.append('--'); continue
                txt = f'{v:.1f}'
                if round(v, 1) == round(best[L], 1):
                    txt = f'\\textbf{{{txt}}}'
                if s != 'S1':
                    c = C[(C.learner == L) & (C.variant == s) & (C.measure == m)].iloc[0]
                    txt += f' ({neg(c["diff"])})' + ('$^{\\dagger}$' if c.holm < 0.05 else '')
                cells.append(txt)
            out.append(f'{NAMES[s]} & ' + ' & '.join(cells) + ' \\\\')
        out.append('\\midrule')
    body = '\n'.join(out[:-1])
    return ('\\begin{table}[t]\n\\centering\n\\caption{Clinical EM and SEM (\\%, mean of three repeats of five-fold cross-validation; '
            'all strategies enforce the rules). Parentheses: difference from S1 with the same algorithm (percentage points); bold: best value per algorithm; '
            '$^{\\dagger}$: Holm-adjusted $p<0.05$; --: not applicable (S6 requires a model shared across decisions).}\\label{tab:main}\n'
            '\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}l' + 'c' * len(ALG) + '@{}}\n\\toprule\n & '
            + ' & '.join(ALG) + ' \\\\\n\\midrule\n' + body + '\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n')


def abl_table():
    A = pd.read_csv(f'{T}/ablation_rules.csv'); E = pd.read_csv(f'{T}/error_propagation_em.csv')
    rows = []
    for L in ALG:
        def d(v, b, frame=A):
            r = frame[(frame.learner == L) & (frame.variant == v) & (frame.baseline == b)]
            return None if r.empty else r.iloc[0]
        r1, r3, rb = d('S1', 'S1_raw'), d('S3', 'S3_noprune'), d('S3', 'S1')
        tf = E[(E.learner == L) & (E.contrast == 'teacher-forced - greedy chain (acc)')].iloc[0]
        coh = val(L, 'S1_raw', 'coherent'), val(L, 'S3_noprune', 'coherent')
        ci = lambda r: f'{neg(r["diff"])} [{neg(r.lo90)}, {neg(r.hi90)}]'
        rows.append(f'{L} & {val(L, "S1_raw", "EM"):.1f} & {val(L, "S1", "EM"):.1f} & {val(L, "S3_noprune", "EM"):.1f} & {val(L, "S3", "EM"):.1f} & '
                    f'{coh[0]:.1f} & {coh[1]:.1f} & {ci(r1)} & {ci(rb)} & {ci(tf)} \\\\')
    return ('\\begin{table}[t]\n\\centering\n\\caption{Rule ablation and error propagation. EM (\\%) of independent classifiers (S1) and chains (S3) '
            'without and with the compatibility rules; coherent: \\% of prescriptions satisfying the rules without enforcement. Last three columns: EM differences '
            '(percentage points) with 90\\% intervals for enforcing the rules on S1, for learning dependencies beyond the rules (S3 with rules $-$ S1 with rules), '
            'and the per-decision accuracy gain when the chain receives the recorded instead of its predicted earlier decisions (teacher forcing, diagnostic only).}\\label{tab:abl}\n'
            '\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lcccccclll@{}}\n\\toprule\n'
            ' & \\multicolumn{2}{c}{S1 EM} & \\multicolumn{2}{c}{S3 EM} & \\multicolumn{2}{c}{Coherent} & Rules on S1 & Learned beyond rules & Teacher forcing (acc.) \\\\\n'
            '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n'
            ' & no rules & rules & no rules & rules & S1 & S3 & & & \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n')


def err_table():
    W = pd.read_csv(f'{T}/wrong_decisions_distribution.csv'); TM = pd.read_csv(f'{T}/timing.csv')
    rows = []
    for L in ALG:
        w = W[(W.learner == L) & (W.variant == 'S1')].iloc[0]
        ge3 = w['3'] + w['4'] + w['5']
        t = TM[TM.learner == L].set_index('strategy')
        s1 = t.loc['S1', 'fit'] + t.loc['S1', 'predict']
        ratio = lambda s: f'{(t.loc[s, "fit"] + t.loc[s, "predict"]) / s1:.1f}' if s in t.index else '--'
        rows.append(f'{L} & {w["0"]:.1f} & {w["1"]:.1f} & {w["2"]:.1f} & {ge3:.1f} & {s1:.1f} & {ratio("S2")} & {ratio("S3")} & {ratio("S4")} & {ratio("S5")} \\\\')
    return ('\\begin{table}[t]\n\\centering\n\\caption{Left: \\% of S1 prescriptions with 0, 1, 2 or at least 3 decisions that differ from the recorded prescription. '
            'Right: median training-plus-prediction time of S1 per fold (seconds) and of S2--S5 relative to S1 with the same algorithm. LR, GBT and RF ran on a 2-core CPU, TFM and the MLP on a GPU, so times are comparable only within an algorithm.}\\label{tab:err}\n'
            '\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lcccc|ccccc@{}}\n\\toprule\n'
            ' & \\multicolumn{4}{c|}{Differing decisions (S1)} & S1 (s) & \\multicolumn{4}{c}{Time relative to S1} \\\\\n'
            ' & 0 & 1 & 2 & $\\geq$3 & & S2 & S3 & S4 & S5 \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')


if __name__ == '__main__':
    open(f'{T}/table_main.tex', 'w').write(main_table())
    open(f'{T}/table_abl.tex', 'w').write(abl_table())
    open(f'{T}/table_err.tex', 'w').write(err_table())
    print(main_table()); print(abl_table()); print(err_table())
