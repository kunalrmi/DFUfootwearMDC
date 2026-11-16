"""Reference predictors on the same folds and in-fold preprocessing: most frequent class per decision, and 1-NN
(copies the prescription of the closest training record, Hamming distance on one-hot inputs)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
import mdc_experiments as M
X, Y, classes, _ = M.load_data(sys.argv[1]); F = pd.read_csv(sys.argv[2]); spec = M.Spec(classes)
res = {'majority': [], '1-NN': []}
for rep in (1, 2, 3):
    f = F[f'rep{rep}'].values; em = {'majority': 0, '1-NN': 0}
    for k in range(5):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        p = M.Prep().fit(X.iloc[tr]); Ztr, _ = p.transform(X.iloc[tr], 'onehot'); Zte, _ = p.transform(X.iloc[te], 'onehot')
        maj = np.array([np.bincount(Y[tr, j], minlength=spec.K[j]).argmax() for j in range(spec.m)])
        em['majority'] += (Y[te] == maj).all(1).sum()
        cat = Ztr.shape[1] - 3
        d = (np.abs(Zte[:, None, :cat] - Ztr[None, :, :cat])).sum(2) + np.abs(Zte[:, None, cat:] - Ztr[None, :, cat:]).sum(2) / 3
        em['1-NN'] += (Y[te] == Y[tr][d.argmin(1)]).all(1).sum()
    for k_ in em: res[k_].append(100 * em[k_] / len(Y))
print({k: round(float(np.mean(v)), 1) for k, v in res.items()})
