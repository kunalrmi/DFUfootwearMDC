"""Offloading-footwear MDC experiments: in-fold preprocessing, all strategies (S1-S6), rule ablation,
error-propagation, error-distribution, powerset diagnostics, dependence analysis, learning curve and timings.

Usage
  python mdc_experiments.py run     --data structured_coded.csv --folds folds.csv --out results --learners LR,GBT,RF
  python mdc_experiments.py run     --data structured_coded.csv --folds folds.csv --out results --learners TFM        (GPU)
  python mdc_experiments.py analyse --data structured_coded.csv --out results

Each (learner, repeat, fold) is saved to results/raw/<learner>_r<rep>_f<fold>.pkl as soon as it is done,
so an interrupted run resumes where it stopped. Only the structured, coded fields are used; free-text
columns are dropped on loading and never read.
"""
import argparse, glob, itertools, json, math, os, pickle, sys, time, warnings
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------
FREE_TEXT = ['Other_Comorbidities_Notes', 'Additional_Target_Details', 'Skin_Tissue_Condition_Notes',
             'Other_Deformity_Details', 'Amputation_Details', 'Other_Activity_Details',
             'Previous_Footwear_Issue_Details', 'Additional_Clinical_Context']
ID_COLS = ['Case_ID', 'split']
NUMERIC = ['Age_Years', 'BMI_kg_m2', 'Peak_Plantar_Pressure_kPa']

# 26 modelled decisions in the domain order of Table 1 (also the chain order of S3)
DOMAINS = [
    ('Fastener', ['Fastener_Type']),
    ('Rocker', ['Rocker_Profile', 'Rocker_Angle', 'Rocker_Apex_Position', 'Rocker_Apex_Angle_Direction']),
    ('Outsole', ['Outsole_Heavy_Duty_Work']),
    ('Relasting', ['Relast_Forefoot', 'Relast_Midfoot', 'Relast_Hindfoot']),
    ('Wedge', ['Wedge_Forefoot_Direction', 'Wedge_Midfoot_Direction', 'Wedge_Hindfoot_Direction', 'Wedge_Forefoot_Magnitude']),
    ('Insole additions', ['Insole_Metatarsal_Bar', 'Insole_Metatarsal_Dome', 'Insole_Metatarsal_Pad',
                          'Insole_Localised_Deflection', 'Insole_First_Ray_Drop']),
    ('Insole targets', ['Insole_Target_Forefoot', 'Insole_Target_Hallux', 'Insole_Target_Lesser_Digits',
                        'Insole_Target_1st_MTH', 'Insole_Target_4th_5th_MTH', 'Insole_Target_IPJ_2_3',
                        'Insole_Target_Hindfoot', 'Insole_Target_Heel']),
]
DECISIONS = [d for _, ds in DOMAINS for d in ds]
DOMAIN_OF = {d: dom for dom, ds in DOMAINS for d in ds}
# fields derived from the modelled decisions (not predicted, not evaluated)
DERIVED = ['Wedge_Forefoot', 'Wedge_Midfoot', 'Wedge_Hindfoot', 'Wedge_Midfoot_Magnitude', 'Wedge_Hindfoot_Magnitude',
           'Outsole_Stiffened_Reinforced', 'Insole_Target_Midfoot', 'Insole_Target_IPJ_4_5']
NONE_LABEL = {'Rocker_Profile': 'No rocker indicated', 'Rocker_Angle': 'No rocker angle indicated',
              'Rocker_Apex_Position': 'No apex position indicated',
              'Rocker_Apex_Angle_Direction': 'No apex angle/direction modification indicated',
              'Wedge_Forefoot_Direction': 'No wedge direction indicated',
              'Wedge_Forefoot_Magnitude': 'No wedge magnitude indicated'}
# compatibility rules: (parent, child) are "none" together
RULES = [('Rocker_Profile', 'Rocker_Angle'), ('Rocker_Profile', 'Rocker_Apex_Position'),
         ('Rocker_Profile', 'Rocker_Apex_Angle_Direction'), ('Wedge_Forefoot_Direction', 'Wedge_Forefoot_Magnitude')]
GROUPS = [['Rocker_Profile', 'Rocker_Angle', 'Rocker_Apex_Position', 'Rocker_Apex_Angle_Direction'],
          ['Wedge_Forefoot_Direction', 'Wedge_Forefoot_Magnitude']]


def load_data(path):
    if path.endswith('.csv'):
        # structured_coded.csv: the coded dataset used in all previous experiments (65 inputs, 41 prescription fields)
        d = pd.read_csv(path).set_index('Case_ID')
        first_out = d.columns.get_loc('Fastener_Type')
        X = d.iloc[:, :first_out].drop(columns=[c for c in FREE_TEXT if c in d.columns], errors='ignore')
        W = d.iloc[:, first_out:].copy()
        W['Wedge_Forefoot_Magnitude'] = W['Wedge_Forefoot_Magnitude'].replace({'High': 'Medium'})   # medium and high merged
        W.loc[W.Fastener_Type == 'BOA', 'Fastener_Type'] = np.nan                                  # 13 dial-lace records removed
    else:
        inp = pd.read_excel(path, sheet_name='inputs')
        tl = pd.read_excel(path, sheet_name='targets_long')
        inp = inp.drop(columns=[c for c in FREE_TEXT if c in inp.columns])      # never used
        X = inp.set_index('Case_ID').drop(columns=['split'], errors='ignore')
        W = tl.pivot(index='Case_ID', columns='Output_Variable', values='Gold_Value')
        m = W.Wedge_Forefoot_Magnitude.isna() & (W.Wedge_Forefoot_Direction != NONE_LABEL['Wedge_Forefoot_Direction'])
        W.loc[m, 'Wedge_Forefoot_Magnitude'] = 'Medium'
    assert X.shape[1] == 65, f'expected 65 coded input fields, found {X.shape[1]}'
    keep = W.Fastener_Type.notna()
    W = W[keep]; X = X.loc[W.index]
    Y = W[DECISIONS]
    assert Y.notna().all().all() and len(Y) == 487, (len(Y), Y.isna().sum().sum())
    classes = {d: sorted(Y[d].unique()) for d in DECISIONS}
    Yi = np.column_stack([Y[d].map({c: i for i, c in enumerate(classes[d])}).values for d in DECISIONS]).astype(int)
    # row-wise, label-agnostic coding of deformity severity (no data-dependent fitting)
    sev = X['Deformity_Severity'].astype(object)
    sev[sev.isna() & (X['Deformity_Present'] == 'No')] = 'Not applicable'
    sev[sev.isna()] = 'Not documented'
    X['Deformity_Severity'] = sev
    return X, Yi, classes, W


class Spec:
    """Indices and allowed combinations derived from the class lists."""
    def __init__(self, classes):
        self.K = [len(classes[d]) for d in DECISIONS]
        self.m = len(DECISIONS)
        self.idx = {d: i for i, d in enumerate(DECISIONS)}
        self.none = {self.idx[d]: classes[d].index(lab) for d, lab in NONE_LABEL.items()}
        self.rules = [(self.idx[p], self.idx[c]) for p, c in RULES]
        self.groups = []
        for g in GROUPS:
            gi = [self.idx[d] for d in g]
            combos = [c for c in itertools.product(*[range(self.K[j]) for j in gi]) if self.coherent_partial(dict(zip(gi, c)))]
            self.groups.append((gi, np.array(combos)))
        self.offsets = np.concatenate([[0], np.cumsum(self.K)])
        self.domains = [(dom, [self.idx[d] for d in ds]) for dom, ds in DOMAINS]

    def coherent_partial(self, assign):
        for p, c in self.rules:
            if p in assign and c in assign and ((assign[p] == self.none[p]) != (assign[c] == self.none[c])):
                return False
        return True

    def coherent_rows(self, Y):
        ok = np.ones(len(Y), bool)
        for p, c in self.rules:
            ok &= (Y[:, p] == self.none[p]) == (Y[:, c] == self.none[c])
        return ok


def decode(P, spec):
    """Coherent decoding (Eq. 2): per rule-linked group, the compatible combination with the largest product of
    marginal probabilities; other decisions take their most probable value."""
    Y = np.column_stack([p.argmax(1) for p in P])
    for gi, combos in spec.groups:
        lp = sum(np.log(np.clip(P[j][:, combos[:, t]], 1e-12, None)) for t, j in enumerate(gi))
        best = combos[lp.argmax(1)]
        Y[:, gi] = best
    return Y


# ----------------------------------------------------------------------------------------------
# 2. Folds: iterative stratification (Sechidis et al. 2011) over the one-hot classes of all decisions
# ----------------------------------------------------------------------------------------------
def iterative_stratification(Yi, spec, k, seed):
    rng = np.random.default_rng(seed)
    L = np.zeros((len(Yi), spec.offsets[-1]), bool)
    for j in range(spec.m):
        L[np.arange(len(Yi)), spec.offsets[j] + Yi[:, j]] = True
    n = len(L); remaining = np.ones(n, bool); fold = -np.ones(n, int)
    c_k = np.full(k, n / k); c_kl = np.tile(L.sum(0) / k, (k, 1))
    while remaining.any():
        counts = L[remaining].sum(0).astype(float); counts[counts == 0] = np.inf
        l = int(np.argmin(counts))
        ex = np.where(remaining & L[:, l])[0]; rng.shuffle(ex)
        for e in ex:
            cand = np.flatnonzero(c_kl[:, l] == c_kl[:, l].max())
            if len(cand) > 1:
                cand = cand[c_k[cand] == c_k[cand].max()]
            f = rng.choice(cand)
            fold[e] = f; remaining[e] = False; c_k[f] -= 1; c_kl[f] -= L[e]
    return fold


# ----------------------------------------------------------------------------------------------
# 3. In-fold preprocessing (fitted on the training fold only)
# ----------------------------------------------------------------------------------------------
class Prep:
    def __init__(self, min_level=10):
        self.min_level = min_level

    def fit(self, X):
        X = X.copy()
        cols = [c for c in X.columns if X[c].nunique(dropna=False) > 1]                    # constant in training fold
        cats = [c for c in cols if c not in NUMERIC]
        self.maps = {}
        for c in cats:                                                                      # pool rare levels
            vc = X[c].astype(str).value_counts()
            rare = vc[vc < self.min_level].index.tolist()
            target = '__rare__'
            if rare and vc[rare].sum() < self.min_level:
                target = vc.index[0]                                                        # still rare: most frequent level
            self.maps[c] = (set(vc.index) - set(rare), target if rare else vc.index[0])
            X[c] = self._map(X[c], c)
        cols = [c for c in cols if X[c].nunique() > 1]
        dup = set()                                                                         # duplicates in training fold
        codes = {c: pd.factorize(X[c].astype(str))[0] for c in cols}
        for a, b in itertools.combinations(cols, 2):
            if b in dup or a in dup:
                continue
            if len(set(zip(codes[a], codes[b]))) == len(set(codes[a])) == len(set(codes[b])):
                dup.add(b)
        self.cols = [c for c in cols if c not in dup]
        self.cats = [c for c in self.cols if c not in NUMERIC]
        self.nums = [c for c in self.cols if c in NUMERIC]
        Xt = self._apply(X[self.cols])
        from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(Xt[self.cats].astype(str))
        self.ord = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(Xt[self.cats].astype(str))
        self.sc = StandardScaler().fit(Xt[self.nums].astype(float))
        self.info = dict(n_inputs=len(self.cols), n_cat=len(self.cats), n_num=len(self.nums), dropped_dup=sorted(dup))
        return self

    def _map(self, s, c):
        keep, target = self.maps[c]
        s = s.astype(str)
        return s.where(s.isin(keep), target)

    def _apply(self, X):
        X = X.copy()
        for c in self.cats:
            X[c] = self._map(X[c], c)
        return X

    def transform(self, X, kind):
        X = self._apply(X[self.cols])
        num = self.sc.transform(X[self.nums].astype(float))
        if kind == 'onehot':
            return np.hstack([self.ohe.transform(X[self.cats].astype(str)), num]).astype(np.float32), None
        o = self.ord.transform(X[self.cats].astype(str))
        mask = np.array([True] * o.shape[1] + [False] * num.shape[1])
        return np.hstack([o, X[self.nums].astype(float).values]).astype(np.float32), mask


# ----------------------------------------------------------------------------------------------
# 4. Classifiers (one interface for every algorithm)
# ----------------------------------------------------------------------------------------------
ENC = {'LR': 'onehot', 'RF': 'onehot', 'MLP': 'onehot', 'GBT': 'ordinal', 'TFM': 'ordinal'}
REG = {}   # stronger-regularisation variants for the targeted sensitivity analyses


class Clf:
    def __init__(self, alg, cat_mask=None, reg=False):
        self.alg, self.mask, self.reg = alg, cat_mask, reg

    def fit(self, X, y, K):
        self.K = K; self.cls = np.unique(y)
        if len(self.cls) == 1:
            self.const = self.cls[0]; return self
        self.const = None
        a = self.alg
        if a == 'LR':
            from sklearn.linear_model import LogisticRegression
            self.m = LogisticRegression(C=0.1 if self.reg else 1.0, max_iter=3000)
        elif a == 'GBT':
            from sklearn.ensemble import HistGradientBoostingClassifier
            mask = None if self.mask is None else np.concatenate([self.mask, np.zeros(X.shape[1] - len(self.mask), bool)])
            self.m = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, learning_rate=0.1,
                                                    min_samples_leaf=20 if self.reg else 5, l2_regularization=1.0 if self.reg else 0.0,
                                                    categorical_features=mask, random_state=0)
        elif a == 'RF':
            from sklearn.ensemble import RandomForestClassifier
            self.m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5 if self.reg else 1, n_jobs=-1, random_state=0)
        elif a == 'TFM':
            self.m = make_tabpfn()
        elif a == 'MLP':
            self.m = TorchMLP([K]); self.m.fit(X, [y]); return self
        self.m.fit(X, y)
        return self

    def proba(self, X):
        out = np.zeros((len(X), self.K))
        if self.const is not None:
            out[:, self.const] = 1.0; return out
        if self.alg == 'MLP':
            return self.m.proba(X)[0]
        p = self.m.predict_proba(X)
        out[:, self.m.classes_.astype(int)] = p
        return out


_TABPFN_INFO = {}


def make_tabpfn():
    os.environ.setdefault('TABPFN_NO_BROWSER', '1')           # never wait for an interactive login
    import torch
    from tabpfn import TabPFNClassifier
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    from tabpfn.constants import ModelVersion                  # TabPFN v2 weights, as in the earlier runs;
    m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=dev)   # fails loudly rather than switching model
    _TABPFN_INFO['weights'] = 'v2'
    try:
        m.set_params(ignore_pretraining_limits=True)
    except Exception:
        pass
    return m


class TorchMLP:
    """Shared trunk (256-128 ReLU, dropout 0.2) with one softmax head per output; Adam 1e-3, batch 64,
    at most 200 epochs, early stopping (patience 20) on a fixed 10% validation subset."""
    VAL = None   # validation indices of the current training fold (set by the runner)

    def __init__(self, Ks):
        self.Ks = Ks

    def fit(self, X, ys):
        import torch, torch.nn as nn
        torch.manual_seed(0)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        n = len(X); val = TorchMLP.VAL if TorchMLP.VAL is not None and TorchMLP.VAL.max() < n else np.arange(0, n, 10)
        tr = np.setdiff1d(np.arange(n), val)
        trunk = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2))
        heads = nn.ModuleList([nn.Linear(128, K) for K in self.Ks])
        net = nn.ModuleDict({'t': trunk, 'h': heads}).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xt = torch.tensor(X, dtype=torch.float32, device=dev)
        Yt = [torch.tensor(y, dtype=torch.long, device=dev) for y in ys]
        lossf = nn.CrossEntropyLoss()
        best, bad, state = np.inf, 0, None
        g = torch.Generator(device='cpu').manual_seed(0)
        for ep in range(200):
            net.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            for b in range(0, len(perm), 64):
                ix = torch.tensor(perm[b:b + 64], device=dev)
                h = net['t'](Xt[ix]); loss = sum(lossf(hd(h), y[ix]) for hd, y in zip(net['h'], Yt))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                iv = torch.tensor(val, device=dev); h = net['t'](Xt[iv])
                vl = float(sum(lossf(hd(h), y[iv]) for hd, y in zip(net['h'], Yt)))
            if vl < best - 1e-6:
                best, bad = vl, 0; state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        net.load_state_dict(state); self.net, self.dev = net, dev
        return self

    def proba(self, X):
        import torch
        with torch.no_grad():
            h = self.net['t'](torch.tensor(X, dtype=torch.float32, device=self.dev))
            return [torch.softmax(hd(h), 1).cpu().numpy() for hd in self.net['h']]


# ----------------------------------------------------------------------------------------------
# 5. Strategies
# ----------------------------------------------------------------------------------------------
def onehot_block(Y, spec, js):
    """One-hot encoding of decisions js (in the given order) for rows of Y."""
    parts = []
    for j in js:
        o = np.zeros((len(Y), spec.K[j]), np.float32); o[np.arange(len(Y)), Y[:, j]] = 1; parts.append(o)
    return np.hstack(parts) if parts else np.zeros((len(Y), 0), np.float32)


class Chain:
    def __init__(self, alg, mask, spec, order, reg=False):
        self.alg, self.mask, self.spec, self.order, self.reg = alg, mask, spec, list(order), reg

    def fit(self, Z, Y):
        self.models = []
        for t, j in enumerate(self.order):
            F = np.hstack([Z, onehot_block(Y, self.spec, self.order[:t])])
            self.models.append(Clf(self.alg, self.mask, self.reg).fit(F, Y[:, j], self.spec.K[j]))
        return self

    def cond(self, t, Z, Yprefix):
        return self.models[t].proba(np.hstack([Z, onehot_block(Yprefix, self.spec, self.order[:t])]))

    def teacher_forced(self, Z, Y):
        """P(y_j | x, recorded preceding decisions), per decision (in decision index order)."""
        P = [None] * self.spec.m
        for t, j in enumerate(self.order):
            P[j] = self.cond(t, Z, Y)
        return P

    def greedy(self, Z, prune=False):
        n = len(Z); Y = np.zeros((n, self.spec.m), int); P = [None] * self.spec.m
        for t, j in enumerate(self.order):
            p = self.cond(t, Z, Y)
            if prune:
                p = p * self._allowed(Y, t, j)
            P[j] = p / p.sum(1, keepdims=True) if prune else p
            Y[:, j] = P[j].argmax(1)
        return Y, P

    def _allowed(self, Y, t, j):
        """Mask of classes of decision j compatible with the decisions already assigned (order[:t])."""
        done = set(self.order[:t]); mask = np.ones((len(Y), self.spec.K[j]))
        for p, c in self.spec.rules:
            if j == c and p in done:
                pn = Y[:, p] == self.spec.none[p]
                for k in range(self.spec.K[j]):
                    mask[:, k] = np.where(pn, k == self.spec.none[c], k != self.spec.none[c]) * mask[:, k]
            if j == p and c in done:
                cn = Y[:, c] == self.spec.none[c]
                for k in range(self.spec.K[j]):
                    mask[:, k] = np.where(cn, k == self.spec.none[p], k != self.spec.none[p]) * mask[:, k]
        return mask

    def beam(self, Z, width=5, prune=True):
        n, m = len(Z), self.spec.m
        B = np.zeros((n, 1, m), int); S = np.zeros((n, 1))
        for t, j in enumerate(self.order):
            nb = B.shape[1]
            flat = B.reshape(n * nb, m)
            p = self.cond(t, np.repeat(Z, nb, axis=0), flat)
            if prune:
                p = p * self._allowed(flat, t, j)
            lp = np.log(np.clip(p, 1e-300, None)); lp[p <= 0] = -np.inf
            cand = (S.reshape(n * nb, 1) + lp).reshape(n, nb * self.spec.K[j])
            keep = min(width, cand.shape[1])
            top = np.argsort(-cand, axis=1)[:, :keep]
            bi, ki = top // self.spec.K[j], top % self.spec.K[j]
            NB = np.take_along_axis(B, bi[:, :, None], axis=1).copy()
            NB[:, :, j] = ki
            B, S = NB, np.take_along_axis(cand, top, axis=1)
        return B[:, 0, :]

    def sample_marginals(self, Z, n_samples=100, seed=0):
        rng = np.random.default_rng(seed); n = len(Z)
        Zr = np.repeat(Z, n_samples, axis=0); Y = np.zeros((n * n_samples, self.spec.m), int)
        P = [None] * self.spec.m
        for t, j in enumerate(self.order):
            p = self.cond(t, Zr, Y)
            u = rng.random((len(p), 1)); Y[:, j] = np.minimum((p.cumsum(1) < u).sum(1), self.spec.K[j] - 1)
            P[j] = p.reshape(n, n_samples, -1).mean(1)
        return P


def s5_domain_fit(alg, mask, Z, Yd, K_list, thr, Ztest, reg=False, seed=0):
    """Domain powerset: classes are observed combinations; combinations seen < thr times in training are mapped to
    the nearest frequent combination (Hamming distance, ties to the more frequent one)."""
    combos, counts = np.unique(Yd, axis=0, return_counts=True)
    freq = combos[counts >= thr] if thr > 1 else combos
    fcount = counts[counts >= thr] if thr > 1 else counts
    if len(freq) == 0:
        freq, fcount = combos[[counts.argmax()]], counts[[counts.argmax()]]
    lab = np.empty(len(Yd), int)
    for i, y in enumerate(Yd):
        d = (freq != y).sum(1); best = np.flatnonzero(d == d.min())
        lab[i] = best[np.argmax(fcount[best])]
    C = len(freq)
    if alg == 'TFM' and C > 10:
        Pc = ecoc_tabpfn(Z, lab, C, Ztest, seed)
    else:
        Pc = Clf(alg, mask, reg).fit(Z, lab, C).proba(Ztest)
    marg = [np.zeros((len(Ztest), K)) for K in K_list]
    for c, comb in enumerate(freq):
        for t, v in enumerate(comb):
            marg[t][:, v] += Pc[:, c]
    return freq[Pc.argmax(1)], marg, combos, counts


def ecoc_tabpfn(Z, lab, C, Ztest, seed, n_codes=6, n_sym=10):
    rng = np.random.default_rng(seed); logp = np.zeros((len(Ztest), C))
    for r in range(n_codes):
        code = np.concatenate([rng.permutation(n_sym), rng.integers(0, n_sym, C - n_sym)])[:C] if C >= n_sym else rng.permutation(C)
        rng.shuffle(code)
        P = Clf('TFM').fit(Z, code[lab], int(code.max()) + 1).proba(Ztest)
        logp += np.log(np.clip(P[:, code], 1e-12, None))
    logp -= logp.max(1, keepdims=True); p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def run_fold(alg, Ztr, Ytr, Zte, Yte, mask, spec, fold_seed, sens=True, lc=True):
    """All strategies and diagnostics for one learner on one fold. Returns a dict of predictions, probabilities,
    diagnostics and timings."""
    R = {'pred': {}, 'prob': {}, 'time': {}, 'diag': {}}
    T = time.perf_counter
    # ---- S1 ----
    t0 = T(); br = [Clf(alg, mask).fit(Ztr, Ytr[:, j], spec.K[j]) for j in range(spec.m)]; t1 = T()
    P1 = [b.proba(Zte) for b in br]; t2 = T()
    R['prob']['S1'] = P1
    R['pred']['S1_raw'] = np.column_stack([p.argmax(1) for p in P1]); R['pred']['S1'] = decode(P1, spec)
    R['time']['S1'] = (t1 - t0, T() - t1)
    # ---- S2 stacking (inner 3-fold out-of-fold first-stage probabilities) ----
    from sklearn.model_selection import KFold
    t0 = T(); oof = [np.zeros((len(Ztr), K)) for K in spec.K]
    for itr, iva in KFold(3, shuffle=True, random_state=fold_seed).split(Ztr):
        for j in range(spec.m):
            oof[j][iva] = Clf(alg, mask).fit(Ztr[itr], Ytr[itr, j], spec.K[j]).proba(Ztr[iva])
    def stackX(Z, P, j):
        return np.hstack([Z] + [P[k] for k in range(spec.m) if k != j]).astype(np.float32)
    st = [Clf(alg, mask).fit(stackX(Ztr, oof, j), Ytr[:, j], spec.K[j]) for j in range(spec.m)]; t1 = T()
    P2 = [st[j].proba(stackX(Zte, P1, j)) for j in range(spec.m)]
    R['prob']['S2'] = P2; R['pred']['S2_raw'] = np.column_stack([p.argmax(1) for p in P2]); R['pred']['S2'] = decode(P2, spec)
    R['time']['S2'] = (t1 - t0 + R['time']['S1'][0], T() - t1 + R['time']['S1'][1])
    # ---- S3 chain (domain order) ----
    t0 = T(); ch = Chain(alg, mask, spec, range(spec.m)).fit(Ztr, Ytr); t1 = T()
    R['pred']['S3'] = ch.beam(Zte, 5, prune=True); t2 = T()
    R['time']['S3'] = (t1 - t0, t2 - t1)
    R['pred']['S3_noprune'] = ch.beam(Zte, 5, prune=False)
    R['pred']['S3_greedy'], Pg = ch.greedy(Zte, prune=False)
    R['prob']['S3'] = ch.sample_marginals(Zte, 100, fold_seed)
    Ptf = ch.teacher_forced(Zte, Yte)                                   # diagnostic only (uses recorded decisions)
    R['prob']['S3_tf'] = Ptf; R['prob']['S3_greedy'] = Pg
    R['pred']['S3_tf'] = np.column_stack([p.argmax(1) for p in Ptf])
    # ---- S4 ensemble of 10 random-order chains (same orders for every algorithm in a fold) ----
    rng = np.random.default_rng(fold_seed); orders = [rng.permutation(spec.m) for _ in range(10)]
    t0 = T(); chains = [Chain(alg, mask, spec, o).fit(Ztr, Ytr) for o in orders]; t1 = T()
    mem = [c.greedy(Zte, prune=False) for c in chains]
    P4 = [np.mean([P[j] for _, P in mem], 0) for j in range(spec.m)]
    R['prob']['S4'] = P4; R['pred']['S4_raw'] = np.column_stack([p.argmax(1) for p in P4]); R['pred']['S4'] = decode(P4, spec)
    R['time']['S4'] = (t1 - t0, T() - t1)
    # ---- S5 domain powerset (main threshold 3; sensitivity: 1 = no mapping, 5) ----
    for thr in ([3, 1, 5] if sens else [3]):
        for reg in ([False, True] if (sens and thr == 3) else [False]):
            name = f'S5' if (thr == 3 and not reg) else (f'S5_thr{thr}' if not reg else 'S5_reg')
            t0 = T(); Y5 = np.zeros_like(Yte); P5 = [None] * spec.m; diag = {}
            for dom, js in spec.domains:
                if len(js) == 1:
                    j = js[0]; P5[j] = P1[j] if not reg else Clf(alg, mask, reg).fit(Ztr, Ytr[:, j], spec.K[j]).proba(Zte)
                    Y5[:, j] = P5[j].argmax(1); continue
                pred, marg, combos, counts = s5_domain_fit(alg, mask, Ztr, Ytr[:, js], [spec.K[j] for j in js], thr, Zte, reg, fold_seed)
                Y5[:, js] = pred
                for t, j in enumerate(js): P5[j] = marg[t]
                lookup = {tuple(c): int(k) for c, k in zip(combos, counts)}
                diag[dom] = dict(train_count_of_true=np.array([lookup.get(tuple(y), 0) for y in Yte[:, js]]),
                                 n_train_combos=len(combos), n_classes=int((counts >= thr).sum()) if thr > 1 else len(combos))
            R['pred'][name] = Y5; R['prob'][name] = P5; R['time'][name] = (T() - t0, 0.0)
            if name == 'S5':
                R['diag']['S5'] = diag
    # ---- S6 shared multi-output model ----
    if alg in ('RF', 'MLP'):
        for reg in ([False, True] if (sens and alg == 'RF') else [False]):
            name = 'S6' if not reg else 'S6_leaf5'
            t0 = T()
            if alg == 'RF':
                from sklearn.ensemble import RandomForestClassifier
                rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5 if reg else 1, n_jobs=-1, random_state=0).fit(Ztr, Ytr)
                t1 = T(); raw = rf.predict_proba(Zte)
                P6 = []
                for j in range(spec.m):
                    o = np.zeros((len(Zte), spec.K[j])); o[:, rf.classes_[j].astype(int)] = raw[j]; P6.append(o)
            else:
                mlp = TorchMLP(spec.K).fit(Ztr, [Ytr[:, j] for j in range(spec.m)]); t1 = T(); P6 = mlp.proba(Zte)
            R['prob'][name] = P6; R['pred'][name + '_raw'] = np.column_stack([p.argmax(1) for p in P6]); R['pred'][name] = decode(P6, spec)
            R['time'][name] = (t1 - t0, T() - t1)
    # ---- targeted sensitivity: regularised stacking for the tree learners ----
    if sens and alg in ('GBT', 'RF'):
        oofr = [np.zeros((len(Ztr), K)) for K in spec.K]
        for itr, iva in KFold(3, shuffle=True, random_state=fold_seed).split(Ztr):
            for j in range(spec.m):
                oofr[j][iva] = Clf(alg, mask, True).fit(Ztr[itr], Ytr[itr, j], spec.K[j]).proba(Ztr[iva])
        P1r = [Clf(alg, mask, True).fit(Ztr, Ytr[:, j], spec.K[j]).proba(Zte) for j in range(spec.m)]
        P2r = [Clf(alg, mask, True).fit(stackX(Ztr, oofr, j), Ytr[:, j], spec.K[j]).proba(stackX(Zte, P1r, j)) for j in range(spec.m)]
        R['pred']['S2_reg'] = decode(P2r, spec); R['pred']['S1_reg'] = decode(P1r, spec)
    # ---- dependence analysis (teacher-forced gains and the two renormalisations) ----
    R['diag']['dependence'] = dependence(P1, Ptf, Yte, spec)
    # ---- learning curve: S1 vs S3 (and teacher-forced gain) on 25/50/75% of the training fold ----
    if lc:
        lcr = {}
        for frac in (0.25, 0.5, 0.75):
            sub = np.random.default_rng(fold_seed + 7).permutation(len(Ztr))[:int(round(frac * len(Ztr)))]
            b = [Clf(alg, mask).fit(Ztr[sub], Ytr[sub, j], spec.K[j]).proba(Zte) for j in range(spec.m)]
            c = Chain(alg, mask, spec, range(spec.m)).fit(Ztr[sub], Ytr[sub])
            lcr[frac] = dict(S1=decode(b, spec), S3=c.beam(Zte, 5, True), dep=dependence(b, c.teacher_forced(Zte, Yte), Yte, spec))
        R['diag']['learning_curve'] = lcr
    return R


def dependence(P1, Ptf, Y, spec):
    n = len(Y); ll = lambda P, j: -np.log(np.clip(P[j][np.arange(n), Y[:, j]], 1e-12, None))
    g = np.array([ll(P1, j).mean() - ll(Ptf, j).mean() for j in range(spec.m)])
    br_ll = sum(ll(P1, j).mean() for j in range(spec.m))
    # oracle-parent: restrict each constrained child to classes compatible with the recorded parent
    oracle = 0.0
    for p, c in spec.rules:
        q = P1[c].copy(); pn = Y[:, p] == spec.none[p]
        allowed = np.where(pn[:, None], np.arange(spec.K[c])[None] == spec.none[c], np.arange(spec.K[c])[None] != spec.none[c])
        q = q * allowed; q /= np.clip(q.sum(1, keepdims=True), 1e-12, None)
        oracle += ll(P1, c).mean() + np.log(np.clip(q[np.arange(n), Y[:, c]], 1e-12, None)).mean()
    # deployed: renormalise BR's product distribution over the compatible combinations of each group
    deployed = 0.0
    for gi, combos in spec.groups:
        lp = sum(np.log(np.clip(P1[j][:, combos[:, t]], 1e-12, None)) for t, j in enumerate(gi))
        logZ = np.log(np.exp(lp - lp.max(1, keepdims=True)).sum(1)) + lp.max(1)
        deployed += -logZ.mean()            # log-loss of the true group combination falls by -log Z
    return dict(g=g, G=g.sum(), br_ll=br_ll, oracle=oracle, deployed=deployed)


# ----------------------------------------------------------------------------------------------
# 6. Runner
# ----------------------------------------------------------------------------------------------
REPEATS = [(1, 101), (2, 202), (3, 303)]


def cmd_run(a):
    X, Yi, classes, _ = load_data(a.data); spec = Spec(classes)
    os.makedirs(f'{a.out}/raw', exist_ok=True)
    json.dump(dict(decisions=DECISIONS, classes=classes, K=spec.K), open(f'{a.out}/spec.json', 'w'), indent=1)
    if a.folds:
        F0 = pd.read_csv(a.folds)
        assert len(F0) == len(Yi), 'folds file does not match the 487 records'
        folds = {rep: F0[f'rep{rep}'].values.astype(int) for rep, _ in REPEATS}       # original folds of earlier runs
    else:
        folds = {rep: iterative_stratification(Yi, spec, 5, seed) for rep, seed in REPEATS}
    pd.DataFrame({f'rep{r}': f for r, f in folds.items()}, index=X.index).to_csv(f'{a.out}/folds.csv')
    for L in a.learners.split(','):
        for rep, seed in REPEATS:
            for f in range(5):
                path = f'{a.out}/raw/{L}_r{rep}_f{f}.pkl'
                if os.path.exists(path):
                    continue
                t0 = time.time()
                tr, te = np.where(folds[rep] != f)[0], np.where(folds[rep] == f)[0]
                prep = Prep().fit(X.iloc[tr])
                Ztr, mask = prep.transform(X.iloc[tr], ENC[L]); Zte, _ = prep.transform(X.iloc[te], ENC[L])
                if L == 'MLP':
                    from sklearn.model_selection import train_test_split
                    TorchMLP.VAL = train_test_split(np.arange(len(tr)), test_size=0.1, random_state=seed + f, stratify=Yi[tr, 0])[1]
                R = run_fold(L, Ztr, Yi[tr], Zte, Yi[te], mask, spec, seed * 10 + f, sens=not a.no_sens, lc=not a.no_lc)
                R.update(te=te, rep=rep, fold=f, learner=L, prep=prep.info, tabpfn=dict(_TABPFN_INFO),
                         versions=versions())
                pickle.dump(R, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
                print(f'{L} rep{rep} fold{f}: {time.time() - t0:.0f}s  inputs={prep.info["n_inputs"]}', flush=True)


def versions():
    v = {'python': sys.version.split()[0]}
    for mod in ('numpy', 'pandas', 'sklearn', 'torch', 'tabpfn'):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


# ----------------------------------------------------------------------------------------------
# 7. Analysis
# ----------------------------------------------------------------------------------------------
def corrected_t(d, ratio, level=0.90):
    from scipy.stats import t as tdist
    d = np.asarray(d, float); k = len(d); se = math.sqrt((1 / k + ratio) * d.var(ddof=1)) if k > 1 else np.nan
    if not se or np.isnan(se):
        return d.mean(), d.mean(), d.mean(), 1.0, se
    q = tdist.ppf(0.5 + level / 2, k - 1); tt = d.mean() / se
    return d.mean(), d.mean() - q * se, d.mean() + q * se, 2 * tdist.sf(abs(tt), k - 1), se


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, ix in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[ix])); adj[ix] = run
    return adj


def cmd_analyse(a):
    from scipy.stats import norm, t as tdist
    X, Yi, classes, _ = load_data(a.data); spec = Spec(classes)
    raws = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{a.out}/raw/*.pkl'))]
    if not raws:
        sys.exit('no results yet')
    O = f'{a.out}/tables'; os.makedirs(O, exist_ok=True)
    learners = [L for L in ['LR', 'GBT', 'TFM', 'RF', 'MLP'] if any(r['learner'] == L for r in raws)]
    n = len(Yi); ratio = (n / 5) / (n - n / 5)
    rows, frows = [], []
    for r in raws:
        Y = Yi[r['te']]
        for v, P in r['pred'].items():
            wrong = (P != Y).sum(1)
            frows.append(dict(learner=r['learner'], rep=r['rep'], fold=r['fold'], variant=v, n=len(Y),
                              EM=100 * (wrong == 0).mean(), SEM=100 * (wrong <= 1).mean(),
                              acc=100 * (P == Y).mean(), coherent=100 * spec.coherent_rows(P).mean()))
    F = pd.DataFrame(frows)
    # pooled per repeat, then averaged over repeats (as in the paper)
    pooled = []
    for (L, v, rep), g in F.groupby(['learner', 'variant', 'rep']):
        w = g.n / g.n.sum()
        pooled.append(dict(learner=L, variant=v, rep=rep, EM=(g.EM * w).sum(), SEM=(g.SEM * w).sum(), acc=(g.acc * w).sum(), coherent=(g.coherent * w).sum()))
    M = pd.DataFrame(pooled).groupby(['learner', 'variant'])[['EM', 'SEM', 'acc', 'coherent']].mean().round(2).reset_index()
    M.to_csv(f'{O}/all_variants.csv', index=False)

    def compare(L, v, base, measure, level=0.90):
        a_ = F[(F.learner == L) & (F.variant == v)].set_index(['rep', 'fold'])[measure]
        b_ = F[(F.learner == L) & (F.variant == base)].set_index(['rep', 'fold'])[measure]
        idx = a_.index.intersection(b_.index); d = (a_[idx] - b_[idx]).values
        mean, lo, hi, p, se = corrected_t(d, ratio, level)
        mde = (tdist.ppf(0.975, len(d) - 1) + norm.ppf(0.8)) * se if se == se else np.nan
        return dict(learner=L, variant=v, baseline=base, measure=measure, diff=mean, lo90=lo, hi90=hi,
                    lo95=corrected_t(d, ratio, 0.95)[1], hi95=corrected_t(d, ratio, 0.95)[2], p=p, mde80=mde, folds=len(d))

    # ---- main table: S2-S6 vs S1 (EM, SEM), Holm over all main comparisons ----
    main = []
    for meas in ('EM', 'SEM'):
        cmp = [compare(L, v, 'S1', meas) for L in learners for v in ['S2', 'S3', 'S4', 'S5', 'S6']
               if ((F.learner == L) & (F.variant == v)).any()]
        C = pd.DataFrame(cmp); C['holm'] = holm(C.p); main.append(C)
    main = pd.concat(main); main.round(3).to_csv(f'{O}/main_comparisons.csv', index=False)
    # mean accuracy (RQ1) from marginals before decoding, with the +-1 point equivalence check
    acc_rows = []
    for r in raws:
        Y = Yi[r['te']]
        for v, P in r['prob'].items():
            if v in ('S3_tf', 'S3_greedy'):
                continue
            pred = np.column_stack([p.argmax(1) for p in P])
            ba = np.mean([balanced(Y[:, j], pred[:, j], spec.K[j]) for j in range(spec.m)])
            lls = np.mean([-np.log(np.clip(P[j][np.arange(len(Y)), Y[:, j]], 1e-12, None)).mean() for j in range(spec.m)])
            acc_rows.append(dict(learner=r['learner'], rep=r['rep'], fold=r['fold'], variant=v, n=len(Y), acc=100 * (pred == Y).mean(), bal_acc=100 * ba, logloss=lls))
    A = pd.DataFrame(acc_rows)
    Apool = A.groupby(['learner', 'variant'])[['acc', 'bal_acc', 'logloss']].mean().round(3).reset_index()
    eq = []
    for L in learners:
        for v in ['S2', 'S3', 'S4', 'S5', 'S6']:
            a_ = A[(A.learner == L) & (A.variant == v)].set_index(['rep', 'fold']).acc
            b_ = A[(A.learner == L) & (A.variant == 'S1')].set_index(['rep', 'fold']).acc
            if a_.empty:
                continue
            idx = a_.index.intersection(b_.index); m_, lo, hi, p, _ = corrected_t((a_[idx] - b_[idx]).values, ratio)
            eq.append(dict(learner=L, variant=v, acc_diff=m_, lo90=lo, hi90=hi, equivalent=bool(lo > -1 and hi < 1)))
    Apool.to_csv(f'{O}/per_decision_measures.csv', index=False); pd.DataFrame(eq).round(3).to_csv(f'{O}/rq1_equivalence.csv', index=False)

    # ---- (A) rule ablation: independent and chain, with and without compatibility rules ----
    abl = []
    for L in learners:
        for v, base, label in [('S1', 'S1_raw', 'rules, independent (S1 decoded - S1 raw)'),
                               ('S3', 'S3_noprune', 'rules, chain (S3 pruned - S3 unpruned)'),
                               ('S3_noprune', 'S1_raw', 'learned dependence without rules (S3 unpruned - S1 raw)'),
                               ('S3', 'S1', 'learned dependence with rules (S3 - S1)'),
                               ('S4', 'S4_raw', 'rules, ensemble (S4 decoded - S4 raw)'),
                               ('S4_raw', 'S1_raw', 'ensemble without rules (S4 raw - S1 raw)'),
                               ('S4', 'S1', 'ensemble with rules (S4 - S1)')]:
            if ((F.learner == L) & (F.variant == v)).any():
                c = compare(L, v, base, 'EM'); c['contrast'] = label; abl.append(c)
    AB = pd.DataFrame(abl); AB.round(3).to_csv(f'{O}/ablation_rules.csv', index=False)
    lv = M[M.variant.isin(['S1_raw', 'S1', 'S3_noprune', 'S3', 'S4_raw', 'S4'])].copy()
    lv['strategy'] = lv.variant.str.slice(0, 2); lv['rules'] = np.where(lv.variant.str.contains('raw|noprune'), 'without rules', 'with rules')
    lv[['learner', 'strategy', 'rules', 'EM', 'SEM', 'coherent']].sort_values(['learner', 'strategy', 'rules']).to_csv(f'{O}/ablation_levels.csv', index=False)

    # ---- (B) error propagation: chain decisions given recorded vs predicted predecessors ----
    ep = []
    for r in raws:
        Y = Yi[r['te']]
        for j in range(spec.m):
            ep.append(dict(learner=r['learner'], rep=r['rep'], decision=DECISIONS[j], position=j,
                           acc_S1=(r['pred']['S1'][:, j] == Y[:, j]).mean(), acc_chain=(r['pred']['S3'][:, j] == Y[:, j]).mean(),
                           acc_teacher=(r['pred']['S3_tf'][:, j] == Y[:, j]).mean(), n=len(Y)))
    EP = pd.DataFrame(ep).groupby(['learner', 'decision', 'position'])[['acc_S1', 'acc_chain', 'acc_teacher']].mean().reset_index().sort_values(['learner', 'position'])
    EP.round(4).to_csv(f'{O}/error_propagation_by_decision.csv', index=False)
    ept = []
    # note: for a greedy chain, EM with recorded and with predicted predecessors is identical by construction
    # (a prescription is exact only if every earlier decision is correct), so propagation can only affect
    # prescriptions that are already wrong; it is measured by per-decision accuracy and SEM.
    for L in learners:
        for meas in ('acc', 'SEM', 'EM'):
            tf = compare(L, 'S3_tf', 'S3_greedy', meas); tf['contrast'] = f'teacher-forced - greedy chain ({meas})'; ept.append(tf)
        g = compare(L, 'S3', 'S3_greedy', 'EM'); g['contrast'] = 'beam - greedy chain (EM)'; ept.append(g)
    pd.DataFrame(ept).round(3).to_csv(f'{O}/error_propagation_em.csv', index=False)

    # ---- (C) small data: learning curve of S1 vs S3 and of the dependence gain ----
    lcrows = []
    for r in raws:
        Y = Yi[r['te']]; lcd = r['diag'].get('learning_curve', {})
        for frac, d in list(lcd.items()) + [(1.0, dict(S1=r['pred']['S1'], S3=r['pred']['S3'], dep=r['diag']['dependence']))]:
            lcrows.append(dict(learner=r['learner'], rep=r['rep'], fold=r['fold'], frac=frac,
                               EM_S1=100 * (d['S1'] == Y).all(1).mean(), EM_S3=100 * (d['S3'] == Y).all(1).mean(),
                               G=d['dep']['G'], G_rel=100 * d['dep']['G'] / d['dep']['br_ll']))
    LC = pd.DataFrame(lcrows)
    if not LC.empty:
        LC['gap'] = LC.EM_S3 - LC.EM_S1
        out = []
        for (L, frac), g in LC.groupby(['learner', 'frac']):
            m_, lo, hi, p, _ = corrected_t(g.gap.values, ratio * (1 if frac == 1 else 1))
            out.append(dict(learner=L, frac=frac, EM_S1=g.EM_S1.mean(), EM_S3=g.EM_S3.mean(), gap=m_, lo90=lo, hi90=hi, p=p, G=g.G.mean(), G_rel=g.G_rel.mean()))
        pd.DataFrame(out).round(3).to_csv(f'{O}/learning_curve.csv', index=False)

    # ---- dependence decomposition (RQ3) ----
    dep = []
    for L in learners:
        ds = [r['diag']['dependence'] for r in raws if r['learner'] == L]
        G = np.mean([d['G'] for d in ds]); dep.append(dict(learner=L, G=G, G_rel=100 * G / np.mean([d['br_ll'] for d in ds]),
                                                          share_oracle=100 * np.mean([d['oracle'] for d in ds]) / G,
                                                          share_deployed=100 * np.mean([d['deployed'] for d in ds]) / G))
    pd.DataFrame(dep).round(3).to_csv(f'{O}/dependence.csv', index=False)

    # ---- (D) clinical error analysis: number of wrong decisions, by decision and domain ----
    er, byd, conf = [], [], []
    for r in raws:
        Y = Yi[r['te']]
        for v in ['S1', 'S3', 'S4', 'S5']:
            if v not in r['pred']:
                continue
            P = r['pred'][v]; w = (P != Y).sum(1)
            for k in range(6):
                er.append(dict(learner=r['learner'], variant=v, rep=r['rep'], fold=r['fold'], wrong=k,
                               count=int((w == k).sum()) if k < 5 else int((w >= 5).sum()), n=len(Y)))
            for j in range(spec.m):
                byd.append(dict(learner=r['learner'], variant=v, rep=r['rep'], decision=DECISIONS[j], domain=DOMAIN_OF[DECISIONS[j]],
                                errors=int((P[:, j] != Y[:, j]).sum()), n=len(Y),
                                errors_in_near_miss=int(((P[:, j] != Y[:, j]) & (w <= 2)).sum()), near_miss=int(((w >= 1) & (w <= 2)).sum())))
            if v == 'S1':
                for j in range(spec.m):
                    for yt, yp in zip(Y[:, j], P[:, j]):
                        if yt != yp:
                            conf.append(dict(learner=r['learner'], decision=DECISIONS[j], true=classes[DECISIONS[j]][yt], pred=classes[DECISIONS[j]][yp]))
    ER = pd.DataFrame(er).groupby(['learner', 'variant', 'wrong'])[['count', 'n']].sum().reset_index()
    tot = pd.DataFrame(er).groupby(['learner', 'variant', 'rep', 'fold']).n.first().groupby(['learner', 'variant']).sum()
    ER['pct'] = 100 * ER['count'] / ER.set_index(['learner', 'variant']).index.map(tot)
    ER.pivot_table(index=['learner', 'variant'], columns='wrong', values='pct').round(1).to_csv(f'{O}/wrong_decisions_distribution.csv')
    BD = pd.DataFrame(byd).groupby(['learner', 'variant', 'domain', 'decision'])[['errors', 'n', 'errors_in_near_miss', 'near_miss']].sum().reset_index()
    BD['error_rate'] = 100 * BD.errors / BD.n
    BD.round(2).to_csv(f'{O}/errors_by_decision.csv', index=False)
    CF = pd.DataFrame(conf).value_counts().reset_index(name='count') if conf else pd.DataFrame()
    CF.to_csv(f'{O}/s1_confusions.csv', index=False)

    # ---- (E) powerset diagnostics: domain EM by how often the true combination occurred in training ----
    p5 = []
    for r in raws:
        if 'S5' not in r['diag']:
            continue
        Y = Yi[r['te']]
        for dom, js in spec.domains:
            if dom not in r['diag']['S5']:
                continue
            cnt = r['diag']['S5'][dom]['train_count_of_true']
            bins = np.select([cnt == 0, cnt < 3, cnt < 10], ['unseen', 'seen 1-2 (mapped)', 'seen 3-9'], 'seen >=10')
            for v in ['S1', 'S5', 'S5_thr1', 'S5_thr5', 'S5_reg']:
                if v not in r['pred']:
                    continue
                ok = (r['pred'][v][:, js] == Y[:, js]).all(1)
                for b in np.unique(bins):
                    p5.append(dict(learner=r['learner'], domain=dom, variant=v, bin=b, n=int((bins == b).sum()), correct=int(ok[bins == b].sum()),
                                   n_classes=r['diag']['S5'][dom]['n_classes']))
    if p5:
        P5 = pd.DataFrame(p5).groupby(['learner', 'domain', 'bin', 'variant'])[['n', 'correct']].sum().reset_index()
        P5['domain_EM'] = 100 * P5.correct / P5.n
        P5.round(2).to_csv(f'{O}/powerset_by_frequency.csv', index=False)
        cls = pd.DataFrame(p5).groupby(['learner', 'domain']).n_classes.mean().round(1)
        cls.to_csv(f'{O}/powerset_classes.csv')
        pb = P5.groupby(['learner', 'bin', 'variant'])[['n', 'correct']].sum().reset_index()
        pb['domain_EM'] = 100 * pb.correct / pb.n
        pb.pivot_table(index=['learner', 'bin'], columns='variant', values='domain_EM').round(1).reset_index().to_csv(f'{O}/powerset_by_frequency_summary.csv', index=False)
    sens = []
    for L in learners:
        for v in ['S5_thr1', 'S5_thr5', 'S5_reg', 'S6_leaf5', 'S2_reg']:
            if L == 'TFM' and v == 'S5_reg':
                continue                     # TabPFN has no regularisation setting: identical to S5
            if ((F.learner == L) & (F.variant == v)).any():
                base = 'S1_reg' if v == 'S2_reg' else 'S1'
                c = compare(L, v, base, 'EM'); sens.append(c)
    pd.DataFrame(sens).round(3).to_csv(f'{O}/sensitivity.csv', index=False)

    # ---- (F) computational cost (seconds per fold, training and prediction) ----
    tm = []
    for r in raws:
        for v, (fit, pred) in r['time'].items():
            tm.append(dict(learner=r['learner'], strategy=v, fit=fit, predict=pred))
    TM = pd.DataFrame(tm).groupby(['learner', 'strategy'])[['fit', 'predict']].median().reset_index()
    s1 = TM[TM.strategy == 'S1'].set_index('learner')
    TM['total_vs_S1'] = [(row.fit + row.predict) / (s1.loc[row.learner].fit + s1.loc[row.learner].predict) for row in TM.itertuples()]
    TM.round(3).to_csv(f'{O}/timing.csv', index=False)

    # ---- summary ----
    with open(f'{O}/SUMMARY.md', 'w') as fh:
        fh.write('# Summary of results\n\nLearners: ' + ', '.join(learners) + f'\n\nFolds per learner: {len(raws) // max(1, len(learners))}\n\n')
        for name in ['all_variants', 'main_comparisons', 'rq1_equivalence', 'ablation_rules', 'ablation_levels', 'error_propagation_em', 'learning_curve',
                     'dependence', 'wrong_decisions_distribution', 'sensitivity', 'timing', 'powerset_classes', 'powerset_by_frequency_summary']:
            p = f'{O}/{name}.csv'
            if os.path.exists(p):
                t = pd.read_csv(p).round(2)
                try:
                    txt = t.to_markdown(index=False)
                except ImportError:
                    txt = t.to_string(index=False)
                fh.write(f'## {name}\n\n' + txt + '\n\n')
    print(open(f'{O}/SUMMARY.md').read())


def balanced(y, p, K):
    rec = [np.mean(p[y == k] == k) for k in range(K) if (y == k).any()]
    return float(np.mean(rec))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'analyse'])
    ap.add_argument('--data', required=True); ap.add_argument('--out', default='results')
    ap.add_argument('--learners', default='LR,GBT,RF')
    ap.add_argument('--folds', default=None, help='folds.csv with columns rep1-rep3 (the original folds)')
    ap.add_argument('--no-sens', action='store_true', help='skip the S5/S6/S2 sensitivity variants')
    ap.add_argument('--no-lc', action='store_true', help='skip the learning curve')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_analyse(a)
