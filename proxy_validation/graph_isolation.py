#!/usr/bin/env python3
"""Isolate the graph-dependent features, because the full-model comparison cannot see them.

Of the 179 descriptors, 133 are byte-identical between the sequence-graph and
AlphaFold3-graph encodings -- they are computed from the sequence and do not touch the
graph at all. Only 46 change. A full-model comparison therefore holds 74% of the input
fixed, and E04 has already shown that removing the whole graph group costs ~0.0015 R2. So a
small full-model difference is close to guaranteed and says little about whether the
sequence graph recovers the structural information.

This compares the 46 graph-dependent columns directly, on their own and against a fixed
non-graph background.

    python e14_graph_isolation.py
"""
import argparse, os, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score
from scipy.stats import spearmanr, pearsonr

ap = argparse.ArgumentParser()
ap.add_argument('--sol-repo', default='..')
ap.add_argument('--af3', default='encoded_af3graph.csv.gz')
ap.add_argument('--out', default='.')
a = ap.parse_args()
P = dict(learning_rate=0.01, max_depth=5, subsample=0.8, colsample_bytree=0.7, verbosity=0)
SEEDS = [2024, 2025, 2026, 2027, 2028]
FILES = {'train':'eSol_train_encoded.csv','test':'eSol_test_encoded.csv','sc':'S.cerevisiae_test_encoded.csv'}

enc = {k: pd.read_csv(os.path.join(a.sol_repo,'Encoded Data',v)) for k,v in FILES.items()}
feats = [c for c in enc['train'].columns if c not in ('ID','Label')]
af3 = pd.read_csv(a.af3)
amap = af3.set_index(af3.ID.astype(str))[feats]

# which columns respond to the graph? decided on the training split, applied everywhere
A = enc['train'].set_index(enc['train'].ID.astype(str))[feats]
B = amap.reindex(A.index)
GRAPH, SHARED = [], []
for c in feats:
    (SHARED if np.allclose(A[c].to_numpy(float), B[c].to_numpy(float), rtol=1e-6, atol=1e-9)
     else GRAPH).append(c)
# The split above is decided on the training proteins. A feature that happened to be
# numerically identical there but differed elsewhere would be misclassified, so verify the
# same partition independently on the test and transfer sets before relying on it.
for _sp in ('test', 'sc'):
    _A = enc[_sp].set_index(enc[_sp].ID.astype(str))[feats]
    _B = amap.reindex(_A.index)
    _same = {c for c in feats
             if np.allclose(_A[c].to_numpy(float), _B[c].to_numpy(float), rtol=1e-6, atol=1e-9)}
    _bad = _same.symmetric_difference(set(SHARED))
    assert not _bad, f'{_sp} classifies these differently from train: {sorted(_bad)}'
print(f'{len(GRAPH)} graph-dependent features, {len(SHARED)} identical in both arms')
print('  partition verified independently on train, test and transfer sets\n')
pd.DataFrame({'feature': GRAPH}).to_csv(f'{a.out}/graph_dependent_features.csv', index=False)
print('graph-dependent:', ', '.join(GRAPH), '\n', flush=True)

y = {k: enc[k].Label.to_numpy(float) for k in enc}
def S(split, cols):  # sequence-graph arm
    return enc[split][cols].to_numpy(np.float32)
def T(split, cols):  # AF3-graph arm
    m = amap.reindex(enc[split].ID.astype(str))[cols]
    assert m.notna().all().all()
    return m.to_numpy(np.float32)
st = lambda f: {k: f(k) for k in ('train','test','sc')}

CFG = [
 ('G-seq: graph features only, sequence graph', st(lambda k: S(k, GRAPH))),
 ('G-AF3: graph features only, AF3 graph',      st(lambda k: T(k, GRAPH))),
 ('shared background only (no graph)',           st(lambda k: S(k, SHARED))),
 ('shared + G-seq  (= published 179)',           st(lambda k: S(k, SHARED+GRAPH))),
 ('shared + G-AF3  (= AF3 179)',                 st(lambda k: np.c_[S(k, SHARED), T(k, GRAPH)])),
]
rows = []
for nm, X in CFG:
    for s in SEEDS:
        its = []
        for fo,(i,j) in enumerate(KFold(5, shuffle=True, random_state=s).split(X['train'])):
            m = xgb.XGBRegressor(**P, n_estimators=1000, early_stopping_rounds=50, random_state=s+fo)
            m.fit(X['train'][i], y['train'][i], eval_set=[(X['train'][j], y['train'][j])], verbose=False)
            its.append(m.best_iteration+1)
        m = xgb.XGBRegressor(**P, n_estimators=int(round(np.mean(its))), random_state=s)
        m.fit(X['train'], y['train'])
        r = dict(config=nm, seed=s, n_features=X['train'].shape[1])
        for t in ('test','sc'):
            p = np.clip(m.predict(X[t]),0,1)
            r[f'{t}_R2']=r2_score(y[t],p); r[f'{t}_AUC']=roc_auc_score(y[t]>=.5,p)
        rows.append(r)
        print(f'  {nm:42s} seed {s}  eSOL {r["test_R2"]:.4f}  yeast {r["sc_R2"]:.4f}', flush=True)
    pd.DataFrame(rows).to_csv(f'{a.out}/e14_graph_isolation_per_seed.csv', index=False)

df = pd.DataFrame(rows); num=[c for c in df.columns if c not in ('config','seed')]
g = df.groupby('config', sort=False)[num]
summ = g.mean().join(g.std(ddof=1), rsuffix='_sd')
summ.to_csv(f'{a.out}/e14_graph_isolation_summary.csv')
print('\n'+summ[['n_features','test_R2','test_R2_sd','sc_R2','sc_R2_sd']].round(4).to_string())
gs, ga = summ.iloc[0], summ.iloc[1]
sh, fs, fa = summ.iloc[2], summ.iloc[3], summ.iloc[4]
print(f'\nGRAPH FEATURES ALONE   AF3 minus sequence   eSOL {ga.test_R2-gs.test_R2:+.4f}   yeast {ga.sc_R2-gs.sc_R2:+.4f}')
print(f'ON A FIXED BACKGROUND  AF3 minus sequence   eSOL {fa.test_R2-fs.test_R2:+.4f}   yeast {fa.sc_R2-fs.sc_R2:+.4f}')
print(f'WHAT THE GRAPH BUYS    sequence graph       eSOL {fs.test_R2-sh.test_R2:+.4f}   yeast {fs.sc_R2-sh.sc_R2:+.4f}')
print(f'                       AF3 graph            eSOL {fa.test_R2-sh.test_R2:+.4f}   yeast {fa.sc_R2-sh.sc_R2:+.4f}')

# per-feature agreement between the two arms
print('\n\nPER-FEATURE AGREEMENT between the two arms (eSOL test proteins)\n')
cr = []
for c in GRAPH:
    x = amap.reindex(enc['test'].ID.astype(str))[c].to_numpy(float)
    z = enc['test'][c].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(z)
    sp = spearmanr(z[ok], x[ok]).statistic if ok.sum() > 10 else np.nan
    pe = pearsonr(z[ok], x[ok])[0] if ok.sum() > 10 else np.nan
    cr.append(dict(feature=c, spearman=sp, pearson=pe,
                   seq_mean=z[ok].mean(), af3_mean=x[ok].mean()))
cd = pd.DataFrame(cr).sort_values('spearman')
cd.to_csv(f'{a.out}/e14_graph_feature_correlation.csv', index=False)
print(cd.round(3).to_string(index=False))
print(f'\nmedian |Spearman| across the {len(GRAPH)} graph features: {cd.spearman.abs().median():.3f}')
print(f'features with |Spearman| < 0.3: {(cd.spearman.abs() < 0.3).sum()} of {len(GRAPH)}')
