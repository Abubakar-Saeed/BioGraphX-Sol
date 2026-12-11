#!/usr/bin/env python3
"""179 proxy-graph features against 179 true-structure features. Same model, same splits.

This is the comparison BioGraphX-RNA made against RNAfold -- "at identical feature
dimensionality" -- transposed to proteins with AlphaFold3 in place of ViennaRNA.

    python e14_ladder.py --sol-repo <repo> --af3 out_e14/encoded_af3graph.csv --out .
"""
import argparse, os, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score, matthews_corrcoef
from scipy.stats import pearsonr

ap = argparse.ArgumentParser()
ap.add_argument('--sol-repo', default='..'); ap.add_argument('--af3', default='encoded_af3graph.csv.gz')
ap.add_argument('--out', default='.'); ap.add_argument('--jobs', type=int, default=-1)
ap.add_argument('--tag', default='')
ap.add_argument('--only-af3', action='store_true', help='skip the proxy and combined configs')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
P = dict(learning_rate=0.01, max_depth=5, subsample=0.8, colsample_bytree=0.7, verbosity=0)
SEEDS = [2024, 2025, 2026, 2027, 2028]
FILES = {'train':'eSol_train_encoded.csv','test':'eSol_test_encoded.csv',
         'sc':'S.cerevisiae_test_encoded.csv'}

enc = {k: pd.read_csv(os.path.join(a.sol_repo,'Encoded Data',v)) for k,v in FILES.items()}
feats = [c for c in enc['train'].columns if c not in ('ID','Label')]
af3 = pd.read_csv(a.af3)
amap = af3.set_index(af3.ID.astype(str))[feats]          # identical column set and order
print(f'{len(feats)} features in each stream, {len(af3)} proteins encoded on AF3 graph')

def X3(split):
    m = amap.reindex(enc[split].ID.astype(str))
    assert m.notna().all().all(), f'{m.isna().any(axis=1).sum()} {split} proteins missing'
    return m.to_numpy(np.float32)
def XP(split): return enc[split][feats].to_numpy(np.float32)
y = {k: enc[k].Label.to_numpy(float) for k in enc}
st = lambda f: {k: f(k) for k in ('train','test','sc')}

CFG = [('AlphaFold3 contact graph', st(X3))] if a.only_af3 else [
       ('proxy graph (published)', st(XP)),
       ('AlphaFold3 contact graph', st(X3)),
       ('both graphs', st(lambda k: np.c_[XP(k), X3(k)]))]

rows = []
for nm, X in CFG:
    for s in SEEDS:
        its = []
        for fo,(i,j) in enumerate(KFold(5, shuffle=True, random_state=s).split(X['train'])):
            m = xgb.XGBRegressor(**P, n_jobs=a.jobs, n_estimators=1000,
                                 early_stopping_rounds=50, random_state=s+fo)
            m.fit(X['train'][i], y['train'][i],
                  eval_set=[(X['train'][j], y['train'][j])], verbose=False)
            its.append(m.best_iteration+1)
        n = int(round(np.mean(its)))
        m = xgb.XGBRegressor(**P, n_jobs=a.jobs, n_estimators=n, random_state=s)
        m.fit(X['train'], y['train'])
        r = dict(config=nm, seed=s, n_features=X['train'].shape[1], n_estimators=n)
        for tag,k in (('test','test'),('sc','sc')):
            p = np.clip(m.predict(X[k]), 0, 1)
            r[f'{tag}_R2']=r2_score(y[k],p); r[f'{tag}_AUC']=roc_auc_score(y[k]>=.5,p)
            r[f'{tag}_MCC']=matthews_corrcoef(y[k]>=.5,p>=.5); r[f'{tag}_Pearson']=pearsonr(y[k],p)[0]
        rows.append(r)
        print(f'  {nm:26s} seed {s}  eSOL R2={r["test_R2"]:.4f}  yeast R2={r["sc_R2"]:.4f}', flush=True)
    pd.DataFrame(rows).to_csv(f'{a.out}/graph_comparison_per_seed{a.tag}.csv', index=False)

df = pd.DataFrame(rows); num=[c for c in df.columns if c not in ('config','seed')]
g = df.groupby('config', sort=False)[num]; summ = g.mean().join(g.std(ddof=1), rsuffix='_sd')
summ.to_csv(f'{a.out}/graph_comparison_summary{a.tag}.csv')
print('\n'+summ[['n_features','test_R2','test_R2_sd','test_AUC','sc_R2','sc_R2_sd','sc_AUC']]
      .round(4).to_string())
if not a.only_af3:
    p_, s_, b_ = (summ.loc[n] for n,_ in CFG)
    print(f'\nproxy minus AF3 graph   eSOL {p_.test_R2-s_.test_R2:+.4f}   yeast {p_.sc_R2-s_.sc_R2:+.4f}')
    print(f'both minus proxy        eSOL {b_.test_R2-p_.test_R2:+.4f}   yeast {b_.sc_R2-p_.sc_R2:+.4f}')
    # A ratio of these two R2 values reads as a 'recovery fraction' and is not one: 133 of
    # the 179 descriptors are identical in both arms, so most of what is being compared did
    # not change. graph_isolation.py makes the comparison that can speak to the graph.
    print('\nNote: no recovery percentage is reported. These are full-model numbers and 133')
    print('of the 179 descriptors are identical in both arms -- run graph_isolation.py for')
    print('the comparison that isolates the 46 descriptors the graph actually changes.')
