#!/usr/bin/env python3
"""Does predicted 3D structure add value beyond the sequence encoding? (P / S / P+S)

Five feature sets, each trained under the published XGBoost protocol with the published
hyperparameters -- only the feature matrix changes:

    P                   the 179 sequence-derived features (the published model)
    S                   the 35 structure descriptors alone
    P+S                 both
    P + length only     P plus S_length, to price what chain length alone buys
    P+S without length  P+S with S_length removed, so any gain cannot be length

The last two exist because almost every structure descriptor correlates with chain length,
and length is already available from sequence. Without those controls a P+S gain could not
be distinguished from a length effect.

Protocol, unchanged from training/: per seed, 5-fold CV with early stopping (patience 50)
fixes n_estimators, then one refit on all training rows. Five seeds, 2024-2028.

    python structure_ladder.py --repo .. --structure-csv structure_features.csv --out .
"""
import argparse, os, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score, matthews_corrcoef
from scipy.stats import pearsonr

PARAMS = dict(learning_rate=0.01, max_depth=5, subsample=0.8, colsample_bytree=0.7, verbosity=0)
SEEDS = [2024, 2025, 2026, 2027, 2028]
SPLITS = {'train': 'eSol_train_encoded.csv', 'test': 'eSol_test_encoded.csv',
          'sc': 'S.cerevisiae_test_encoded.csv'}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default='..', help='BioGraphX-Sol checkout holding "Encoded Data/"')
    ap.add_argument('--structure-csv', default='structure_features.csv')
    ap.add_argument('--out', default='.')
    ap.add_argument('--jobs', type=int, default=-1,
                    help='XGBoost n_jobs. -1 uses every logical core. On a hybrid Intel CPU '
                         'the P-core thread count is often faster than all threads, because '
                         'tree building synchronises and the E-cores lag.')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    enc = {k: pd.read_csv(os.path.join(a.repo, 'Encoded Data', v)) for k, v in SPLITS.items()}
    phys = [c for c in enc['train'].columns if c not in ('ID', 'Label')]
    for k, d in enc.items():
        assert [c for c in d.columns if c not in ('ID', 'Label')] == phys, \
            f'{k} carries different feature columns than train, or in a different order'
    print(f'{len(phys)} sequence-derived features')

    S = pd.read_csv(a.structure_csv)
    sf = [c for c in S.columns if c.startswith('S_')]
    smap = S.set_index(S.ID.astype(str))[sf]
    print(f'{len(sf)} structure descriptors, {len(S)} proteins\n')

    def struct(split, cols=None):
        m = smap.reindex(enc[split].ID.astype(str))[cols or sf]
        miss = m.isna().any(axis=1).sum()
        assert miss == 0, f'{miss} {split} proteins have no structure row'
        return m.to_numpy(np.float32)

    def physm(split):
        return enc[split][phys].to_numpy(np.float32)

    y = {k: enc[k].Label.to_numpy(float) for k in enc}
    no_len = [c for c in sf if c != 'S_length']
    stack = lambda f: {k: f(k) for k in ('train', 'test', 'sc')}

    configs = [
        ('P: sequence only (published)', stack(physm)),
        ('S: structure only',            stack(struct)),
        ('P+S',                          stack(lambda k: np.c_[physm(k), struct(k)])),
        ('P + length only',              stack(lambda k: np.c_[physm(k), struct(k, ['S_length'])])),
        ('P+S without S_length',         stack(lambda k: np.c_[physm(k), struct(k, no_len)])),
    ]

    rows = []
    for name, X in configs:
        for seed in SEEDS:
            iters = []
            for fold, (i, j) in enumerate(KFold(5, shuffle=True, random_state=seed)
                                          .split(X['train'])):
                m = xgb.XGBRegressor(**PARAMS, n_jobs=a.jobs, n_estimators=1000,
                                     early_stopping_rounds=50, random_state=seed + fold)
                m.fit(X['train'][i], y['train'][i],
                      eval_set=[(X['train'][j], y['train'][j])], verbose=False)
                iters.append(m.best_iteration + 1)
            n_est = int(round(np.mean(iters)))
            m = xgb.XGBRegressor(**PARAMS, n_jobs=a.jobs, n_estimators=n_est, random_state=seed)
            m.fit(X['train'], y['train'])

            r = dict(config=name, seed=seed, n_features=X['train'].shape[1], n_estimators=n_est)
            for tag in ('test', 'sc'):
                p = np.clip(m.predict(X[tag]), 0, 1)
                r[f'{tag}_R2'] = r2_score(y[tag], p)
                r[f'{tag}_AUC'] = roc_auc_score(y[tag] >= .5, p)
                r[f'{tag}_MCC'] = matthews_corrcoef(y[tag] >= .5, p >= .5)
                r[f'{tag}_Pearson'] = pearsonr(y[tag], p)[0]
            rows.append(r)
            print(f'  {name:30s} seed {seed}  eSOL R2={r["test_R2"]:.4f}  '
                  f'yeast R2={r["sc_R2"]:.4f}', flush=True)
        pd.DataFrame(rows).to_csv(f'{a.out}/structure_ladder_per_seed.csv', index=False)

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ('config', 'seed')]
    g = df.groupby('config', sort=False)[num]
    summ = g.mean().join(g.std(ddof=1), rsuffix='_sd')
    summ.to_csv(f'{a.out}/structure_ladder_summary.csv')
    print('\n' + summ[['test_R2', 'test_R2_sd', 'test_AUC',
                       'sc_R2', 'sc_R2_sd', 'sc_AUC']].round(4).to_string())

    p, ps = summ.loc['P: sequence only (published)'], summ.loc['P+S']
    pl, psn = summ.loc['P + length only'], summ.loc['P+S without S_length']
    print(f'\nstructure adds       eSOL {ps.test_R2 - p.test_R2:+.4f}   '
          f'yeast {ps.sc_R2 - p.sc_R2:+.4f}')
    print(f'length alone adds    eSOL {pl.test_R2 - p.test_R2:+.4f}   '
          f'yeast {pl.sc_R2 - p.sc_R2:+.4f}')
    print(f'structure, no length eSOL {psn.test_R2 - p.test_R2:+.4f}   '
          f'yeast {psn.sc_R2 - p.sc_R2:+.4f}')
    print(f'\nwrote structure_ladder_per_seed.csv and structure_ladder_summary.csv to {a.out}/')


if __name__ == '__main__':
    main()
