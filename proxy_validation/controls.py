#!/usr/bin/env python3
"""Two controls a referee would ask for.

CONTROL A -- is 'both graphs beats neither' redundancy, or just dimensionality?
    The combined model uses 358 features on 2,019 training rows and scores below the AF3
    graph alone on yeast. Two explanations: the graphs carry the same information
    (redundancy), or 358 columns simply hurt. Adding 179 *information-free* columns of the
    same shape separates them. If AF3 + shuffled proxy features scores like AF3 + real
    proxy features, the drop is dimensionality and the redundancy reading is unsupported.

CONTROL B -- is the proxy graph's 8% edge precision an artefact of my own cutoffs?
    Rescored against two cutoff-free standard contact definitions instead of the
    interaction-typed 3D graph.
"""
import argparse, os, sys, warnings, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--sol-repo', default='..')
ap.add_argument('--af3', default='encoded_af3graph.csv.gz')
ap.add_argument('--fgnnsol', default=None, help='FGNNSol checkout; needed only for control B')
ap.add_argument('--n-edges', type=int, default=200)
ap.add_argument('--out', default='.')
a = ap.parse_args()
P = dict(learning_rate=0.01, max_depth=5, subsample=0.8, colsample_bytree=0.7, verbosity=0)
SEEDS = [2024, 2025, 2026, 2027, 2028]
F = {'train':'eSol_train_encoded.csv','test':'eSol_test_encoded.csv','sc':'S.cerevisiae_test_encoded.csv'}
enc = {k: pd.read_csv(os.path.join(a.sol_repo,'Encoded Data',v)) for k,v in F.items()}
feats = [c for c in enc['train'].columns if c not in ('ID','Label')]
af3 = pd.read_csv(a.af3); amap = af3.set_index(af3.ID.astype(str))[feats]
y = {k: enc[k].Label.to_numpy(float) for k in enc}
XP = lambda k: enc[k][feats].to_numpy(np.float32)
X3 = lambda k: amap.reindex(enc[k].ID.astype(str)).to_numpy(np.float32)

def run(name, X):
    out = []
    for s in SEEDS:
        its = []
        for fo,(i,j) in enumerate(KFold(5, shuffle=True, random_state=s).split(X['train'])):
            m = xgb.XGBRegressor(**P, n_estimators=1000, early_stopping_rounds=50, random_state=s+fo)
            m.fit(X['train'][i], y['train'][i], eval_set=[(X['train'][j], y['train'][j])], verbose=False)
            its.append(m.best_iteration+1)
        m = xgb.XGBRegressor(**P, n_estimators=int(round(np.mean(its))), random_state=s)
        m.fit(X['train'], y['train'])
        r = dict(config=name, seed=s, n_features=X['train'].shape[1])
        for t in ('test','sc'):
            p = np.clip(m.predict(X[t]),0,1)
            r[f'{t}_R2']=r2_score(y[t],p); r[f'{t}_AUC']=roc_auc_score(y[t]>=.5,p)
        out.append(r); print(f'  {name:34s} seed {s}  eSOL {r["test_R2"]:.4f}  yeast {r["sc_R2"]:.4f}', flush=True)
    return out

print('CONTROL A -- dimensionality or redundancy?\n')
rows = []
rng = np.random.default_rng(0)
# shuffle proxy rows within each split: same marginals, same shape, information destroyed
def XPshuf(k):
    M = XP(k).copy()
    return M[rng.permutation(len(M))]
shuf = {k: XPshuf(k) for k in ('train','test','sc')}
rows += run('AF3 + real proxy (358)', {k: np.c_[X3(k), XP(k)] for k in ('train','test','sc')})
rows += run('AF3 + SHUFFLED proxy (358)', {k: np.c_[X3(k), shuf[k]] for k in ('train','test','sc')})
rows += run('AF3 alone (179)', {k: X3(k) for k in ('train','test','sc')})
df = pd.DataFrame(rows); df.to_csv(f'{a.out}/e14_control_dimensionality.csv', index=False)
g = df.groupby('config', sort=False)[['test_R2','sc_R2']]
summ = g.mean().join(g.std(ddof=1), rsuffix='_sd')
print('\n'+summ.round(4).to_string())
alone = summ.loc['AF3 alone (179)']; real = summ.loc['AF3 + real proxy (358)']; sh = summ.loc['AF3 + SHUFFLED proxy (358)']
print(f'\n  real proxy costs AF3     eSOL {real.test_R2-alone.test_R2:+.4f}  yeast {real.sc_R2-alone.sc_R2:+.4f}')
print(f'  shuffled proxy costs AF3 eSOL {sh.test_R2-alone.test_R2:+.4f}  yeast {sh.sc_R2-alone.sc_R2:+.4f}')
print('  -> if the two costs are similar, the loss is dimensionality and "redundancy" is unsupported.')

print('\n\nCONTROL B -- proxy edge precision against standard contact definitions\n')
from Bio.PDB import PDBParser
sys.path.insert(0, a.sol_repo + '/BioGraphX-Sol-Encoding/src'); sys.path.insert(0,'.')
from biographx_sol.solubility_encoder import SolubilityEncoder
from biographx_sol.graph_engine import GraphEngine
from scipy.spatial import cKDTree
THREE={'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I','LYS':'K','LEU':'L',
       'MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S','THR':'T','VAL':'V','TRP':'W','TYR':'Y'}
par=PDBParser(QUIET=True); pr=GraphEngine(SolubilityEncoder().biophys)
idx={}
for d in ['train_data/pdbTrain','eval_data/pdbEval','test_data/pdbTest','val1_scere_data/pdbVal1_scere']:
    p=os.path.join(a.fgnnsol,'dataset',d)
    if os.path.isdir(p):
        for f in os.listdir(p):
            if f.endswith('.pdb'): idx.setdefault(f[:-4], os.path.join(p,f))
ids=[str(i) for i in pd.read_csv(os.path.join(a.sol_repo,'Encoded Data','eSol_test_encoded.csv')).ID][:a.n_edges]
res_rows=[]
for pid in ids:
    if pid not in idx: continue
    st=par.get_structure('x',idx[pid])[0]
    res=[r for ch in st for r in ch if r.id[0]==' ' and 'CA' in r and r.get_resname() in THREE]
    if len(res)<5: continue
    seq=''.join(THREE[r.get_resname()] for r in res)
    gp=pr.build_complete_graph(seq)
    ep={tuple(sorted(e.tuple)) for e in gp.es if e['interaction_type']!='backbone'}
    # definition 1: any heavy atom pair < 5 A, |i-j| >= 3
    coords=[]; own=[]
    for i,r in enumerate(res):
        for at in r:
            if at.element!='H': coords.append(at.get_coord()); own.append(i)
    coords=np.asarray(coords,float); own=np.asarray(own,int)
    t=cKDTree(coords); heavy=set()
    for ai,bi in t.query_pairs(5.0, output_type='ndarray'):
        i,j=own[ai],own[bi]
        if abs(i-j)>=3: heavy.add((min(i,j),max(i,j)))
    # definition 2: Cb-Cb (CA for Gly) < 8 A, |i-j| >= 3
    cb=np.array([(r['CB'] if 'CB' in r else r['CA']).get_coord() for r in res],float)
    t2=cKDTree(cb); cbset=set()
    for ai,bi in t2.query_pairs(8.0, output_type='ndarray'):
        if abs(ai-bi)>=3: cbset.add((min(ai,bi),max(ai,bi)))
    for nm,truth in (('heavy<5A',heavy),('CB-CB<8A',cbset)):
        if not truth: continue
        sh=len(ep&truth)
        res_rows.append(dict(ID=pid,definition=nm,proxy_edges=len(ep),true_contacts=len(truth),
                             recall=sh/len(truth), precision=sh/len(ep)))
cb=pd.DataFrame(res_rows); cb.to_csv(f'{a.out}/e14_control_contact_definitions.csv', index=False)
print(cb.groupby('definition')[['recall','precision','proxy_edges','true_contacts']].mean().round(4).to_string())
print(f'\n({cb.ID.nunique()} proteins)')
