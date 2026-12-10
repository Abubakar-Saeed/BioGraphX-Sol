#!/usr/bin/env python3
"""How well does the sequence-separation graph recover real spatial contacts?

Treats the AlphaFold3 contact graph as ground truth and scores the proxy graph against it,
per protein. This tests the polymer-physics premise directly, rather than through downstream
accuracy: does an edge admitted on sequence separation correspond to a residue pair that is
actually in contact?

    python edge_agreement.py --sol-repo <repo> --fgnnsol <repo> --n 500 --out .
"""
import argparse, os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from Bio.PDB import PDBParser

ap = argparse.ArgumentParser()
ap.add_argument('--sol-repo', default='..'); ap.add_argument('--fgnnsol', required=True)
ap.add_argument('--n', type=int, default=500); ap.add_argument('--out', default='.')
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.sol_repo, 'BioGraphX-Sol-Encoding', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from biographx_sol.solubility_encoder import SolubilityEncoder
from biographx_sol.graph_engine import GraphEngine
from structure_graph_engine import Structure3DGraphEngine

THREE = {'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I',
         'LYS':'K','LEU':'L','MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S',
         'THR':'T','VAL':'V','TRP':'W','TYR':'Y'}
par = PDBParser(QUIET=True)
enc = SolubilityEncoder()
proxy = GraphEngine(enc.biophys); d3 = Structure3DGraphEngine(enc.biophys)

idx = {}
for d in ['train_data/pdbTrain','eval_data/pdbEval','test_data/pdbTest','val1_scere_data/pdbVal1_scere']:
    p = os.path.join(a.fgnnsol, 'dataset', d)
    if os.path.isdir(p):
        for f in os.listdir(p):
            if f.endswith('.pdb'): idx.setdefault(f[:-4], os.path.join(p, f))

ids = []
for f in ['eSol_train_encoded.csv','eSol_test_encoded.csv','S.cerevisiae_test_encoded.csv']:
    d = pd.read_csv(os.path.join(a.sol_repo, 'Encoded Data', f))
    ids += [(str(i), f.split('_')[0]) for i in d.ID]
rng = np.random.default_rng(0)
pick = [ids[i] for i in rng.choice(len(ids), min(a.n, len(ids)), replace=False)]

rows = []
for k, (pid, split) in enumerate(pick):
    if pid not in idx: continue
    try:
        st = par.get_structure('x', idx[pid])[0]
        res = [r for ch in st for r in ch
               if r.id[0] == ' ' and 'CA' in r and r.get_resname() in THREE]
        seq = ''.join(THREE[r.get_resname()] for r in res)
        if len(seq) < 5: continue
        gp = proxy.build_complete_graph(seq)
        d3.set_structure(res); gs = d3.build_complete_graph(seq)
        # backbone edges are in both graphs by construction; exclude them so the
        # comparison is about interaction edges, not chain connectivity
        ep = {tuple(sorted(e.tuple)) for e in gp.es if e['interaction_type'] != 'backbone'}
        es = {tuple(sorted(e.tuple)) for e in gs.es if e['interaction_type'] != 'backbone'}
        if not ep or not es: continue
        sh = len(ep & es)
        rows.append(dict(ID=pid, split=split, L=len(seq), proxy_edges=len(ep),
                         af3_edges=len(es), shared=sh,
                         recall=sh/len(es), precision=sh/len(ep),
                         jaccard=sh/len(ep | es),
                         density_ratio=len(es)/len(ep)))
    except Exception:
        continue
    if k and k % 100 == 0: print(f'  {k}/{len(pick)}', flush=True)

df = pd.DataFrame(rows)
df.to_csv(f'{a.out}/edge_agreement.csv', index=False)
print(f'\n{len(df)} proteins\n')
print(df[['L','proxy_edges','af3_edges','recall','precision','jaccard','density_ratio']]
      .describe().loc[['mean','std','25%','50%','75%']].round(4).to_string())
print(f"\nrecall    (true 3D contacts the proxy graph contains): {df.recall.mean():.3f} "
      f"+/- {df.recall.std():.3f}")
print(f"precision (proxy edges that are real 3D contacts):      {df.precision.mean():.3f} "
      f"+/- {df.precision.std():.3f}")
print(f"\ncorrelation of recall with chain length: {df.L.corr(df.recall):+.3f}")
