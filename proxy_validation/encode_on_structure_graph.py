#!/usr/bin/env python3
"""Encode every benchmark protein twice -- proxy graph and AlphaFold3 graph -- and compare.

The published encoder is used unchanged for both. Only `extractor.graph_engine` is replaced,
which is the single place the edge criterion lives, so the two feature matrices differ by
the edge criterion and nothing else.

    python run_structure_graph.py --sol-repo <BioGraphX-Sol> --fgnnsol <FGNNSol> \
        --out out_e14 [--scale 1.0] [--limit N]
"""
import argparse, os, sys, time, warnings, numpy as np, pandas as pd
from Bio.PDB import PDBParser
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--sol-repo', default='..'); ap.add_argument('--fgnnsol', required=True)
ap.add_argument('--out', default='out_e14')
ap.add_argument('--scale', type=float, default=1.0,
                help='multiply every Angstrom cutoff by this, for the sensitivity sweep')
ap.add_argument('--limit', type=int, default=0, help='first N proteins only, for testing')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

sys.path.insert(0, os.path.join(a.sol_repo, 'BioGraphX-Sol-Encoding', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from biographx_sol.solubility_encoder import SolubilityEncoder
from biographx_sol.solubility_encoder import SELECTED_FEATURE_NAMES
from structure_graph_engine import Structure3DGraphEngine

THREE = {'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I',
         'LYS':'K','LEU':'L','MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S',
         'THR':'T','VAL':'V','TRP':'W','TYR':'Y'}
SPLITS = [('train','eSol_train_encoded.csv'), ('test','eSol_test_encoded.csv'),
          ('sc','S.cerevisiae_test_encoded.csv')]

par = PDBParser(QUIET=True)
idx = {}
for d in ['train_data/pdbTrain','eval_data/pdbEval','test_data/pdbTest','val1_scere_data/pdbVal1_scere']:
    p = os.path.join(a.fgnnsol, 'dataset', d)
    if os.path.isdir(p):
        for f in os.listdir(p):
            if f.endswith('.pdb'): idx.setdefault(f[:-4], os.path.join(p, f))
print(f'{len(idx)} structures, {len(SELECTED_FEATURE_NAMES)} features per protein, '
      f'cutoff scale {a.scale}', flush=True)

enc = SolubilityEncoder()
engine = Structure3DGraphEngine(enc.biophys, scale=a.scale)
enc.idp_extractor.graph_engine = engine          # the only substitution

rows, skipped, t0 = [], [], time.time()
for split, f in SPLITS:
    ids = pd.read_csv(os.path.join(a.sol_repo, 'Encoded Data', f))
    todo = ids.ID.astype(str).tolist()
    if a.limit: todo = todo[:a.limit]
    labels = dict(zip(ids.ID.astype(str), ids.Label))
    for k, pid in enumerate(todo):
        if pid not in idx:
            skipped.append(f'{pid}:no_structure'); continue
        try:
            st = par.get_structure('x', idx[pid])[0]
            res = [r for ch in st for r in ch
                   if r.id[0] == ' ' and 'CA' in r and r.get_resname() in THREE]
            seq = ''.join(THREE[r.get_resname()] for r in res)
            if len(seq) < 5:
                skipped.append(f'{pid}:too_short'); continue
            engine.set_structure(res)
            v = enc.encode_protein(pid, seq)
            rows.append(dict(ID=pid, split=split, Label=labels[pid],
                             **dict(zip(SELECTED_FEATURE_NAMES, v))))
        except Exception as e:
            skipped.append(f'{pid}:{type(e).__name__}:{e}')
        if k and k % 100 == 0:
            el = time.time() - t0
            print(f'  {split} {k}/{len(todo)}  {el:.0f}s  ({el/max(len(rows),1):.2f}s/protein)',
                  flush=True)

df = pd.DataFrame(rows)
tag = '' if a.scale == 1.0 else f'_scale{a.scale:g}'
out = f'{a.out}/encoded_af3graph{tag}.csv'
df.to_csv(out, index=False)
print(f'\n{len(df)} proteins encoded in {time.time()-t0:.0f}s -> {out}')
if skipped:
    print(f'{len(skipped)} skipped; first few: {skipped[:5]}')
