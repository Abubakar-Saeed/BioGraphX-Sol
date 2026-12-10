#!/usr/bin/env python3
"""Thirty-five per-protein descriptors computed from predicted 3D coordinates.

These are the structure features used in the revised manuscript's P / S / P+S comparison.
They exist to answer one question: does explicit 3D structure add predictive value beyond
the sequence-derived descriptors in BioGraphX-Sol's own 179-feature encoding? Nothing here
feeds the primary model, which remains structure-free.

Each descriptor is a single number per protein. Per-residue quantities (relative solvent
accessibility, 3D contact number, 3D contact order) are reduced seven ways -- mean, std,
min, max, mean over exposed residues, and mean over the first and last 30 residues -- which
is where 21 of the 35 come from. The remaining 14 are whole-chain shape, composition and
secondary-structure fractions.

Provenance of the coordinates used in the paper is recorded in this directory's README.
This script takes any directory of PDB files, so the features can be regenerated from any
structure source: AlphaFold DB entries, a local AlphaFold/ESMFold run, or experimental PDBs.

    python extract_structure_features.py --pdb-dir <dir> [--pdb-dir <dir> ...] \
        --ids "../Encoded Data/eSol_train_encoded.csv:train" \
        --ids "../Encoded Data/eSol_test_encoded.csv:test" \
        --ids "../Encoded Data/S.cerevisiae_test_encoded.csv:sc" \
        --out structure_features.csv

A file is matched to a protein by its stem, so 'P0A7B8.pdb' supplies the protein whose ID
in the encoded CSV is 'P0A7B8'.
"""
import argparse, os, warnings, numpy as np, pandas as pd, freesasa
from Bio.PDB import PDBParser
warnings.filterwarnings('ignore')

# Theoretical maximum solvent-accessible area per residue, Tien et al. 2013 (PLoS ONE 8:e80635),
# used to turn absolute SASA into relative solvent accessibility.
MAXASA = dict(zip("ACDEFGHIKLMNPQRSTVWY",
                  [129, 167, 193, 223, 240, 104, 224, 197, 236, 201,
                   224, 195, 159, 225, 274, 155, 172, 174, 285, 263]))
THREE = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H',
         'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q',
         'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}
STICK, HYDRO = set('YFWR'), set('AVILMFWY')
EXPOSED_RSA = 0.25      # conventional relative-accessibility cut for "surface"
CONTACT_A = 10.0        # Ca-Ca contact distance, matching the sequence encoder's graph
MIN_SEP = 3             # |i-j| below this is backbone adjacency, not a contact
TERM_N = 30             # residues per terminus for the Nterm/Cterm reductions

_parser = PDBParser(QUIET=True)


def _agg(name, v, surf_mask, n_term, out):
    """Reduce a per-residue vector to the seven summaries used throughout BioGraphX."""
    v = np.asarray(v, float)
    out[f'S_{name}_mean'], out[f'S_{name}_std'] = v.mean(), v.std()
    out[f'S_{name}_min'], out[f'S_{name}_max'] = v.min(), v.max()
    out[f'S_{name}_surf'] = v[surf_mask].mean() if surf_mask.any() else 0.0
    out[f'S_{name}_Nterm'], out[f'S_{name}_Cterm'] = v[:n_term].mean(), v[-n_term:].mean()


def features_for_structure(pdb_path, protein_id):
    """The 35 descriptors for one structure, or None if it is too short to describe."""
    import pydssp
    full = _parser.get_structure('x', pdb_path)
    model = full[0]
    res = [r for ch in model for r in ch
           if r.id[0] == ' ' and 'CA' in r and r.get_resname() in THREE]
    if len(res) < 5:
        return None
    seq = ''.join(THREE[r.get_resname()] for r in res)
    ca = np.array([r['CA'].get_coord() for r in res], float)
    L = len(res)

    # --- solvent accessibility: Shrake-Rupley, summed per residue, then normalised ---
    stru = freesasa.structureFromBioPDB(full)
    sa = freesasa.calc(stru)
    per = np.zeros(L)
    key = {(r.get_parent().id, str(r.id[1])): i for i, r in enumerate(res)}
    for i in range(stru.nAtoms()):
        k = (stru.chainLabel(i), stru.residueNumber(i).strip())
        if k in key:
            per[key[k]] += sa.atomArea(i)
    rsa = np.array([per[i] / MAXASA[c] for i, c in enumerate(seq)])
    exposed = rsa > EXPOSED_RSA

    # --- 3D contacts: number, and sequence separation of contacting partners ---
    D = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
    sep = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    C = (D < CONTACT_A) & (sep >= MIN_SEP)
    cn = C.sum(1).astype(float)
    co = np.where(cn > 0, (C * sep).sum(1) / np.maximum(cn, 1) / L, 0.0)

    # --- secondary structure; a chain missing backbone atoms is reported as all-loop ---
    try:
        bb = np.array([[r[x].get_coord() for x in ('N', 'CA', 'C', 'O')] for r in res], float)
        ss = pydssp.assign(bb, out_type='index')
    except Exception:
        ss = np.zeros(L, int)

    cen = ca - ca.mean(0)
    rg = float(np.sqrt((cen ** 2).sum(1).mean()))
    n_term = min(TERM_N, L)

    out = dict(ID=protein_id, S_length=float(L))
    _agg('RSA', rsa, exposed, n_term, out)
    _agg('ContactNum3D', cn, exposed, n_term, out)
    _agg('ContactOrder3D', co, exposed, n_term, out)
    out.update(
        S_frac_exposed=float(exposed.mean()),
        S_hydrophobic_SASA_frac=float(per[[c in HYDRO for c in seq]].sum() / max(per.sum(), 1e-9)),
        S_sticker_density_surf=float(np.mean([c in STICK for c, e in zip(seq, exposed) if e])
                                     if exposed.any() else 0.0),
        S_sticker_density_all=float(np.mean([c in STICK for c in seq])),
        S_total_SASA=float(per.sum()), S_SASA_per_residue=float(per.sum() / L),
        S_radius_gyration=rg, S_rg_over_L13=rg / (L ** (1 / 3)),
        S_sphericity=float(4 * np.pi * rg ** 2 / max(per.sum(), 1e-9)),
        S_frac_helix=float((ss == 1).mean()), S_frac_strand=float((ss == 2).mean()),
        S_frac_loop=float((ss == 0).mean()), S_mean_contact_density=float(cn.mean() / L))
    return out


def index_pdbs(pdb_dirs):
    """Map protein id -> file path. Earlier directories win on a duplicate stem."""
    idx = {}
    for d in pdb_dirs:
        if not os.path.isdir(d):
            raise SystemExit(f'not a directory: {d}')
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith('.pdb'):
                    idx.setdefault(f[:-4], os.path.join(root, f))
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pdb-dir', action='append', required=True,
                    help='directory of .pdb files; repeat for several, searched recursively')
    ap.add_argument('--ids', action='append', required=True,
                    help='CSV with an ID column, optionally "path:split_label"')
    ap.add_argument('--out', default='structure_features.csv')
    a = ap.parse_args()

    idx = index_pdbs(a.pdb_dir)
    print(f'{len(idx)} structures indexed')

    rows, missing = [], []
    for spec in a.ids:
        path, _, split = spec.rpartition(':') if ':' in spec else (spec, '', '')
        path = path or spec
        ids = pd.read_csv(path).ID.astype(str).tolist()
        for i, pid in enumerate(ids):
            if pid not in idx:
                missing.append(pid)
                continue
            try:
                r = features_for_structure(idx[pid], pid)
                if r:
                    if split:
                        r['split'] = split
                    rows.append(r)
                else:
                    missing.append(f'{pid}:too_short')
            except Exception as e:
                missing.append(f'{pid}:{type(e).__name__}')
            if i % 300 == 0:
                print(f'  {split or os.path.basename(path)} {i}/{len(ids)}', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    n_feat = len([c for c in df.columns if c.startswith('S_')])
    print(f'\n{len(df)} proteins, {n_feat} features -> {a.out}')
    if missing:
        print(f'{len(missing)} not described; first few: {missing[:5]}')


if __name__ == '__main__':
    main()
