#!/usr/bin/env python3
"""The BioGraphX constraint graph, rebuilt on AlphaFold3 coordinates.

The published proxy argument rests on a polymer-physics premise: residues close in
sequence are usually close in 3D, so sequence separation can stand in for spatial
proximity when deciding which residues interact. BioGraphX-RNA tested its own version of
this premise by rebuilding the same 149 descriptors on an RNAfold-derived graph -- same
model, same splits, "a comparison at identical feature dimensionality".

This is that test for the protein case. One thing changes: an edge is admitted on the
measured 3D distance between two residues' side chains instead of on their separation
along the chain. The residue chemistry rules, the interaction strengths, the
distance-decay weighting, the hybrid-interaction logic, the backbone fill and every one of
the 179 downstream descriptors are the published code, untouched.

So the output is 179 proxy-graph features against 179 true-structure features, and the
difference between them is attributable to the edge criterion alone.

    THE CUTOFFS BELOW ARE A DESIGN CHOICE, NOT THE PAPER'S.
The published thresholds are in residues of sequence separation and have no Angstrom
equivalent, so each interaction type is given the conventional distance for that
interaction from the structural-biology literature, cited inline. A different reasonable
choice would give somewhat different numbers, which is why run_structure_graph.py sweeps a
global scale factor over the whole set and reports the result at each scale.
"""
import numpy as np
from scipy.spatial import cKDTree

import os, sys
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'BioGraphX-Sol-Encoding', 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from biographx_sol.graph_engine import GraphEngine

# Minimum side-chain heavy-atom separation admitting each interaction, in Angstroms.
CUTOFFS_A = {
    'hydrophobic':       5.0,   # apolar carbon contact, conventional 5 A shell
    'hydrogen_bond':     3.5,   # donor-acceptor heavy-atom distance, standard geometric criterion
    'salt_bridge':       4.0,   # charged-group N/O separation (Barlow & Thornton 1983)
    'disulfide':         2.5,   # S-S bond is ~2.05 A; slack for model error
    'pi_interaction':    6.0,   # aromatic-aromatic, ring-atom proximity
    'cation_pi':         6.0,   # cation to ring (Gallivan & Dougherty 1999)
    'van_der_waals':     4.5,   # sum of typical carbon vdW radii plus tolerance
    'ch_pi':             4.5,   # C-H donor carbon to ring atom
    'nh_pi':             4.5,   # N-H donor nitrogen to ring atom
    'carbonyl_carbonyl': 4.0,   # C=O...C=O (Maccallum et al. 1995)
    'sulfur_pi':         5.5,   # sulfur to aromatic ring (Reid et al. 1985)
}
BACKBONE_ATOMS = {'N', 'CA', 'C', 'O', 'OXT'}


def sidechain_atoms(residue):
    """Side-chain heavy atoms; CA stands in for glycine, which has no side chain."""
    out = [a for a in residue
           if a.element != 'H' and a.get_id() not in BACKBONE_ATOMS]
    if not out:
        out = [residue['CA']]
    return out


class Structure3DGraphEngine(GraphEngine):
    """GraphEngine with the edge criterion swapped from sequence separation to 3D distance.

    Everything else is inherited: extract_per_residue_graph_features is not overridden, so
    the 179 descriptors are computed by the published code on whichever graph it is handed.
    """

    def __init__(self, biophysics_strategy, scale=1.0):
        super().__init__(biophysics_strategy)
        self.cutoffs = {k: v * scale for k, v in CUTOFFS_A.items()}
        self._max_cut = max(self.cutoffs.values())
        self._pairs = None

    def set_structure(self, residues):
        """Precompute the residue pairs in spatial contact, with their distances.

        Taking the minimum over side-chain heavy atoms rather than a Ca-Ca distance means a
        long side chain reaching across a cleft registers the contact it actually makes.
        """
        coords, owner = [], []
        for i, r in enumerate(residues):
            for a in sidechain_atoms(r):
                coords.append(a.get_coord())
                owner.append(i)
        coords = np.asarray(coords, float)
        owner = np.asarray(owner, int)

        tree = cKDTree(coords)
        best = {}
        for ai, bi in tree.query_pairs(self._max_cut, output_type='ndarray'):
            i, j = owner[ai], owner[bi]
            if i == j:
                continue
            if i > j:
                i, j = j, i
            d = float(np.linalg.norm(coords[ai] - coords[bi]))
            if d < best.get((i, j), np.inf):
                best[(i, j)] = d
        self._pairs = best
        self._n_res = len(residues)

    def build_complete_graph(self, sequence):
        import igraph as ig
        if self._pairs is None:
            raise RuntimeError('set_structure() must be called before build_complete_graph()')
        seq = sequence.upper()
        n = len(seq)
        if n != self._n_res:
            raise ValueError(f'sequence has {n} residues, structure has {self._n_res}')

        graph = ig.Graph(n, directed=False)
        graph.vs['residue'] = list(seq)
        edges = []
        attrs = {'weight': [], 'interaction_type': [], 'is_hybrid': []}
        rules = self.biophys.interaction_rules

        for (i, j), d3 in self._pairs.items():
            aa1, aa2 = seq[i], seq[j]
            found = {t for t, cut in self.cutoffs.items()
                     if d3 <= cut and self.biophys.check_interaction(aa1, aa2, t)}
            if not found:
                continue
            # identical to the published selection: strongest interaction type wins
            dominant = max(found, key=lambda t: rules[t]['strength'])
            w = rules[dominant]['strength']
            # identical decay form, with 3D distance over the 3D cutoff
            w *= (1 - (d3 / self.cutoffs[dominant]) * 0.3)
            hybrid = 0
            if len(found) >= 2:
                for _, hr in self.biophys.hybrid_interactions.items():
                    if hr['primary'] in found and hr['secondary'] in found:
                        hybrid = 1
                        w *= hr['weight']
                        break
            edges.append((i, j))
            attrs['weight'].append(min(w, 1.0))
            attrs['interaction_type'].append(dominant)
            attrs['is_hybrid'].append(hybrid)

        if edges:
            graph.add_edges(edges)
            for a, v in attrs.items():
                graph.es[a] = v

        # identical backbone fill
        backbone = [(i, i + 1) for i in range(n - 1) if not graph.are_adjacent(i, i + 1)]
        if backbone:
            start = graph.ecount()
            graph.add_edges(backbone)
            graph.es[start:]['weight'] = [1.0] * len(backbone)
            graph.es[start:]['interaction_type'] = ['backbone'] * len(backbone)
            graph.es[start:]['is_hybrid'] = [0] * len(backbone)
        return graph
