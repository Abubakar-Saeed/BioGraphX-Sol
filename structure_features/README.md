# Structure features — the P / S / P+S comparison

Thirty-five per-protein descriptors computed from predicted 3D coordinates, and the script
that measures whether they add predictive value beyond BioGraphX-Sol's 179 sequence-derived
features.

**These features are not part of the BioGraphX-Sol model.** The primary model is
structure-free and stays that way. This directory exists so that the claim *"explicit 3D
structure adds X beyond the sequence encoding"* can be checked rather than asserted — a
control experiment, reported alongside the main results.

## Contents

| File | What it is |
|---|---|
| `extract_structure_features.py` | Computes the 35 descriptors from any directory of PDB files |
| `structure_ladder.py` | Trains the five feature sets under the published XGBoost protocol and reports the deltas |
| `structure_features.csv.gz` | The 35 descriptors for all 2,787 benchmark proteins, as used in the paper |
| `feature_dictionary.csv` | One row per descriptor: what it measures and how it is reduced |

## Provenance of the coordinates

The structures used for the published numbers are the **AlphaFold3 models released by Song
et al. with FGNNSol**, covering all 2,787 proteins of the eSOL benchmark and the
*S. cerevisiae* transfer set:

> Song, G.; Luo, Z.; Geng, A.; Xu, J.; Meng, Y.; Cui, F.; Wei, L.; Zou, Q.; Zhang, Z.
> Protein Solubility Prediction Using Fused Graph Convolutional Networks and Improved
> Attention Networks with AlphaFold3-Derived Features. *J. Chem. Inf. Model.* 2025.
> doi:10.1021/acs.jcim.5c02262 — code and data: https://github.com/SCrownJ/FGNNSol

Using their structures rather than predicting new ones is deliberate: it removes structure
quality as a confounder, so the comparison measures the value of the structural information
itself and not the difference between two folding runs.

`extract_structure_features.py` accepts any directory of PDB files, so the table can be
regenerated from another source — AlphaFold DB entries, a local AlphaFold or ESMFold run, or
experimental structures — without the original release.

## What the 35 descriptors are

Three per-residue quantities, each reduced seven ways (mean, std, min, max, mean over
exposed residues, mean over the first 30 and last 30 residues):

- **Relative solvent accessibility** — Shrake–Rupley SASA via `freesasa`, divided by the
  per-residue theoretical maximum of Tien et al. 2013
- **3D contact number** — Cα–Cα neighbours within 10 Å at sequence separation ≥ 3
- **3D contact order** — mean sequence separation of those contacts, normalised by length

That is 21. The remaining 14 are whole-chain: `S_length`, exposed fraction, hydrophobic
share of total SASA, sticker (YFWR) density overall and at the surface, total and
per-residue SASA, radius of gyration raw and normalised by L^(1/3), sphericity, helix /
strand / loop fractions from `pydssp`, and mean contact density.

Every descriptor is prefixed `S_` so structure and sequence features never collide when the
matrices are concatenated.

## Reproducing

The feature table is already here, so the comparison needs no structures:

```bash
python structure_ladder.py --repo .. --structure-csv structure_features.csv.gz --out .
```

Roughly 25 minutes on a modern laptop: five feature sets × five seeds × (5-fold CV with
early stopping, then one refit). Writes `structure_ladder_per_seed.csv` and
`structure_ladder_summary.csv`.

To regenerate the features from structures instead:

```bash
python extract_structure_features.py \
  --pdb-dir <directory of .pdb files> \
  --ids "../Encoded Data/eSol_train_encoded.csv:train" \
  --ids "../Encoded Data/eSol_test_encoded.csv:test" \
  --ids "../Encoded Data/S.cerevisiae_test_encoded.csv:sc" \
  --out structure_features.csv
```

Requires `biopython`, `freesasa` and `pydssp` in addition to the repository's
`requirements.txt`.

## Why the length controls matter

Nearly every structure descriptor correlates with chain length, and length is already
available from sequence alone. So the ladder includes `P + length only` and
`P+S without S_length`: if a P+S gain vanished once length was removed, it was never
structural information. Report all five rows together — the two controls are what make the
headline delta interpretable.
