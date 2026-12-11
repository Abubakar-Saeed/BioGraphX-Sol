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

## Results (179-feature encoder, five seeds)

Committed as `structure_ladder_summary.csv` and `structure_ladder_per_seed.csv`.

| Feature set | n | eSOL R² | eSOL AUC | *S. cerevisiae* R² | yeast AUC |
|---|---|---|---|---|---|
| P: sequence only (published) | 179 | 0.5007 ± 0.0045 | 0.8745 | 0.3766 ± 0.0068 | 0.8557 |
| S: structure only | 35 | 0.3741 ± 0.0039 | 0.8153 | 0.3141 ± 0.0083 | 0.8227 |
| **P+S** | 214 | **0.5203 ± 0.0013** | **0.8828** | **0.4471 ± 0.0051** | **0.8639** |
| P + length only | 180 | 0.4996 ± 0.0030 | 0.8734 | 0.3755 ± 0.0102 | 0.8514 |
| P+S without `S_length` | 213 | 0.5193 ± 0.0025 | 0.8817 | 0.4404 ± 0.0076 | 0.8607 |

```
structure adds        eSOL +0.0197   yeast +0.0705
length alone adds     eSOL -0.0010   yeast -0.0012
structure, no length  eSOL +0.0186   yeast +0.0638
```

**Predicted 3D structure adds real predictive value beyond the sequence encoding**, and the
gain is larger on cross-species transfer (+0.07 R² on *S. cerevisiae*) than within eSOL
(+0.02). Every one of the five seeds improves on both evaluation sets — eSOL deltas
+0.015 to +0.027, yeast +0.059 to +0.084 — so this is not seed noise.

The controls rule out the obvious confounder. Chain length alone buys nothing (−0.001 and
−0.001, both within seed scatter), and removing `S_length` from P+S leaves most of the gain
intact (+0.019 / +0.064). The information is structural, not a length proxy.

Structure alone is clearly worse than sequence alone on eSOL (0.374 against 0.501), so the
two sources are complementary rather than one dominating.

**What this means for the sequence-only framing.** The sequence encoder's surface and
contact-order descriptors are not substitutes for the structural quantities they were
intended to approximate — if they were, P+S would not improve on P. The honest reading is
narrower than "structure is unnecessary": BioGraphX-Sol reaches competitive accuracy without
any structure prediction, which is useful when no structure is available, and predicted
structure still carries information the sequence features do not capture.

Reproduce with `structure_ladder.py` as above; the numbers come from a 2-core run and are
deterministic given the seeds.

## Read alongside `../proxy_validation/`

That directory runs the complementary experiment: instead of *adding* structure descriptors,
it rebuilds the same 179 descriptors on a graph whose edges come from AlphaFold3 coordinates
rather than sequence separation. Read its opening box first: the full-model comparison
there cannot show structural recovery, because 133 of the 179 descriptors are identical in
both arms. Isolated, the graph's own contribution is not distinguishable from zero.

Taken together: the graph contributes little either way, and the structural information that
does help comes from accessibility and shape rather than contact topology. The gain measured
here comes from RSA, SASA, radius of gyration and secondary structure — quantities no contact
graph encodes, proxy or real.
