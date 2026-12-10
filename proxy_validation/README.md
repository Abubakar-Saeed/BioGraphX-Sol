# Validating the structural proxy against real coordinates

BioGraphX builds its interaction graph from **sequence separation**: two residues may form
an edge if they are close enough along the chain and their side chains are chemically
compatible. The justification is polymer physics — residues near each other in sequence are
usually near each other in space — so the graph is described as a constraint-based
structural proxy.

This directory tests that premise directly. The same 179 descriptors are recomputed on a
graph whose edges come from **AlphaFold3-predicted 3D distances**, and the two
feature sets are compared under an identical model with identical splits, **at identical
feature dimensionality**.

It follows the design BioGraphX-RNA used against RNAfold: rebuild the same descriptors on a
structure-derived graph and compare like for like, rather than against a differently sized
feature set.

## What changes, and what does not

One substitution: `extractor.graph_engine` is replaced with `Structure3DGraphEngine`. An
edge is admitted when the two residues' side chains come within the conventional distance
for that interaction type, instead of within a sequence-separation threshold.

The residue chemistry rules, interaction strengths, distance-decay form, hybrid-interaction
logic, backbone fill and all 179 downstream descriptors are the published encoder,
unmodified. So the two feature matrices differ by the edge criterion and nothing else.

Distance is the **minimum heavy-atom separation between the two side chains**, so a long
side chain reaching across a cleft registers the contact it actually makes. Glycine, having
no side chain, uses CA.

> **The Ångström cutoffs are a design choice, not the paper's.** The published thresholds
> are in residues of sequence separation and have no Ångström equivalent, so each
> interaction type was given the conventional distance for that interaction from the
> structural-biology literature, cited inline in `structure_graph_engine.py`. Because a
> different reasonable choice would give different numbers, the result is reported at three
> cutoff scales below.

## Result

Five seeds, published hyperparameters, published protocol.

| Graph | n feat | eSOL R² | eSOL AUC | *S. cerevisiae* R² | yeast AUC |
|---|---|---|---|---|---|
| proxy graph (published) | 179 | 0.5007 ± 0.0045 | 0.8745 | 0.3766 ± 0.0068 | 0.8557 |
| **AlphaFold3 contact graph** | 179 | **0.5080 ± 0.0029** | **0.8773** | **0.4128 ± 0.0058** | **0.8664** |
| both graphs | 358 | 0.5074 ± 0.0046 | 0.8773 | 0.3961 ± 0.0059 | 0.8590 |

**The coordinate-derived graph leads by 0.0073 R² on eSOL and 0.0362 on the cross-species
set** — ahead on every seed, by +0.003 to +0.011 and +0.029 to +0.041. So the deterministic
proxy reaches most of what a predicted-coordinate graph reaches, at identical feature
dimensionality and with no structure prediction, and its shortfall is five times larger
across species than within eSOL.

> **Two things this does not show.** First, the combined 358-feature row is *not* evidence
> that the graphs are redundant. It scores below the coordinate graph alone, but a control
> replacing the 179 proxy columns with row-shuffled, information-free columns of the same
> shape costs about the same (yeast −0.013 against −0.016), so the shortfall is a
> dimensionality effect. On eSOL the real columns beat the shuffled ones by +0.0065, which
> points weakly the other way. Second, these are *predicted* coordinates, so the comparison
> bounds the proxy against a structure predictor, not against ground truth.

### Cutoff sensitivity

Every cutoff scaled together, AlphaFold3-graph configuration:

| scale | eSOL R² | yeast R² | proxy recovers (eSOL / yeast) |
|---|---|---|---|
| 0.85× | 0.5114 ± 0.0018 | 0.4126 ± 0.0056 | 97.9% / 91.3% |
| 1.00× | 0.5080 ± 0.0029 | 0.4128 ± 0.0058 | 98.6% / 91.2% |
| 1.15× | 0.5122 ± 0.0015 | 0.3970 ± 0.0104 | 97.8% / 94.9% |

The conclusion does not depend on the cutoff choice.

### Edge-level agreement

500 proteins, backbone edges excluded so this concerns interaction edges rather than chain
connectivity (`edge_agreement.csv`):

| | |
|---|---|
| ground truth | recall | precision |
|---|---|---|
| any heavy-atom pair < 5 Å, \|i−j\| ≥ 3 | **0.297** | 0.123 |
| Cβ–Cβ < 8 Å (CA for Gly), \|i−j\| ≥ 3 | **0.281** | 0.111 |
| this directory's own interaction-typed 3D graph | 0.519 | 0.080 |

Correlation of recall with chain length: −0.45.

Use the standard definitions, not the third row: scoring the proxy against this directory's
own chemistry-filtered graph measures it against a small, self-defined target and flatters
the recall.

**This is what makes the claim precise.** Edge by edge the proxy graph is a poor contact
predictor: under a standard definition it contains under a third of the real contacts, and
roughly nine in ten of its own edges are not contacts. Yet its aggregate descriptors come
within 0.0073 R² of the coordinate-derived graph.

The correspondence is therefore **statistical, at the level of aggregate topology** — the
degree distribution, betweenness, clustering spread and contact order that the 179
descriptors actually summarise — and not at the level of individual contacts. Worth noting
that this encoding carries no triangle count and only one clustering-coefficient feature
(`Clustering_std`), so the recovery is achieved through degree, betweenness and contact
order rather than through any direct measure of local packing. Recall falling with chain length is a real limitation: the sequence-separation
premise degrades on larger proteins, where contacts are increasingly long-range.

## Read alongside `../structure_features/`

The two experiments answer different questions and neither is complete without the other:

- **Here:** replacing the proxy graph with a predicted contact graph gains only +0.007 eSOL
  and +0.036 yeast. The proxy **is** a good model of contact topology.
- **`../structure_features/`:** adding 35 accessibility and shape descriptors (RSA, SASA,
  radius of gyration, secondary-structure fractions) gains +0.020 eSOL and +0.071 yeast.
  The proxy is **not** a model of solvent accessibility or global shape.

Together: the constraint graph proxies the folded structure's contact topology, not its
surface. "Structure adds nothing" and "the proxy is redundant" are both wrong.

## Reproducing

The AlphaFold3-graph feature matrix is committed, so the comparison needs no structures:

```bash
cd proxy_validation
python graph_comparison.py            # ~12 min, five seeds, three configurations
```

To regenerate the matrix, or to run at a different cutoff scale, you need a directory of
structures — the coordinates used here are the AlphaFold3 models released with FGNNSol
(Song et al., *J. Chem. Inf. Model.* 2025, doi:10.1021/acs.jcim.5c02262,
https://github.com/SCrownJ/FGNNSol), which cover all 2,787 benchmark proteins:

```bash
python encode_on_structure_graph.py --fgnnsol <FGNNSol checkout>    # ~5 min
python edge_agreement.py --fgnnsol <FGNNSol checkout> --n 500       # ~3 min
```

`encode_on_structure_graph.py` takes `--scale` to rescale every cutoff. Requires
`biopython` and `scipy` in addition to the repository's `requirements.txt`.

The AlphaFold3 model of each protein is residue-for-residue identical to the encoder's
input sequence — checked on 400 proteins, 400 exact matches — so the comparison is over the
same residues in both arms.

## Files

| | |
|---|---|
| `structure_graph_engine.py` | the 3D-contact graph engine; cutoffs with their literature sources |
| `encode_on_structure_graph.py` | encodes all 2,787 proteins through the published encoder on that graph |
| `graph_comparison.py` | the matched-dimensionality comparison |
| `edge_agreement.py` | precision and recall of proxy edges against real contacts |
| `encoded_af3graph.csv.gz` | the 179 descriptors computed on the AlphaFold3 graph |
| `graph_comparison_summary.csv`, `graph_comparison_per_seed.csv` | results at 1.00× |
| `graph_comparison_summary_scale0.85.csv`, `..._scale1.15.csv` | sensitivity arms |
| `edge_agreement.csv` | per-protein edge statistics |
| `controls.py` | the dimensionality control and the standard-contact-definition control |
| `control_dimensionality.csv`, `control_contact_definitions.csv` | their output |

## Known limitations

Stated here rather than left for a reader to find:

- **The coordinates are predicted.** This bounds the proxy against AlphaFold3, not against
  experimental structure. The proxy could be closer to the true structure than to AF3's
  estimate of it, so the coordinate-derived graph is not an upper bound.
- **The Ångström cutoffs have no published equivalent** of the encoder's sequence-separation
  thresholds. The ±15% sweep scales them all by one factor, so it tests the graph's overall
  tightness and never the *relative* calibration between interaction types — which is the
  part with no basis in the original design.
- **The chemistry mix shifts.** Share of non-backbone edges: hydrogen bonds 31.8% in the
  proxy graph against 13.8% in the coordinate graph, salt bridges 8.5% against 1.5%. Strict
  heavy-atom criteria applied to predicted coordinates without hydrogens miss hydrogen bonds
  that sit at 3.6–4.0 Å. "The same rules with a different distance criterion" is true of the
  code and only loosely true of the resulting graph.
- **The decay term was ported unchanged** from residues to Ångströms. Sequence separations
  spread across their range while contact distances pile up near the cutoff, so edge weights
  average 0.741 in the proxy graph and 0.670 in the coordinate graph, which never reaches
  1.0.
- **No confidence intervals** on the two deltas yet. Five seeds, all positive, is a sign
  test at p = 0.031 one-sided.
- **One structure source**, and glycine uses CA for want of a side chain.
