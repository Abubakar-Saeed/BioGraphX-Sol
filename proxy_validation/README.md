# Validating the structural proxy against AlphaFold3 coordinates

> ## Read this first
>
> **133 of the 179 descriptors are byte-identical between the two graph constructions.**
> They are computed from the sequence and never touch the graph. Only 46 respond to it. So
> the full-model comparison below holds 74% of its input fixed, and the shared 133 features
> on their own reach eSOL R² 0.4977 against the full model's 0.4999.
>
> The full-model numbers therefore **do not** show that the sequence graph recovers
> structural information. `graph_isolation.py` compares the 46 graph-dependent features
> directly, and that is the comparison to read. Its finding: the two constructions give
> similar within-benchmark prediction (0.3591 sequence against 0.3501 AlphaFold3) while
> disagreeing about most individual descriptors (median Spearman 0.222) and most individual
> contacts (29.7% recall). On cross-species transfer the coordinate graph is twice as
> informative (yeast 0.1455 against 0.0719).
>
> Two substantially different graphs supporting similar within-benchmark prediction is a
> real observation. Structural recovery is not what it demonstrates.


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

| scale | eSOL R² | yeast R² |
|---|---|---|
| 0.85× | 0.5114 ± 0.0018 | 0.4126 ± 0.0056 |
| 1.00× | 0.5080 ± 0.0029 | 0.4128 ± 0.0058 |
| 1.15× | 0.5122 ± 0.0015 | 0.3970 ± 0.0104 |

The conclusion does not depend on the cutoff choice. Recovery ratios are deliberately not
shown: these are full-model figures, 133 of the 179 descriptors are identical in both arms,
and a ratio of R² values computed that way reads as a recovery fraction without being one.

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

Edge by edge the proxy graph is a poor contact predictor: under a standard definition it
contains under a third of the real contacts, and roughly nine in ten of its own edges are
not contacts. Read this with the isolation result below — the graph descriptors themselves
also disagree across constructions (median |Spearman| 0.222), so there is no level at which
the two graphs are shown to measure the same thing.

The two graphs therefore disagree at the contact level, and the isolation result below shows
they also disagree at the descriptor level — median |Spearman| 0.222 across the 46
graph-responsive descriptors. **There is no level at which the two are shown to measure the
same thing**, so no aggregate-correspondence claim is made here.

Recall falling with chain length is a real limitation: the sequence-separation premise
degrades on larger proteins, where contacts are increasingly long-range. Note also that this
encoding carries no triangle count and only one clustering-coefficient feature
(`Clustering_std`), so its topology descriptors are thinner than those of the
protein-localisation encoder.

## Read alongside `../structure_features/`

The two experiments answer different questions and neither is complete without the other:

- **Here:** the graph contributes little either way. Isolated, the sequence graph's 46
  descriptors give eSOL 0.3591 against 0.3501 from coordinates but yeast 0.0719 against
  0.1455, and over the shared background the graph adds +0.002 R² on eSOL while costing
  0.014 on yeast. The two constructions disagree at median |Spearman| 0.222. **Not** a model
  of contact topology.
- **`../structure_features/`:** adding 35 accessibility and shape descriptors (RSA, SASA,
  radius of gyration, secondary-structure fractions) gains +0.020 eSOL and +0.071 yeast.
  The proxy is **not** a model of solvent accessibility or global shape.

Together: the graph contributes little either way, and the structural information that does
help comes from accessibility and shape rather than from contact topology. "Structure adds
nothing" is wrong, and so is "the graph reconstructs contact topology".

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
| `graph_isolation.py` | **the comparison that actually isolates the graph** — 46 features, five configurations |
| `graph_isolation_summary.csv`, `graph_isolation_per_seed.csv` | its results |
| `graph_dependent_features.csv` | the 46 descriptors that respond to the graph |
| `graph_feature_correlation.csv` | per-feature Spearman and Pearson between the two arms |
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

## The isolation result

| configuration | n feat | eSOL R² | yeast R² |
|---|---|---|---|
| graph features only, sequence graph | 46 | 0.3591 ± 0.0045 | 0.0719 ± 0.0096 |
| graph features only, AlphaFold3 graph | 46 | 0.3501 ± 0.0038 | **0.1455 ± 0.0051** |
| **shared background only, no graph** | **133** | **0.4977 ± 0.0028** | **0.3861 ± 0.0112** |
| shared + sequence graph (= published 179) | 179 | 0.4999 ± 0.0027 | 0.3726 ± 0.0060 |
| shared + AlphaFold3 graph | 179 | 0.5080 ± 0.0020 | 0.4066 ± 0.0129 |

```
the sequence graph buys, over the shared background   eSOL +0.0021   yeast -0.0135
the AF3 graph buys, over the shared background        eSOL +0.0102   yeast +0.0205
```

Three readings, stated plainly because they are not all favourable:

1. **This encoding's predictive power is in its sequence-derived physicochemical
   descriptors, not its graph topology.** The graph adds +0.002 R² on eSOL and *costs*
   0.014 on cross-species transfer.
2. **The two graph constructions disagree about what they measure.** Median |Spearman|
   0.222 across the 46; 26 of 46 below 0.3. `Degree_std` averages 6.30 against 2.31 at
   ρ = −0.003. The descriptors that agree best are those where the graph term is diluted by
   sequence terms, plus betweenness (ρ = 0.906), which genuinely tracks.
3. **The proxy's topology does not transfer across species.** Graph-only yeast R² 0.0719
   against 0.1455 from coordinates. Within eSOL the sequence graph is marginally ahead.

Withdrawn on the strength of this: any claim that the proxy "recovers" a stated percentage
of structural signal, and any claim that it is a good model of contact topology.
