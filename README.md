# Atlas Nogood Hypergraph (`atlas-nogood-hypergraph`)

`SPDX-License-Identifier: LicenseRef-MITNC-1.0` · `certifies_zero_unknowns: false`

Empirical topological and CDCL unit-propagation study (`PVFT-NOGOOD-HYPERGRAPH-SLIP-01`) testing whether verified cross-layer failure clauses ("nogoods") accumulate pruning power linearly, exponentially, or via **conditional ternary clause-width shrinkage ($3 \to 2 \to 1$) and percolation slip** — controlled against **`R = 200` exact degree- and width-preserving bipartite-rewired null hypergraphs** across two orthogonal node extractors.

![Atlas Nogood Hypergraph vs 200 Degree- and Width-Preserving Rewired Nulls](evidence/nogood_hypergraph_slip_chart.png)

## 1. Headline Empirical Findings (Thesis-Clean Public Corpus: `669` Entries, `0` Blind Positives)

All numbers below come directly from [evidence/nogood_hypergraph_results.json](evidence/nogood_hypergraph_results.json) (`610` rich structured nogoods + `59` low-bit blind fail flags; `5` `junhan_sun` / non-thesis isolation entries explicitly excluded prior to analysis; `1,200/1,200` exact Maslov-Sneppen degree- and width-preservation checks passed).

1. **Stack nogoods are predominantly ternary+ cross-layer knots, not binary chains:** `497 / 575` (`86.4%`) of canonical multi-primitive nogoods have arity **`w >= 3`** (mean width `5.11`), and `94.1%` bridge `>= 2` stack layers (`63.7%` bridge `>= 3`).
2. **Cumulative pruning follows a logistic percolation S-curve — neither linear nor exponential:**
   - **Extractor A (`48` canonical primitives across `L0..L5`, `w >= 2`):** Logistic Percolation **`R² = 0.9916`** beats Linear (`R² = 0.456`, **`ΔAIC = -129.4`**) and Exponential (`R² = 0.383`, **`ΔAIC = -135.4`**).
   - **Extractor A (`w >= 3` strictly ternary+):** Logistic **`R² = 0.9920`** beats Linear (`ΔAIC = -64.2`) and Exponential (`ΔAIC = -74.9`).
   - **Extractor B (`120` blind unsupervised statistical tokens, zero human ontology, `w >= 3`):** Logistic **`R² = 0.9896`** beats Linear (`ΔAIC = -225.7`) and Exponential (`ΔAIC = -118.3`).
3. **Measured conditional squish (`3 -> 2 -> 1`) and rising marginal leverage ("anti-friction"):**
   - On strictly ternary canonical nogoods (`w >= 3`), step 1 yields **`0.00`** free kills while squishing `6.60` ternary knots into the width-2 primed reservoir.
   - As the `w = 2` reservoir climbs (`6.6 -> 9.1 -> 15.1 -> 17.7` knots), marginal free kills per probe accelerate from **`0.25 -> 0.28 -> 0.53`** to a slip peak of **`1.10–1.15` free kills/probe** at steps 5–7 (`3.70×` peak-to-initial), freeing `35.5%–42.9%` of primitives under random order (`30/48 = 62.5%` under greedy hub order) with zero additional probes before saturating at the irreducible core.
4. **Measured `2.74×` super-linear marginal gain from adding `+87` blind `EXP9` seam nogoods:**
   - Growing canonical multi-primitive edges from `502` (pre-EXP9) to `575` (`+14.5%` edges via `EXP9` `2×2` Mirror Twin Darkly Seams A–D, before GPU unblinding) lifted random-order free kills from **`14.73 -> 20.60`** (**`+39.9%`**), early-kill AUC from `0.223 -> 0.307` (`+37.3%`), and max single-step slip from `4.48 -> 6.23` (`+39.1%`).

## 2. Real Hypergraph vs `R = 200` Exact Degree- & Width-Preserving Rewired Nulls

| Arm & Metric | Real Atlas | Rewired Null (`R = 200`) | `z`-score | `p` (2-sided) | Interpretation |
|---|---:|---:|---:|---:|---|
| **A (`w>=2`) 3-Way Motif Repeat Mass** | **`48,905`** | `32,922 ± 1,445` | **`+11.06`** | **`0.00995`** | Real >> Null |
| **A (`w>=3`) 3-Way Motif Repeat Mass** | **`48,905`** | `34,318 ± 1,501` | **`+9.72`** | **`0.00995`** | Real >> Null |
| **B (Unsup `w>=3`) 3-Way Motif Repeat Mass** | **`18,397`** | `6,351 ± 230` | **`+52.40`** | **`0.00995`** | Real >> Null |
| **A (`w>=3`) Edge Pairs Sharing `>=3` Nodes** | **`18,895`** | `16,483 ± 312` | **`+7.72`** | **`0.00995`** | Real >> Null |
| **A (`w>=2` full) Primed `w=2` Reservoir Peak** | **`66.35`** | `53.34 ± 3.97` | **`+3.28`** | **`0.00995`** | Real > Null |
| **A (`w>=2` full) Ternary-Origin Slips** | **`7.95`** | `5.43 ± 0.87` | **`+2.91`** | **`0.00995`** | Real > Null |
| **B (Unsup `w>=3`) Cascade Burstiness** | **`0.3409`** | `0.2365 ± 0.0091` | **`+11.42`** | **`0.00995`** | Real >> Null (burstier) |
| **B (Unsup `w>=3`) Cascade Fano Factor** | **`1.4315`** | `1.3016 ± 0.0388` | **`+3.35`** | **`0.00995`** | Real > Null |
| **A (`w>=3`) Total Free Kills (random order)** | `17.03` | `16.36 ± 0.70` | `+0.95` | `0.388` | **Null not beaten** |
| **B (Unsup `w>=3`) Total Free Kills (random)** | `30.40` | `39.31 ± 0.58` | **`-15.36`** | **`0.00995`** | **Real < Null (modular)** |
| **A (`w>=3`) `>=3`-Layer Span Fraction** | `63.7%` | `78.5% ± 1.5%` | **`-10.25`** | **`0.00995`** | **Real < Null (localized)** |

## 3. Exact Mechanism Separated by the Rewired Null (Honest Falsification Split)

The exact configuration-model null cleanly refutes the naive claim that "all cross-layer cascades exceed random wiring" and isolates two separate mechanisms:

1. **Degree heterogeneity + ternary arity (`86.4%` `w >= 3`) drives the smooth percolation S-curve:** A degree- and width-preserving rewired hypergraph produces almost the same total random-order free kills on canonical `L0..L5` (`16.36` vs `17.03`, `p = 0.388`).
2. **Real stack topology beyond degree/width creates modular 3-way fault pockets and bursty stick-slip:** Real nogoods repeat identical 3-primitive motifs far above chance (`z = +9.72` to `+11.06` canonical; `z = +52.40` unsupervised), accumulate larger primed `w = 2` reservoirs (`z = +3.28`), and release sharper local bursts (`burstiness z = +11.42`, `Fano z = +3.35`) while keeping unrelated domains decoupled (`>=3`-layer span `z = -10.25`, global unsupervised free kills `z = -15.36`).

## 4. Reproduce & Verify Locally

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```

See [evidence/PREREGISTRATION.json](evidence/PREREGISTRATION.json) for frozen source hashes, exclusion list, and falsification rules.
