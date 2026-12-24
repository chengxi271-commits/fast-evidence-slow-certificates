<a href="https://chengxi271-commits.github.io/fast-evidence-slow-certificates/">
  <picture>
    <source media="(max-width: 600px)" srcset="./docs/cover-mobile.svg">
    <img width="100%" src="./docs/cover.svg" alt="Fast Evidence, Slow Certificates: Feedback under Persistent Withholding. Yixi Chen, The University of Hong Kong. AAMAS 2027. Fault-free four-premise completion probabilities at deadline t = 2 (singleton rate 1.2, joint rate 1.0): 0.2213 for pure robust progress, 0.6445 when switching from joint search at τ = 1, and 0.8647 for static joint search.">
  </picture>
</a>

<p align="center">
  <a href="https://chengxi271-commits.github.io/fast-evidence-slow-certificates/"><picture><source media="(max-width: 600px)" srcset="./docs/explore-small.svg"><img src="./docs/explore.svg" width="31%" alt="Interactive demo"></picture></a>
  <a href="https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf"><picture><source media="(max-width: 600px)" srcset="./docs/paper-link-small.svg"><img src="./docs/paper-link.svg" width="31%" alt="Paper PDF"></picture></a>
  <a href="https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf"><picture><source media="(max-width: 600px)" srcset="./docs/supp-link-small.svg"><img src="./docs/supp-link.svg" width="31%" alt="Supplement PDF"></picture></a>
</p>

<p align="center">
  <a href="https://orcid.org/0009-0004-7084-0395">Yixi Chen</a> · The University of Hong Kong · <b>AAMAS 2027 Proceedings</b>
</p>

## Should you collect four clues one by one or wait for all four together?

When four fault-free premises are needed, searching one by one yields 1.2 arrivals per unit of effort on average, whereas a joint action delivers all four together at rate 1. Under a short deadline, waiting for the full set finishes far more often.

**Switching from joint search to robust progress at τ = 1 lifts completion from 22.13% to 64.45%.** Fixed switch and robust progress share the same long-run failure decay exponent, unlike pure joint search.

[**Change the deadline →**](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/) &nbsp; · &nbsp; [Jump to the crossover](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/#crossover) &nbsp; · &nbsp; [Exact values](analyses/data/hybrid.csv)

<details>
<summary>Why do the curves cross so late?</summary>

Finishing four separate waits before a short deadline is rare, even when each wait is slightly shorter. On a logarithmic scale, sequential search catches all-at-once search only at t ≈ 53.785, where failure drops to 4.38 × 10⁻²⁴ in this construction.

Setting τ = 0 gives pure robust progress. Any finite τ > 0 preserves the same tail exponent while lowering mean effort here, and when τ ≥ t the hybrid and joint strategies behave identically up to the deadline.

[Main paper · Figure 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=5) · [Derivation · §2.2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=6) · [Crossover data](analyses/data/crossing.csv)

</details>

## Read the paper

[Paper · 9 pages](paper.pdf) · [Supplement · 17 pages](supplement.pdf) · [Offline demo · ZIP](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/offline.zip) · [Reproduce](#reproduce) · [Cite](#citation)

### Persistent withholding

A certificate is any set of verified evidence atoms sufficient to answer a query; a minimal one is a witness. In [Figure 1](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=2), **a ∧ (b ∨ c)**, supplying b and c adds evidence while withholding a blocks completion.

We study certificate discovery under fixed faulty identities and known stationary marked-Poisson arrivals. Maximizing the worst-case rate of finding a new evidence atom achieves the optimal long-run decay exponent for the worst-case probability of remaining incomplete. No policy depending on visible history achieves a higher exponent, and minimal witnesses need no enumeration.

[Theorem 1 · optimal feedback rate](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=3) · [Proof · fixed faulty identities](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=2)

### When does feedback help?

Across 60 three-atom worlds where actions find at most two atoms together, robust progress achieves 33 wins, 23 ties, and 4 losses against an exponent-optimal static rival at t = 2. This holds under both fixed-identity silence and selective withholding, winning all 12 three-atom conjunction worlds in each.

[Explore all 60 worlds](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/#worlds) · [Table 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=6) · [Per-world results](analyses/data/grid_worlds.csv)

### Record queries across owners

On partitioned SOCBED security logs queried with Qwen3-4B and Qwen3-8B, small-sample calibrated policies do not reliably beat static or greedy allocations on overlapping shards. Repartitioning conjunction tasks so every certificate spans at least two of three owners puts round-robin search ahead across all delivery conditions, even after uniform tie-breaking removes zero-completion stalls.

[Tables 3–4](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=8) · [Calibration and fallback](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=11) · [Paired intervals](analyses/data/paired_intervals.csv)

## Reproduce

[Download code and data](https://github.com/chengxi271-commits/fast-evidence-slow-certificates/archive/refs/heads/main.zip) · [Figure and table index](#figure-and-table-index) · [Full pipeline](reproduction/REPRODUCE.md)

**Start with the four-premise example.** Python 3.12 · standard library · from the repository root.

```bash
python reproduction/deadline.py --budget 2 --switch 1
```

```text
Four premises | no faults | t = 2 | switch = 1
Policy                P(done)   P(unfinished)   E[min(T,t)]     E[T]   Exponent
Joint search         86.4665%        0.135335        0.8647   1.0000        1.0
Fixed switch         64.4543%        0.355457        0.9971   1.8584        1.2
Robust progress      22.1277%        0.778723        1.8770   3.3333        1.2
```

**Replay four SOCBED certificates.** The replay checks record visibility, query predicates and the final certificate.

```bash
python reproduction/replay_samples.py
```

[Python calculation](reproduction/deadline.py) · [Certificate verifier](reproduction/discovery/verify.py) · [Four examples](reproduction/examples/replay.json)

<details>
<summary>Recompute all reported results on CPU from the archived trajectories</summary>

```bash
cd reproduction
python -m pip install -r requirements-figures.txt
python -m unittest discover -s tests
python verify_archive.py
python figures.py ../analyses/data computed/plots
```

The verification script supports `--part exact` and `--part records` separately. It uses local inputs and writes recomputed statistics under computed/. The example generator also regenerates results/exact_illustrations.json in the reproduction directory. It compares the scientific outputs with the original tables one directory above. Allow approximately 1 GB for expanded trajectories. Timings vary by computer.

</details>

<details>
<summary>Browse experiment files and regenerate model responses</summary>

| File in analyses/data | Contents |
| --- | --- |
| [grid_worlds.csv](analyses/data/grid_worlds.csv), [grid_summary.csv](analyses/data/grid_summary.csv) | Per-world outcomes and family means for both delivery rules at five budgets |
| [hybrid.csv](analyses/data/hybrid.csv), [crossing.csv](analyses/data/crossing.csv) | Exact four-premise example, both cost measures and the positive crossing |
| [hybrid_grid.csv](analyses/data/hybrid_grid.csv), [hybrid_grid_summary.csv](analyses/data/hybrid_grid_summary.csv) | Fixed-switch outcomes for each world and differences from the better pure policy in that world |
| [noise_replicates.csv](analyses/data/noise_replicates.csv), [noise_summary.csv](analyses/data/noise_summary.csv) | Paired perturbations and within-setting summaries |
| [blocker_bounds.csv](analyses/data/blocker_bounds.csv), [large_structured.csv](analyses/data/large_structured.csv), [lp_timing.csv](analyses/data/lp_timing.csv) | Local targets, global bounds and machine-dependent local timings |
| [calibration_support.csv](analyses/data/calibration_support.csv), [zero_diagnostics.csv](analyses/data/zero_diagnostics.csv), [baseline_reachability.csv](analyses/data/baseline_reachability.csv) | Calibration observations, zero objectives and reachable evidence states |
| [paired_intervals.csv](analyses/data/paired_intervals.csv), [owner_diagnostics.csv](analyses/data/owner_diagnostics.csv) | Baseline differences in percentage points, pointwise intervals and path diagnostics |
| [fallback_results.csv](analyses/data/fallback_results.csv), [fallback_cluster_counts.csv](analyses/data/fallback_cluster_counts.csv), [fallback_audit.json](analyses/data/fallback_audit.json) | Additional uniform control, source-run counts, calls and replays |

The two partitions share twelve positive test source runs. The additional uniform control reuses the matched positive episodes. Its counts are reported separately. The paired interval file records which contrasts were available in the original numerical summaries.

See [REPRODUCE.md](reproduction/REPRODUCE.md) for the detailed pipeline and optional model inference. Recomputing the record study also builds computed/fallback_job.zip. To regenerate only the additional control, unpack that job into a new directory on a compatible GPU system with the inference dependencies and access to the fixed model snapshots. Run `python fallback.py 4` and `python fallback.py 8` there. The original control trajectories stay under reproduction/analyses/gpu/. The source licences for SOCBED and EG-RAG accompany their respective files under reproduction/inputs/socbed/ and reproduction/evidence/baselines/eg-rag/.

</details>

<details>
<summary>Rebuild the interactive figures and check the repository PDFs</summary>

```bash
python reproduction/build_guide.py
python reproduction/check_guide.py
```

[Figure source](reproduction/build_guide.py) · [Interactive page](docs/index.html) · [Grid data](analyses/data/grid_summary.csv)

</details>

## Citation

[Download BibTeX](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/cite.bib) · [CITATION.cff](CITATION.cff)

```bibtex
@inproceedings{chen2027fast,
  author    = {Chen, Yixi},
  title     = {Fast Evidence, Slow Certificates: Feedback under Persistent Withholding},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems},
  series    = {AAMAS '27},
  year      = {2027},
  address   = {Hanoi, Vietnam},
  url       = {https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf}
}
```

## Figure and table index

Run the commands below from `reproduction/` after the verification command. The script paths and output names are relative to that directory. Main and supplementary items use separate numbering.

| Item | Source and command |
| --- | --- |
| [Main Figure 1](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=2) | Editable schematic in `figures/evidence_feedback.svg` and `figures/evidence_feedback.spec.json`. This is a diagram of the example. |
| [Main Figure 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=5) | `python scripts/plot_exact.py` evaluates the two analytical survival functions. See also `../analyses/data/crossing.csv`. |
| [Main Figure 3](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=7), [Table 3](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=8) | Command A below, using the two original-partition summaries. |
| [Main Table 1](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=6) | `python verify_archive.py --part exact` checks the deadline reversal in `../results/exact_illustrations.json` at budget 2. The fixed-switch row uses `../analyses/data/hybrid.csv`, switch 1 and budget 2, including restricted_mean. |
| [Main Table 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=6) | Same exact command, `grid_summary.csv`, budget 2, excluding the all-family aggregate. |
| [Main Table 4](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/paper.pdf#page=8) | Command B below, from the two controlled-partition summaries. |
| [Supplement Figure 1](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=6), [Figure 3](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=15) | `python figures.py ../analyses/data computed/plots` uses grid_summary.csv and paired_intervals.csv. |
| [Supplement Figure 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=13) | Command A, using the budget curves in the original-partition summaries. |
| [Supplement Table 1](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=5) | Exact command, `../results/exact_correlation_grid.json`, homogeneous rates, one fault, selective withholding, budget 2. |
| [Supplement Table 2](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=7), [Table 3](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=8) | Exact command, `hybrid.csv` and `noise_summary.csv`. |
| [Supplement Table 4](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=9) | Public predicate definitions in `scripts/prepare_socbed.py` and `results/tasks.jsonl`. |
| [Supplement Table 5](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=11), [Table 6](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=12) | `python verify_archive.py --part records` regenerates calibration_support.csv and fallback_results.csv. |
| [Supplement Tables 7 and 8](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=14) | Commands C and B, respectively. |
| [Supplement Table 9](https://chengxi271-commits.github.io/fast-evidence-slow-certificates/supplement.pdf#page=16) | Records command, `paired_intervals.csv` filtered to progress in the left column. |

### A · Completion, intervals and budget curves

    python scripts/plot_record_results.py --summaries computed/analysis_4b/summary.json computed/analysis_8b/summary.json --output computed/figures --stage test

### B · Controlled partition

    python scripts/cross_owner_tables.py --summaries computed/cross_owner_4b_reanalysis/summary.json computed/cross_owner_8b_reanalysis/summary.json --output computed/tables

### C · Restricted costs in the original partition

    python scripts/supplement_tables.py --summaries computed/analysis_4b/summary.json computed/analysis_8b/summary.json --output computed/tables/restricted_cost.tex

The generated TeX tables supply the values. Captions and placement are set in the paper sources. When floating-point ties give different worst-case owner or blocker identifiers, the verifier evaluates both scenarios and checks their survival and restricted cost against the extremal values.
