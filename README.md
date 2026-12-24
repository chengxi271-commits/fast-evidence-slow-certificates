# Fast Evidence, Slow Certificates
## Feedback under Persistent Withholding

- `supplement.pdf` contains the proofs, experimental procedures, tables and figures.
- `methods/` contains the experimental prompts and the fixed model settings.
- `results/` holds exact evaluations, calibration diagnostics and summaries for the original and controlled partitions. File names containing the words *two owner* denote the requirement for two of three owners.
- `analyses/data/` holds the additional evaluations and per-condition estimates.
- `reproduction/` contains the runner, verifier, observed trajectories, test suite, scripts, replay examples and third-party licences.

## Replay four certificates without installing dependencies

Run the following from the extracted archive, using Python 3.12.

    cd reproduction
    python replay_samples.py

Each example includes the owner and accepted record identifiers for each call. The replay checks record visibility, query predicates and the final certificate. Two examples come from independent discovery and two from the additional control.

## Recompute the reported results on CPU

From the same reproduction directory in a Python environment, run

    python -m pip install -r requirements-figures.txt
    python -m unittest discover -s tests
    python verify_archive.py
    python figures.py ../analyses/data computed/plots

The verification script supports `--part exact` and `--part records` separately. It uses local inputs and writes recomputed statistics under computed/. The example generator also regenerates results/exact_illustrations.json in the reproduction directory. It compares the scientific outputs with the original tables one directory above. Allow approximately 1 GB for expanded trajectories. Timings vary by computer.

## Locating evidence

| File in analyses/data | Contents |
| --- | --- |
| grid_worlds.csv, grid_summary.csv | Per-world outcomes and family means for both delivery rules at five budgets |
| hybrid.csv, crossing.csv | Exact four-premise example, both cost measures and the positive crossing |
| hybrid_grid.csv, hybrid_grid_summary.csv | Fixed-switch outcomes for each world and differences from the better pure policy in that world |
| noise_replicates.csv, noise_summary.csv | Paired perturbations and within-setting summaries |
| blocker_bounds.csv, large_structured.csv, lp_timing.csv | Local targets, global bounds and machine-dependent local timings |
| calibration_support.csv, zero_diagnostics.csv, baseline_reachability.csv | Calibration observations, zero objectives and reachable evidence states |
| paired_intervals.csv, owner_diagnostics.csv | Baseline differences in percentage points, pointwise intervals and path diagnostics |
| fallback_results.csv, fallback_cluster_counts.csv, fallback_audit.json | Additional uniform control, source-run counts, calls and replays |

The two partitions share twelve positive test source runs. The additional uniform control reuses the matched positive episodes. Its counts are reported separately. The paired interval file records which contrasts were available in the original numerical summaries.

## Regeneration and licensing

See [REPRODUCE.md](reproduction/REPRODUCE.md) for the detailed pipeline and optional model inference. Recomputing the record study also builds computed/fallback_job.zip. To regenerate only the additional control, unpack that job into a new directory on a compatible GPU system with the inference dependencies and access to the fixed model snapshots. Run `python fallback.py 4` and `python fallback.py 8` there. The original control trajectories stay under reproduction/analyses/gpu/. The source licences for SOCBED and EG-RAG accompany their respective files under reproduction/inputs/socbed/ and reproduction/evidence/baselines/eg-rag/.

## Index for figures and tables

Run commands below from `reproduction/` after the verification command. The script paths and output names are relative to that directory. Main and supplementary items use separate numbering.

| Item | Source and command |
| --- | --- |
| Main Figure 1 | Editable schematic in `figures/evidence_feedback.svg` and `figures/evidence_feedback.spec.json`. This is a diagram of the example. |
| Main Figure 2 | `python scripts/plot_exact.py` evaluates the two analytical survival functions. See also `../analyses/data/crossing.csv`. |
| Main Figure 3, Table 3 | Command A below, using the two original-partition summaries. |
| Main Table 1 | `python verify_archive.py --part exact` checks the deadline reversal in `../results/exact_illustrations.json` at budget 2. The fixed-switch row uses `../analyses/data/hybrid.csv`, switch 1 and budget 2, including restricted_mean. |
| Main Table 2 | Same exact command, `grid_summary.csv`, budget 2, excluding the all-family aggregate. |
| Main Table 4 | Command B below, from the two controlled-partition summaries. |
| Supplement Figure 1, Figure 3 | `python figures.py ../analyses/data computed/plots` uses grid_summary.csv and paired_intervals.csv. |
| Supplement Figure 2 | Command A, using the budget curves in the original-partition summaries. |
| Supplement Table 1 | Exact command, `../results/exact_correlation_grid.json`, homogeneous rates, one fault, selective withholding, budget 2. |
| Supplement Tables 2 and 3 | Exact command, `hybrid.csv` and `noise_summary.csv`. |
| Supplement Table 4 | Public predicate definitions in `scripts/prepare_socbed.py` and `results/tasks.jsonl`. |
| Supplement Tables 5 and 6 | `python verify_archive.py --part records` regenerates calibration_support.csv and fallback_results.csv. |
| Supplement Tables 7 and 8 | Commands C and B, respectively. |
| Supplement Table 9 | Records command, `paired_intervals.csv` filtered to progress in the left column. |

### A · Completion, intervals and budget curves

    python scripts/plot_record_results.py --summaries computed/analysis_4b/summary.json computed/analysis_8b/summary.json --output computed/figures --stage test

### B · Controlled partition

    python scripts/cross_owner_tables.py --summaries computed/cross_owner_4b_reanalysis/summary.json computed/cross_owner_8b_reanalysis/summary.json --output computed/tables

### C · Restricted costs in the original partition

    python scripts/supplement_tables.py --summaries computed/analysis_4b/summary.json computed/analysis_8b/summary.json --output computed/tables/restricted_cost.tex

The generated TeX tables supply the values. Captions and placement are set in the paper sources. When floating-point ties give different worst-case owner or blocker identifiers, the verifier evaluates both scenarios and checks their survival and restricted cost against the extremal values.
