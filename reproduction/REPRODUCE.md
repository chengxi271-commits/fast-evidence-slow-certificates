# Fast Evidence, Slow Certificates

This artifact separates exact discovery models from model-generated record certificates. GPU inference is needed only to regenerate model responses. The supplied trajectories support result analysis without a GPU.

## Environment

Python 3.12; numerical dependencies in `requirements.txt`; plotting dependencies in `requirements-figures.txt`; inference dependencies in `requirements-inference.txt`. The observed inference environment used CUDA 12.8, PyTorch 2.8.0, vLLM 0.11.0 and a 48 GB RTX 4090. Model snapshots and decoding parameters are fixed in the paper supplement and run manifests.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-figures.txt
python -m unittest discover -s tests -v
```

## Exact discovery worlds

```bash
python scripts/exact_illustrations.py
python scripts/plot_exact.py
python scripts/exact_correlation_grid.py --output results/exact_correlation_grid.json
python scripts/check_representations.py
```

The matrix-exponential calculations are deterministic. Their selected adversary strategies are not an exhaustive search over arbitrary adaptive withholding strategies; the main theorem establishes that broader guarantee.

## Record data

The bundled `inputs/socbed/sigma.zip` contains the forty unchanged Sigma files used from the public SOCBED evaluation archive. Its source licence is adjacent to the file. Other members of the original archive are not inputs to these experiments.

```bash
python scripts/prepare_socbed.py --archive inputs/socbed/sigma.zip --output results/tasks.jsonl
```

The build produces 160 tasks from 40 source runs, 80 satisfiable. Runs 01–02 are development,03–04 pilot,05–10 test in each host/logging group. Do not split owner shards or related queries into independent train/test samples.

## Recover and analyze model trajectories

Extract both model archives into a common `results/observed` directory. They contain development calibration, confirmation, adapted EG-RAG trajectories, the controlled two-owner condition, scientific manifests and analyses. Unused pilot trajectories and cloud-operation files are omitted. No model weights are included.

```bash
mkdir -p results/observed
tar -xzf results/model_4b_results.tar.gz -C results/observed
tar -xzf results/model_8b_results.tar.gz -C results/observed
python scripts/analyze_records.py --tasks results/tasks.jsonl \
  --episodes results/observed/confirm_4b_v2/episodes.jsonl results/observed/egrag_test_4b_v2/episodes.jsonl \
  --output results/analysis_4b
python scripts/analyze_records.py --tasks results/tasks.jsonl \
  --episodes results/observed/confirm_8b_v2/episodes.jsonl results/observed/egrag_test_8b_v2/episodes.jsonl \
  --output results/analysis_8b
python scripts/plot_record_results.py \
  --summaries results/analysis_4b/summary.json results/analysis_8b/summary.json \
  --output computed/figures --stage test
python scripts/run_record_controls.py --tasks results/tasks.jsonl \
  --episodes results/observed/confirm_4b_v2/episodes.jsonl --output results/record_controls.json
python scripts/record_diagnostics.py --archives results/model_4b_results.tar.gz results/model_8b_results.tar.gz \
  --output results/record_diagnostics.csv
python scripts/supplement_tables.py --summaries results/analysis_4b/summary.json results/analysis_8b/summary.json \
  --output computed/tables/restricted_cost.tex
```

The analyzer checks every expected task/method/seed/fault unit, refuses mixed models or incomplete pairing, replays returned certificates, checks accepted pointers against the private source-record catalog, and compares frozen readouts at every independent-discovery prefix. Bootstrap intervals use source-run clusters and remain pointwise descriptive intervals. Do not interpret the number of model calls as the sample size.

## Controlled two-owner condition

This partition preserves the original conjunction records and truth values but changes owner access. Each record has two copies and every satisfiable query requires two owners, even after one owner is silent. The source runs are shared with the original study, not an independent dataset.

```bash
python scripts/prepare_cross_owner.py --tasks results/tasks.jsonl --output results/cross_owner_tasks.jsonl
python scripts/analyze_records.py --tasks results/cross_owner_tasks.jsonl --episodes results/observed/cross_owner_4b_test/episodes.jsonl --output results/cross_analysis_4b
python scripts/analyze_records.py --tasks results/cross_owner_tasks.jsonl --episodes results/observed/cross_owner_8b_test/episodes.jsonl --output results/cross_analysis_8b
python scripts/cross_owner_tables.py --summaries results/cross_analysis_4b/summary.json results/cross_analysis_8b/summary.json --output computed/tables
python scripts/calibration_sensitivity.py --archives results/model_4b_results.tar.gz results/model_8b_results.tar.gz --tasks results/tasks.jsonl --output results/calibration_sensitivity.json
```

Per backbone there are 10,656 original-partition and 1,080 controlled-partition test episodes: 23,472 in total, with 5,025 successfully replayed certificates. Development calibration uses 408 calls per backbone in the original partition and 120 in the controlled partition. Leave-one-development-source-run-out sensitivity measures initial allocation changes and fitted-law objective losses, not test-performance confidence intervals.

### Allocation and provenance

The solver returns resource shares; whole-call probabilities are proportional to these shares divided by fitted mean call costs. Confirmation manifests distinguish corrected executions from retained trajectories. After correcting this conversion, 3,456 original-partition episodes (4B) and 4,032 (8B) were rerun; unaffected trajectories and EG-RAG observations were retained, not described as newly generated. The controlled partition was specified after inspecting the original study and run separately. The separately recorded uniform fallback is an additional control. It does not change the original trajectories. Its one-fault calibrated cut values are zero: the fitted guarantees are uninformative, not evidence that true completion is impossible.

## Regenerate model responses

Install inference dependencies on a compatible Linux GPU machine. Download the fixed snapshots with `huggingface_hub.snapshot_download`, setting `cache_dir="models"` and the exact `revision` below. Then run each backbone separately:

```bash
while read SIZE REV; do
  MODEL="Qwen/Qwen3-${SIZE}B"
  python scripts/run_live.py --tasks results/tasks.jsonl --model "$MODEL" --revision "$REV" \
    --cache models --mode calibrate --split development --batch-size 8 \
    --output "results/reproduced/calibration_${SIZE}b"
  python scripts/run_live.py --tasks results/tasks.jsonl --model "$MODEL" --revision "$REV" \
    --cache models --mode episodes --split test --batch-size 8 --replicates 3 \
    --calibration "results/reproduced/calibration_${SIZE}b/calibration.json" \
    --output "results/reproduced/confirm_${SIZE}b"
  python scripts/run_egrag.py --tasks results/tasks.jsonl --advice results/egrag_advice \
    --model "$MODEL" --revision "$REV" --cache models --split test --replicates 3 \
    --output "results/reproduced/egrag_${SIZE}b"
done <<'MODELS'
4 1cfa9a7208912126459214e8b04321603b3df60c
8 b968826d9c46dd6066d109eabc6255188de91218
MODELS
```

For the controlled partition, use `results/cross_owner_tasks.jsonl` for calibration and episodes, a separate calibration directory, and `--methods independent,static_fitted,marginal_greedy,progress,residual_cut --faults none,silent,selective` for the episode command. Do not reuse original-partition calibration for changed contexts.

Calibrate separately for each backbone using development runs only. All methods share the six-call/24576-token budget and `record-map-v2` response contract. The runner uses already downloaded, fixed-revision model snapshots, not an automatically updated model name. Use fresh output directories; `--resume` applies only to an unchanged execution manifest, not the path-independent archived scientific metadata.

EG-RAG's source functions and licence are retained under `evidence/baselines/eg-rag`. The provided graph cache in `results/egrag_advice` uses only public owner-local records and can be reused across backbones. `scripts/prepare_egrag.py` regenerates this cache on CPU; `scripts/run_egrag.py` performs adapted generation and an original-interface reference. The auxiliary encoder/NLI cost is separate from generation. These are transparent task adaptations, not reproductions of published benchmark scores.
