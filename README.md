# Single-output versus multi-output prediction of offloading-footwear prescriptions (code)

Anonymised code for the PAKDD 2027 submission. The clinical data cannot be shared, because the records are confidential patient data. The code runs on any CSV with the same coded columns (`PAKDD_DATA=<csv>`).

## Pipeline
- `src/common.py`: data loading, label handling, input preprocessing (see PREPROCESSING.md), iterative stratification, encoders, strategies S1–S5, coherent decoding, chain inference (greedy, beam, Monte Carlo).
- `src/run_repeat.py <rep> <seed> <out>`: one repeat (5 folds) for LR, GBT and RF: all strategies, inner-CV dependence gains, ensemble members, learning curve, S5 ceiling.
- `src/run_level.py <rep> <out>`: completes the learner-by-strategy design on CPU (GBT S4; RF S2–S5), with the same folds, ensemble orders and stacking splits as the main run.
- `src/run_mlp.py <rep> <out>`: multi-task MLP (S1/S6). `kaggle/run_kaggle.py` holds the PyTorch MLP, TabPFN and LightGBM runs used in the paper (GPU).
- `kaggle/level_kaggle.py`: TabPFN S4–S5 (output codes via `kaggle/tfm_ecoc.py` when a powerset has more than ten classes) and PyTorch MLP S2–S5; `src/convert_level.py` merges its CSVs.
- `kaggle/tfm_extras.py`: TabPFN teacher-forced chain probabilities, and TabPFN on the public benchmarks (`results/table_benchmarks_tfm.csv`).
- `src/nontrivial.py`: defines the non-trivial decisions (separate seed 999).
- `src/stats.py <out>`: main measures, comparisons (McNemar, Holm, corrected t-test, bootstrap), dependence gains, learning curve.
- `src/gen_table3.py <out>`: the learner-by-strategy results table.
- `src/analysis_extra.py <out>`: corrected-t intervals, domain exact-match tests, majority/k-NN references, decoded accuracy, learning-curve tests.
- `src/supplementary_checks.py`: share of the dependence gain recovered by renormalising onto coherent classes.
- `src/inference_checks.py <main_out> <out>`: beam-width sweep, calibrated GBT, joint-mode voting for the ensemble.
- `src/benchmarks.py <out.csv> <file.mat> ...`: replication on public MDC benchmarks (Edm, Jura, Song; from the multi-dimensional classification dataset collection used by Jia & Zhang).
- `src/bench2.py <out> <learners> <file.mat> ...`: S1–S5 and the dependence diagnostic on the nine public MDC benchmarks (Edm, Flare1, Oes97, Jura, Enb, Song, WQanimals, WQplants, BeLaE); `src/bench2_analysis.py` aggregates them (`results/table_benchmarks9*.csv`).
- `src/dependence_equivalence.py`: dependence gain on test folds with oracle-parent and deployed renormalisation; 90% corrected intervals, minimum detectable differences and H1 (`results/table_equivalence.csv`, `results/dependence_equivalence.json`).
- `src/run_sensitivity.py`, `src/sensitivity_analysis.py`: reverse-order chain, BR with merged constraint groups, regularised RF/GBT (`results/table_sensitivity.csv`).
- `src/figures.py`: Figs. 2–5. `kaggle/tfm_sensitivity.py`: TabPFN parts of these analyses.

Seeds: folds 101/202/303 (repeats 1–3), 999 (non-trivial definition); learners use random_state 0.

## Versions
Main runs: Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9. Kaggle runs: scikit-learn 1.6.1, PyTorch 2.11, tabpfn 9.1–9.2 (TabPFN v2 weights), LightGBM 4.6 (see results/run_info_kaggle*.csv).

## Results
`results/` holds the aggregated tables reported in the paper; there are no record-level data.

# Update: in-fold rerun, rule ablation and diagnostics

This update adds the analyses of the revised paper. It does not replace the benchmark code or results already in the repository.

## New files
- `src/mdc_experiments.py`
  - `run`: reruns the clinical design (S1–S6 for LR, GBT, RF, TabPFN v2 and MLP). All data-dependent preprocessing is fitted inside each training fold: removal of constant and duplicate inputs, and pooling of categorical levels with fewer than 10 training records.
  - Adds the rule ablation (S1, S3 and S4 with and without the compatibility rules), the error-propagation diagnostics (chain with recorded vs predicted earlier decisions), the learning curve (25–100% of each training fold), the dependence decomposition (teacher-forced gain, oracle-parent and deployed shares), the powerset diagnostics (domain EM by training frequency of the true combination; mapping threshold 1/3/5; regularised S5), the targeted sensitivity analyses (multi-output RF with leaf size 5, regularised stacking) and per-fold timings.
  - `analyse`: writes all tables to `results/clinical_infold/`.
- `src/make_tables.py`: LaTeX versions of the main, ablation and error/cost tables.
- `src/fig_dependence.py`: the dependence figure.
- `src/baselines.py`: most-frequent-class and 1-NN references.
- `results/clinical_infold/`: aggregate results only (`SUMMARY.md` gives an overview). There are no record-level data or predictions.

## Usage
```bash
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners LR,GBT,RF
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners TFM          # GPU
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners MLP --no-lc --no-sens
python src/mdc_experiments.py analyse --data <coded_data.csv> --out results_run
```
The folds file has one column per repeat (`rep1`–`rep3`, values 0–4) in the row order of the data. Without it, the folds are recreated by iterative stratification with seeds 101/202/303. Only the 65 coded input fields are used, and free-text fields are dropped on loading. Every (learner, repeat, fold) is saved as soon as it finishes, so interrupted runs resume.

## Versions
- LR, GBT, RF: Python 3.13, scikit-learn 1.9, on CPU.
- TabPFN and MLP: Python 3.13, scikit-learn 1.6.1, PyTorch 2.11, tabpfn 10.0 with TabPFN v2 weights, on GPU.

