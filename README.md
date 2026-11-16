# Learning output dependencies versus enforcing domain constraints: offloading-footwear prescription (code)

Anonymised code for the PAKDD 2027 submission. The clinical data cannot be shared, because the records are confidential patient data. The code runs on any CSV with the same coded columns. Only the 65 coded input fields are used; free-text fields are never read.

## Which code produces which result in the paper

| Paper | Code | Results |
|---|---|---|
| Tables 2–4, Fig. 2, all clinical numbers in Sect. 6.1–6.3 | `src/mdc_experiments.py` (`run`, `analyse`), `src/make_tables.py`, `src/fig_dependence.py`, `src/baselines.py` | `results/clinical_infold/` |
| Public MDC datasets (Sect. 6.4) | `src/bench2.py`, `src/bench2_analysis.py`, `kaggle/tfm_extras.py` (TabPFN) | `results/table_benchmarks9*.csv`, `results/table_benchmarks_tfm.csv` |
| Fig. 1 (strategy diagram) | drawn in the manuscript (TikZ) | – |

All other scripts below belong to the earlier version of the analysis. In that version, rare input levels were merged before cross-validation. They are kept for transparency, and the paper's clinical results do not depend on them.

## Main pipeline: `src/mdc_experiments.py`
- `run` covers the whole clinical design: S1–S6 for logistic regression (LR), gradient-boosted trees (GBT), random forest (RF), TabPFN v2 (TFM) and a multilayer perceptron (MLP).
- **In-fold preprocessing:** all data-dependent preprocessing is fitted inside each training fold. This means removing constant and duplicate inputs, and pooling categorical levels with fewer than 10 training records.
- **Analyses included:**
  - Rule ablation: S1, S3 and S4, each with and without the compatibility rules.
  - Error propagation: the chain with recorded vs predicted earlier decisions.
  - Learning curve: S1 vs S3 at 25–100% of each training fold.
  - Dependence decomposition: teacher-forced gain, with oracle-parent and deployed shares.
  - Powerset diagnostics: domain EM by how often the true combination occurred in training; mapping threshold 1, 3 or 5; regularised S5.
  - Targeted sensitivity analyses: multi-output RF with leaf size 5; regularised stacking.
  - Per-fold timings.
- **Checkpoints:** every (learner, repeat, fold) is saved as soon as it finishes, so an interrupted run resumes.
- `analyse` writes all tables, plus an overview in `SUMMARY.md`, to `<out>/tables/`. The released copy is `results/clinical_infold/`.

```bash
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners LR,GBT,RF
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners TFM          # GPU
python src/mdc_experiments.py run --data <coded_data.csv> --folds <folds.csv> --out results_run --learners MLP --no-lc --no-sens
python src/mdc_experiments.py analyse --data <coded_data.csv> --out results_run
python src/make_tables.py results_run/tables          # LaTeX tables
python src/fig_dependence.py results_run/tables fig_dependence.pdf
python src/baselines.py <coded_data.csv> <folds.csv>  # most-frequent-class and 1-NN references
```

The folds file has one column per repeat (`rep1`–`rep3`, values 0–4) in the row order of the analysed records. Without it, the folds are recreated by iterative stratification with seeds 101/202/303, which reproduces the same folds. The MLP was run without the learning curve and sensitivity analyses. TabPFN needs a one-time licence acceptance with Prior Labs (environment variable `TABPFN_TOKEN`).

Versions: LR, GBT and RF ran with Python 3.13 and scikit-learn 1.9 on CPU. TFM and the MLP ran with Python 3.13, scikit-learn 1.6.1, PyTorch 2.11 and tabpfn 10.0 (TabPFN v2 weights) on GPU. Times in Table 4 are therefore comparable only within an algorithm.

## Earlier analysis (pre-CV input merging; superseded for the clinical results)
These scripts read the data from the `PAKDD_DATA=<csv>` environment variable. `PREPROCESSING.md` documents the earlier merging of rare input levels.
- `src/common.py`: data loading, label handling, input preprocessing, iterative stratification, encoders, strategies S1–S5, coherent decoding, and chain inference (greedy, beam, Monte Carlo).
- `src/run_repeat.py <rep> <seed> <out>`: one repeat (5 folds) for LR, GBT and RF. `src/run_level.py <rep> <out>` completes the learner-by-strategy design on CPU.
- `src/run_mlp.py <rep> <out>`, `kaggle/run_kaggle.py`, `kaggle/level_kaggle.py`, `kaggle/tfm_ecoc.py`, `src/convert_level.py`: the MLP, TabPFN and LightGBM runs (GPU).
- `src/nontrivial.py`: the less predictable decisions (separate seed 999).
- `src/stats.py`, `src/gen_table3.py`, `src/analysis_extra.py`, `src/supplementary_checks.py`, `src/inference_checks.py`, `src/dependence_equivalence.py`: measures, statistical comparisons, intervals, dependence gains and inference checks of the earlier version.
- `src/run_sensitivity.py`, `src/sensitivity_analysis.py`, `kaggle/tfm_sensitivity.py`: reverse-order chain, BR with merged constraint groups, regularised RF and GBT.
- `src/benchmarks.py`: the first three-dataset benchmark, superseded by `src/bench2.py`.
- `src/figures.py`: figures of the earlier version.

Versions of the earlier runs: Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9. Kaggle runs used scikit-learn 1.6.1, PyTorch 2.11, tabpfn 9.1–9.2 (TabPFN v2 weights) and LightGBM 4.6 (see `results/run_info_kaggle*.csv`).

## Seeds
- Folds: 101, 202, 303 (repeats 1–3).
- Less predictable decisions: 999.
- Learners: `random_state` 0.
- Ensemble orders and the stacking inner cross-validation: derived from the fold seed.

## Results
`results/` holds only aggregated tables; there are no record-level data or predictions.
