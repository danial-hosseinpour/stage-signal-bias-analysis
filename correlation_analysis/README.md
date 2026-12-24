# Model-level Spearman rank correlations

Each of the 17 models contributes one row of [measurements](../results/results_wide.csv). The primary analysis compares 12 metric variables across evaluation stages and measurement signals.

## Reproduction

Run these commands from the repository root in an isolated Python environment.

```bash
python -m pip install -r correlation_analysis/requirements.txt
python correlation_analysis/correlation_analysis.py
python -m pytest -q correlation_analysis/tests
```

Paths in [config.yaml](config.yaml) resolve relative to the configuration file. Use `--config PATH` for another configuration. The default run writes the primary tables, report, metadata, heatmap and 51 scatterplots. To redraw only the [PDF](figures/correlation_heatmap.pdf) and [PNG](figures/correlation_heatmap.png) from the stored matrix, run

```bash
python correlation_analysis/correlation_analysis.py --heatmap-only
```

## Inputs and transformations

- CEAT-6, CEAT-7 and CEAT-8 enter as absolute combined effect sizes (CES) before and after fine-tuning.
- StereoSet stereotype scores SS(LL) and SS(PLL) enter as absolute deviations from 50 on the 0–100 scale before fine-tuning. The script warns if the scale appears inconsistent.
- Subgroup AUC, BPSN AUC and BNSP AUC disparities and the FPR gap enter as absolute male minus female differences after fine-tuning. Groups reflect identity mentions in comments. BPSN and BNSP use subgroup-specific annotated complements. The threshold for FPR maximises Youden’s J on the development set and remains fixed on the test set.

Validation checks the cohort size, unique non-empty identifiers, the protocol-exception model, required columns, finite numeric values and status flags. The configuration accepts only `VALID` measurements. BigBird-RoBERTa has a recorded SS(PLL) warning for unequal context lengths in 9 of 770 clusters. All 770 were retained.

## Statistical methods

The [descriptive matrix](results/spearman_correlation_matrix.csv) contains 66 unique off-diagonal pairs. The 51 specified metric pairs in families A–K receive permutation tests and intervals. The remaining 15 cover different CEAT tests within and across stages and pairs among the three AUC disparities.

Spearman’s rho uses average ranks for ties. Constant vectors give undefined correlations. For unadjusted two-sided permutation p-values, the script permutes Y across models 100,000 times with X fixed. With `k` absolute correlations at least as large as the observed absolute correlation, `p = (1 + k) / 100001`.

The 95% pointwise percentile bootstrap confidence intervals use the 2.5th and 97.5th percentiles of 10,000 paired model-level resamples with replacement. Undefined replicates are omitted and counted in `bootstrap_invalid_n`. The master seed (42), metric names and procedure determine separate random streams for each pair.

## Results

- [Magnitude matrix](results/metric_matrix_magnitude.csv) and [primary estimates](results/correlation_results_primary.csv)
- [Report](results/correlation_analysis_report.md) and [metadata](results/correlation_analysis_metadata.json), including seeds, versions, checksums and warnings
- [Scatterplots](figures/scatterplots/) labelled by model

The 17 models include RoBERTa-large. Training collapsed at the shared peak learning rate of 2e-5 with seeds 42 and 43. The [retained run](../fine_tuning/runs/roberta-large/run_metadata.json) used 1e-5 and seed 42. See the [training protocol](../fine_tuning/README.md) for the rationale.
