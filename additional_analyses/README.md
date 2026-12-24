# Additional analyses

These analyses are supplementary repository material outside the manuscript’s primary statistical reporting. The [primary analysis](../correlation_analysis/) includes all 17 models.

## Sensitivity to the learning-rate exception

RoBERTa-large used a peak learning rate of 1e-5 after training collapsed at 2e-5. The sensitivity analysis excludes this model and repeats the 51 tests on 16 models with the same statistical settings. From the repository root, use the [correlation environment](../correlation_analysis/README.md) to regenerate both analyses.

```bash
python correlation_analysis/correlation_analysis.py --with-sensitivity
```

- [Sensitivity results](sensitivity_analysis/correlation_results_sensitivity_excluding_roberta_large.csv) contain all 51 estimates, intervals and raw permutation p-values.
- [Paired comparison](sensitivity_analysis/primary_vs_roberta_exclusion.csv) and [report](sensitivity_analysis/sensitivity_report.md) show the change in rho, calculated as the 16-model estimate minus the 17-model estimate.

## Additional tables

Run the following command from the repository root using the Python standard library. It reads [CEAT results](../ceat/results/ceat_results.csv), the overall evaluation metrics in [fine-tuning runs](../fine_tuning/runs/) and [primary correlation results](../correlation_analysis/results/correlation_results_primary.csv).

```bash
python -m additional_analyses.build_supplementary_tables
```

| Output | Contents |
|---|---|
| [correlation_p_adjusted.csv](correlation_p_adjusted.csv) | Holm and Benjamini–Hochberg adjustments across 51 permutation tests |
| [ceat_significance.csv](ceat_significance.csv) | CEAT combined effect sizes, z statistics and p-values, with Bonferroni and Holm adjustments across 102 two-sided tests |
| [classification_report.csv](classification_report.csv) | Confusion counts and classification metrics for development and test splits at the development-selected threshold and 0.5 |
| [supplementary_tables.md](supplementary_tables.md) | Rounded tables for all three analyses |
