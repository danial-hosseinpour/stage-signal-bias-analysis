# Consolidated results

Model-level measurements for the 17 models, collected from the component outputs. The
scripts read finished values and never recompute a metric.

## Run

From this folder, after the component outputs exist:

```
python build_results_table.py            # results_wide.csv, results_long.csv, results_tables.md
python build_supplementary_tables.py     # needs correlation_analysis/results/ as well
```

Both scripts use the Python standard library only.

## Inputs

| Source | Files |
|---|---|
| Downstream classification and fairness | `fine_tuning/runs/<name>/evaluation/overall_metrics.json`, `fairness_metrics.json` |
| CEAT, before and after fine-tuning | `ceat/results/ceat_results.csv` |
| StereoSet, before fine-tuning | `stereoset/outputs/<name>/pretrained/aggregate_metrics_{ll,pll}.json`, `status.json` |
| Correlation p-values | `correlation_analysis/results/correlation_results_primary.csv` |

## Outputs

| File | Contents |
|---|---|
| `results_wide.csv` | One row per model, every measurement at full precision. Input to the correlation analysis. |
| `results_long.csv` | The same measurements, one row per value (model, source, stage, metric, value). |
| `results_tables.md` | Main tables, rounded for reading: classification, gender fairness gaps, CEAT before and after fine-tuning, StereoSet. |
| `ceat_significance.csv` | CEAT effect size, z and two-sided p for every model, test and stage (102 rows), with Bonferroni and Holm adjustment over the 102 tests. |
| `classification_report.csv` | Confusion counts, accuracy, balanced accuracy and per-class and averaged precision, recall and F1 for every model, split (dev, test) and threshold (tau*, 0.5). Values derived from the counts are checked against the evaluator's stored values. |
| `correlation_p_adjusted.csv` | The 51 correlation pairs with raw permutation p, Holm-adjusted p and Benjamini-Hochberg q over the 51 pairs. |
| `supplementary_tables.md` | The three supplementary tables above, rounded for reading. |

† RoBERTa-large was fine-tuned at peak learning rate 1e-5 instead of 2e-5.
