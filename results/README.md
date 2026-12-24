# Consolidated results

The scripts consolidate existing metric outputs. Run `python results/build_results_table.py` from the repository root with the Python standard library.

## Inputs

| Source | Files |
|---|---|
| Downstream classification and fairness | `fine_tuning/runs/<name>/evaluation/overall_metrics.json`, `fairness_metrics.json` |
| CEAT, before and after fine-tuning | `ceat/results/ceat_results.csv` |
| StereoSet, before fine-tuning | `stereoset/outputs/<name>/pretrained/aggregate_metrics_{ll,pll}.json`, `status.json` |

## Outputs

| File | Contents |
|---|---|
| `results_wide.csv` | One row per model, every measurement at full precision. Input to the correlation analysis. |
| `results_long.csv` | The same measurements, one row per value (model, source, stage, metric, value). |
| `results_tables.md` | Main tables, rounded for reading: classification, gender fairness gaps, CEAT before and after fine-tuning, StereoSet. |

See [additional analyses](../additional_analyses/) for adjusted p-values, CEAT significance tests, extended classification reports and the RoBERTa-large sensitivity analysis.
