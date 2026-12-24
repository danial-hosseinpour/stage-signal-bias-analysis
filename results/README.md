# Consolidated results

The scripts consolidate existing metric outputs. From the repository root, `python results/build_results_table.py` reads the published measurements and writes to `reproduction/results/`. To use a reproduced cohort and its CEAT measurements with the existing StereoSet scores, run

```bash
python results/build_results_table.py --runs-dir reproduction/runs --ceat-csv reproduction/ceat/ceat_results.csv --out-dir reproduction/results
```

Use the same runs directory as the cohort runner. Consolidation requires the primary `last` readout for all 17 models at both stages. If multiple configurations supply a model, stage and test, select a single configuration in a separate CEAT output pair.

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
