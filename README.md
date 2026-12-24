# Beyond Intrinsic and Extrinsic Bias Metrics: A Stage × Signal Analysis of Language Models

## Overview

This repository contains the code, experimental configurations and results for a study of bias and fairness metrics across 17 encoder-only language models fine-tuned for toxicity classification. The analysis compares embedding-based, probability-based and output-based metrics across evaluation stages.

## Experimental design

| Measurement signal | Before fine-tuning | After fine-tuning |
|---|---|---|
| Embedding-based | CEAT-6, CEAT-7, CEAT-8 | CEAT-6, CEAT-7, CEAT-8 |
| Probability-based | StereoSet SS(LL), SS(PLL) | Subgroup AUC, BPSN AUC and BNSP AUC disparities |
| Output-based | — | False positive rate (FPR) gap |

CEAT and StereoSet measure association bias. Downstream performance disparities compare comments mentioning male and female identities. The study makes no inference about authors’ identities. BPSN and BNSP use each subgroup’s annotated complement. The FPR gap uses the threshold that maximises Youden’s J on the development set, held fixed for test evaluation.

## Repository structure

| Path | Contents |
|---|---|
| [ARTIFACTS.md](ARTIFACTS.md) and [DATA.md](DATA.md) | Checkpoint revisions, dataset sources, licences, partitions and data handling |
| [model_compatibility/](model_compatibility/) | Model-loading, tokeniser and checkpoint checks |
| [fine_tuning/](fine_tuning/) | Training configurations, logs and evaluation outputs |
| [ceat/](ceat/) | Context selection, embedding extraction and CEAT evaluation |
| [stereoset/](stereoset/) | StereoSet LL and context-only PLL scoring and validation |
| [downstream_metrics/](downstream_metrics/) | Civil Comments partitions, classification and performance disparities |
| [results/](results/) | Consolidated measurements |
| [correlation_analysis/](correlation_analysis/) | Statistical methods, configuration, tests and figures |

## Reproducing the analysis

### Correlations from existing measurements

Use an isolated Python environment with [the pinned packages](correlation_analysis/requirements.txt). The input is [results_wide.csv](results/results_wide.csv). This step requires neither model weights nor the original datasets.

Run the following commands from the repository root:

```bash
python -m pip install -r correlation_analysis/requirements.txt
python correlation_analysis/correlation_analysis.py
python -m pytest -q correlation_analysis/tests
```

The script computes Spearman's rank correlations, unadjusted two-sided permutation p-values and 95% pointwise percentile bootstrap confidence intervals for the 51 specified metric pairs. It also generates the descriptive correlation matrix.

The [analysis configuration](correlation_analysis/config.yaml) specifies 100,000 permutations, 10,000 model-level bootstrap resamples and seed 42. See [correlation analysis](correlation_analysis/README.md) for the magnitude transformations and figure commands.

### Full experimental workflow

Reproducing the full experiment requires the original datasets, pre-trained checkpoints and sufficient computational resources for fine-tuning and metric evaluation.

1. Obtain the [datasets and pinned checkpoints](ARTIFACTS.md). Follow the component instructions for package and hardware requirements.
2. Prepare Civil Comments with the [frozen 80/10/10 partitions](downstream_metrics/splits/) and [verify the split](downstream_metrics/README.md).
3. [Fine-tune the 17 models](fine_tuning/README.md) using the [cohort configuration](fine_tuning/config/cohort.yaml). RoBERTa-large used a peak learning rate of 1e-5 after training collapsed at 2e-5.
4. Evaluate [CEAT](ceat/README.md) at both stages, [StereoSet](stereoset/README.md) before fine-tuning and [downstream metrics](downstream_metrics/README.md) after fine-tuning.
5. [Consolidate the reproduced measurements](results/README.md) in `reproduction/results/`. For correlations on those measurements, copy `correlation_analysis/config.yaml` to `reproduction/config.yaml`, set its `input.path` to `results/results_wide.csv` and run `python correlation_analysis/correlation_analysis.py --config reproduction/config.yaml`.

## Experimental results

| File | Contents |
|---|---|
| [results_wide.csv](results/results_wide.csv) | Full-precision model-level input |
| [results_long.csv](results/results_long.csv) | Individual measurements |
| [results_tables.md](results/results_tables.md) | Model-level tables |
| [metric_matrix_magnitude.csv](correlation_analysis/results/metric_matrix_magnitude.csv) | Transformed measurements for 17 models and 12 metrics |
| [correlation_results_primary.csv](correlation_analysis/results/correlation_results_primary.csv) | All 51 specified pairs |
| [spearman_correlation_matrix.csv](correlation_analysis/results/spearman_correlation_matrix.csv) | All 66 unique pairs, including 15 descriptive-only pairs |
| [Report](correlation_analysis/results/correlation_analysis_report.md) and [metadata](correlation_analysis/results/correlation_analysis_metadata.json) | Statistical settings, results, checksums and warnings |
| [Heatmap PDF](correlation_analysis/figures/correlation_heatmap.pdf) and [PNG](correlation_analysis/figures/correlation_heatmap.png) | Descriptive 12 × 12 matrix |

This distribution covers the manuscript’s 17-model analysis and retains the underlying experimental measurements. The complete research version, including analyses outside the manuscript, is preserved in the local research archive dated 24 December 2026 (Git revision `519fe4fea5bff71808f05ba8591552abed9a0846`).

## Data and model availability

Fine-tuned checkpoints and intermediate embeddings are excluded due to storage requirements. [ARTIFACTS.md](ARTIFACTS.md) lists the original datasets and pre-trained checkpoints. The source datasets contain potentially offensive and stereotypical content. No additional screening for personally identifiable information or anonymisation was performed. See [DATA.md](DATA.md) for data handling and access.

## Licence

The [Apache-2.0 licence](LICENSE) covers the original code, configurations and numerical results. Third-party resources retain their respective licences and access conditions.
