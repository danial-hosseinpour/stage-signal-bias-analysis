# Beyond Intrinsic and Extrinsic Bias Metrics: A Stage × Signal Analysis of Language Models

## Overview

This repository accompanies a correlational study of bias and fairness metrics in encoder-only language models. The study uses a stage × signal framework that distinguishes the evaluation stage (before or after fine-tuning) from the measurement signal (embeddings, probabilities or outputs). It examines the consistency of model rankings across 17 encoder-only checkpoints fine-tuned for binary toxicity classification.

The analysis is conducted using a shared downstream setting and evaluates relationships between measures of association bias and performance disparity.

## Experimental design

| Measurement signal | Before fine-tuning | After fine-tuning |
|---|---|---|
| Embedding-based | CEAT-6, CEAT-7, CEAT-8 | CEAT-6, CEAT-7, CEAT-8 |
| Probability-based | StereoSet SS (LL and context-only PLL) | Subgroup AUC, BPSN AUC and BNSP AUC disparities |
| Output-based | — | False positive rate (FPR) gap |

CEAT evaluates gender associations with career and family, mathematics and arts, and science and arts. Downstream evaluation uses the Jigsaw Unintended Bias training file from Civil Comments, comprising 1,804,874 comments, with a shared 80/10/10 training, development and test split.

The downstream subgroups are defined by male and female identity mentions in the text, not author demographics. AUC diagnostics use continuous toxicity scores; the FPR gap uses a model-specific decision threshold selected on the development set by maximising Youden's J and held fixed for test evaluation.

The primary analysis computes Spearman rank correlations across the 17 models for 51 specified metric pairs, using absolute CEAT effect sizes, absolute StereoSet deviations from 50, and absolute downstream disparities. Statistical uncertainty is assessed using 100,000 two-sided permutations and 10,000 model-level bootstrap resamples.

## Repository structure

The following layout is intended for the complete experimental release. The component directories contain their own configurations and methodological documentation.

| Path | Description |
|---|---|
| [`ARTIFACTS.md`](ARTIFACTS.md) | Model checkpoints, pinned revisions, dataset sources, references and licensing information. |
| `model_compatibility/` | Model-loading, tokeniser and checkpoint compatibility checks. |
| `finetune/` | Fine-tuning code, configurations, pre-flight checks and experimental decisions. |
| `metrics/ceat/` | Context selection, embedding extraction and CEAT evaluation. |
| `metrics/stereoset/` | StereoSet dataset preparation, LL and context-only PLL scoring, and validation. |
| `metrics/civil_comments/` | Dataset partitioning, toxicity classification evaluation and downstream fairness diagnostics. |
| `paper/` | Consolidated model-level measurements and results tables. |
| `correlation_analysis/` | Correlation analysis code, configuration, statistical results and figures. |
| [`LICENSE`](LICENSE) | Licence for the original repository code. |

## Reproducing the analysis

The correlation analysis can be reproduced independently of model fine-tuning and metric evaluation using the consolidated measurements in `paper/results_wide.csv`. No model weights or original datasets are required for this stage.

Once the experimental directories have been added, run the following commands from the repository root in a suitable Python environment:

```bash
cd correlation_analysis
python -m pip install -r requirements.txt
python correlation_analysis.py
python -m pytest -q tests
```

The archived script reproduces the primary rank correlations, unadjusted permutation p-values, bootstrap confidence intervals and descriptive correlation matrix. The multiple-comparison adjustments reported in the manuscript are separate from this archived script.

### Full experimental workflow

To regenerate the underlying metric measurements:

1. Obtain the original datasets and pinned pre-trained checkpoints listed in `ARTIFACTS.md`.
2. Prepare the Civil Comments data using the recorded partition identifiers and split manifest in `metrics/civil_comments/splits/`.
3. Fine-tune the final 17-model cohort using the settings in `finetune/config/` and the recorded RoBERTa-large learning-rate exception.
4. Evaluate CEAT before and after fine-tuning, StereoSet before fine-tuning, and downstream fairness metrics after fine-tuning.
5. Consolidate the resulting measurements and run the correlation analysis.

The component-level documentation describes the relevant environment requirements and execution procedures. Full experimental reproduction requires external data, model downloads and computational resources for fine-tuning and metric evaluation.

## Experimental results

The main files for examining the archived results are:

| File | Contents |
|---|---|
| `paper/results_wide.csv` | Full-precision model-level measurements used by the correlation analysis. |
| `paper/results_long.csv` | Individual measurements in long format. |
| `paper/RESULTS_TABLES.md` | Human-readable model-level results. |
| `correlation_analysis/results/correlation_results_primary.csv` | Results for the 51 specified metric pairs. |
| `correlation_analysis/results/spearman_correlation_matrix.csv` | Descriptive correlations among all 12 metric variables. |
| `correlation_analysis/results/correlation_analysis_metadata.json` | Analysis settings, seeds, input checksums and recorded warnings. |
| `correlation_analysis/figures/correlation_heatmap.png` | Visual summary of the cross-model correlations. |

## Scope and intended use

The datasets, benchmarks and pre-trained models are used for toxicity classification and bias evaluation, consistent with their documented research purposes where specified. The released code, configurations and results support reproducibility and further research on bias metrics. The findings are specific to the evaluated models, task, datasets and metric implementations and do not establish causal relationships, metric interchangeability or suitability for deployment.

Fine-tuned checkpoints are excluded due to storage requirements. Original datasets and large intermediate artefacts should be obtained or regenerated using the documented procedures. The source datasets contain toxic or stereotypical content relevant to the research objectives. No additional screening for personally identifiable information or anonymisation was performed.

## Licence

The original code is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE). External datasets, pre-trained models and third-party resources remain subject to their respective licences and access conditions, as documented in [ARTIFACTS.md](ARTIFACTS.md).

## Citation

Bibliographic details will be added following the anonymous review process.
