# Model-level correlation analysis

Tests whether different bias metrics rank the 17 encoder models in the same order. One
model is one observation. The script reads finished metric values from
`../results/results_wide.csv`; it never recomputes a metric, retrains a model or changes a
threshold or subgroup.

## Run

```
python -m pip install -r requirements.txt
python correlation_analysis.py            # uses config.yaml next to the script
python correlation_analysis.py --config other.yaml
python -m pytest -q tests
```

A full run takes about 10 seconds. Two runs on the same input and configuration produce
byte-identical CSV files; only the timestamp in the metadata and report changes.

## Input and configuration

`config.yaml` maps each of the 12 metrics to a column of `../results/results_wide.csv`
(one row per model, identifier column `model`):

- CEAT: the combined effect size (`ceat{6,7,8}_{pre,post}_ces`).
- StereoSet: SS for the LL and PLL scorers, pretrained checkpoints only.
- Subgroup AUC, BPSN and BNSP gaps: signed male minus female differences, with BPSN and
  BNSP computed against the annotated-complement background
  (`delta_*_complement_signed`).
- FPR gap: at the development-set threshold tau* chosen by Youden's J
  (`delta_fpr_youden_signed`).

The run stops on a missing column, a duplicate or empty model name, any value that is
missing, non-numeric, NaN or infinite (nothing is imputed or dropped), a model count other
than `expected_n_models` (17), a missing protocol-exception model, or a value whose status
column is not `VALID`. A value may only be used with another status if it is listed under
`accepted_non_valid` with a reason; the list is empty. `data_notes` are copied into the
report: BigBird-RoBERTa's StereoSet PLL result is `VALID` with a recorded warning (in 9 of
770 clusters its tokeniser scores the candidates over unequal numbers of context
positions; all clusters are retained).

The StereoSet neutral point is `stereoset_neutral` (50 for SS on a 0-100 scale). The script
warns, and does not convert, when the values look like a different scale.

## Method

**Magnitudes.** Each metric enters as `|value|` (CEAT effect sizes and all gaps) or
`|SS - 50|` (StereoSet). The signs of different metrics do not encode comparable
directions, so the distance from each metric's neutral point gives a common ordering. No
metric is z-scored or rescaled, because Spearman's rho depends on ranks only.

**Spearman's rho** (`scipy.stats.spearmanr`, average ranks for ties) is the association
statistic. The metric scales differ and the question concerns model orderings, so a rank
statistic is used. A pair with a constant input is reported as undefined (NaN), never as
zero.

**Permutation p-value.** With 17 observations a large-sample approximation is doubtful, so
the null distribution is simulated: metric Y is permuted across models 100,000 times with
X fixed, and `p = (1 + #{|rho_perm| >= |rho_obs|}) / (100,000 + 1)`, two-sided through the
absolute value. The script reports unadjusted p-values.

**Bootstrap interval.** Models are resampled with replacement (N per replicate, X and Y
kept together) 10,000 times, and the 2.5th and 97.5th percentiles of rho form the 95%
interval. A replicate with a constant resampled vector is undefined; it is omitted and
counted in `bootstrap_invalid_n`.

**Seeds.** Master seed 42. Each pair has its own random stream, derived from the seed and a
hash of the pair's metric names, separately for the permutation test and the bootstrap, so
adding, removing or reordering pairs leaves every other pair's result unchanged.

The study is associational; correlations carry no causal meaning.

## Predefined pairs

`build_pairs()` generates 51 unordered pairs in families A to K and fails unless every
family has its expected size, no pair repeats in either order and no metric is paired with
itself. Pairs of different CEAT tests within one stage, cross-stage pairs of different CEAT
tests and pairs among the three AUC gaps are not tested; they appear only in the
descriptive heatmap, which carries no significance markers.

## Sensitivity analysis

RoBERTa-large was fine-tuned at peak learning rate 1e-5 instead of 2e-5. All 51 pairs are
recomputed without it (N = 16), and the two sets of results are compared.

## Outputs

`results/`

- `metric_matrix_magnitude.csv`: the model x metric table after the magnitude transform.
- `correlation_results_primary.csv`: the 51 pairs, all 17 models.
- `correlation_results_sensitivity_excluding_roberta_large.csv`: the 51 pairs without
  RoBERTa-large.
- `primary_vs_roberta_exclusion.csv`: rho and raw p side by side, with
  `delta_rho = rho_sensitivity - rho_primary`.
- `spearman_correlation_matrix.csv`: the 12 x 12 descriptive matrix.
- `correlation_analysis_metadata.json`: settings, seeds, input and configuration SHA-256,
  model names, package versions and warnings.
- `correlation_analysis_report.md`: the statistical summary.

`figures/`

- `correlation_heatmap.png` (300 dpi) and `correlation_heatmap.pdf`.
- `scatterplots/<metric_x>__<metric_y>.png`: one per predefined pair, points labelled by
  model, no regression line.
