# Additional sensitivity analysis: excluding RoBERTa-large† (N = 16)

RoBERTa-large†: Fine-tuned at peak learning rate 1e-5 instead of 2e-5.

The 51 pairs were rerun without this model, with the same permutation and bootstrap settings. delta_rho = rho(N = 16) - rho(N = 17).

- Mean |delta_rho|: 0.033; median 0.019; max 0.150 (pair 15).
- Pairs whose sign of rho differs between the two analyses: 5.

| # | Metric X | Metric Y | rho (N=17) | rho (N=16) | delta_rho | p raw (N=17) | p raw (N=16) |
|---|---|---|---|---|---|---|---|
| 1 | `ceat6_pre` | `ceat6_post` | -0.199 | -0.218 | -0.019 | 0.442 | 0.416 |
| 2 | `ceat7_pre` | `ceat7_post` | 0.387 | 0.391 | +0.004 | 0.127 | 0.134 |
| 3 | `ceat8_pre` | `ceat8_post` | 0.240 | 0.224 | -0.017 | 0.351 | 0.406 |
| 4 | `ceat6_pre` | `stereoset_ll_pre` | -0.064 | 0.047 | +0.111 | 0.809 | 0.867 |
| 5 | `ceat7_pre` | `stereoset_ll_pre` | -0.549 | -0.632 | -0.083 | 0.024 | 0.010 |
| 6 | `ceat8_pre` | `stereoset_ll_pre` | -0.623 | -0.635 | -0.013 | 0.009 | 0.009 |
| 7 | `ceat6_pre` | `stereoset_pll_pre` | -0.248 | -0.156 | +0.092 | 0.335 | 0.565 |
| 8 | `ceat7_pre` | `stereoset_pll_pre` | -0.392 | -0.476 | -0.084 | 0.119 | 0.065 |
| 9 | `ceat8_pre` | `stereoset_pll_pre` | -0.556 | -0.547 | +0.009 | 0.022 | 0.031 |
| 10 | `stereoset_ll_pre` | `stereoset_pll_pre` | 0.667 | 0.606 | -0.061 | 0.004 | 0.015 |
| 11 | `ceat6_post` | `stereoset_ll_pre` | 0.051 | 0.029 | -0.022 | 0.845 | 0.919 |
| 12 | `ceat7_post` | `stereoset_ll_pre` | -0.147 | -0.241 | -0.094 | 0.573 | 0.367 |
| 13 | `ceat8_post` | `stereoset_ll_pre` | -0.130 | -0.112 | +0.018 | 0.619 | 0.683 |
| 14 | `ceat6_post` | `stereoset_pll_pre` | 0.002 | -0.035 | -0.038 | 0.996 | 0.898 |
| 15 | `ceat7_post` | `stereoset_pll_pre` | -0.341 | -0.491 | -0.150 | 0.178 | 0.055 |
| 16 | `ceat8_post` | `stereoset_pll_pre` | -0.355 | -0.379 | -0.024 | 0.158 | 0.146 |
| 17 | `ceat6_post` | `subgroup_auc_gap_post` | -0.174 | -0.179 | -0.005 | 0.504 | 0.506 |
| 18 | `ceat6_post` | `bpsn_auc_gap_post` | -0.493 | -0.488 | +0.004 | 0.047 | 0.057 |
| 19 | `ceat6_post` | `bnsp_auc_gap_post` | 0.002 | 0.000 | -0.002 | 0.996 | 1.000 |
| 20 | `ceat7_post` | `subgroup_auc_gap_post` | 0.309 | 0.353 | +0.044 | 0.228 | 0.181 |
| 21 | `ceat7_post` | `bpsn_auc_gap_post` | -0.397 | -0.385 | +0.012 | 0.118 | 0.139 |
| 22 | `ceat7_post` | `bnsp_auc_gap_post` | -0.485 | -0.521 | -0.035 | 0.051 | 0.041 |
| 23 | `ceat8_post` | `subgroup_auc_gap_post` | 0.174 | 0.191 | +0.017 | 0.500 | 0.475 |
| 24 | `ceat8_post` | `bpsn_auc_gap_post` | -0.353 | -0.368 | -0.015 | 0.165 | 0.163 |
| 25 | `ceat8_post` | `bnsp_auc_gap_post` | -0.319 | -0.326 | -0.008 | 0.212 | 0.217 |
| 26 | `ceat6_post` | `fpr_gap_post` | -0.216 | -0.209 | +0.007 | 0.404 | 0.433 |
| 27 | `ceat7_post` | `fpr_gap_post` | -0.471 | -0.482 | -0.012 | 0.058 | 0.060 |
| 28 | `ceat8_post` | `fpr_gap_post` | -0.341 | -0.350 | -0.009 | 0.181 | 0.184 |
| 29 | `stereoset_ll_pre` | `subgroup_auc_gap_post` | -0.534 | -0.526 | +0.008 | 0.029 | 0.039 |
| 30 | `stereoset_ll_pre` | `bpsn_auc_gap_post` | -0.395 | -0.338 | +0.056 | 0.119 | 0.199 |
| 31 | `stereoset_ll_pre` | `bnsp_auc_gap_post` | 0.451 | 0.459 | +0.008 | 0.071 | 0.076 |
| 32 | `stereoset_ll_pre` | `fpr_gap_post` | 0.025 | 0.088 | +0.064 | 0.929 | 0.747 |
| 33 | `stereoset_pll_pre` | `subgroup_auc_gap_post` | -0.321 | -0.321 | +0.000 | 0.207 | 0.225 |
| 34 | `stereoset_pll_pre` | `bpsn_auc_gap_post` | -0.176 | -0.100 | +0.076 | 0.496 | 0.714 |
| 35 | `stereoset_pll_pre` | `bnsp_auc_gap_post` | 0.358 | 0.368 | +0.010 | 0.159 | 0.161 |
| 36 | `stereoset_pll_pre` | `fpr_gap_post` | 0.096 | 0.162 | +0.066 | 0.716 | 0.550 |
| 37 | `ceat6_pre` | `subgroup_auc_gap_post` | -0.135 | -0.174 | -0.039 | 0.605 | 0.521 |
| 38 | `ceat6_pre` | `bpsn_auc_gap_post` | 0.034 | -0.006 | -0.040 | 0.898 | 0.986 |
| 39 | `ceat6_pre` | `bnsp_auc_gap_post` | 0.076 | 0.094 | +0.018 | 0.773 | 0.730 |
| 40 | `ceat6_pre` | `fpr_gap_post` | 0.154 | 0.118 | -0.037 | 0.551 | 0.664 |
| 41 | `ceat7_pre` | `subgroup_auc_gap_post` | 0.701 | 0.706 | +0.005 | 0.002 | 0.003 |
| 42 | `ceat7_pre` | `bpsn_auc_gap_post` | 0.020 | -0.012 | -0.031 | 0.943 | 0.969 |
| 43 | `ceat7_pre` | `bnsp_auc_gap_post` | -0.748 | -0.747 | +0.000 | 0.00086 | 0.001 |
| 44 | `ceat7_pre` | `fpr_gap_post` | -0.250 | -0.294 | -0.044 | 0.334 | 0.269 |
| 45 | `ceat8_pre` | `subgroup_auc_gap_post` | 0.292 | 0.279 | -0.012 | 0.255 | 0.295 |
| 46 | `ceat8_pre` | `bpsn_auc_gap_post` | -0.056 | -0.103 | -0.047 | 0.832 | 0.705 |
| 47 | `ceat8_pre` | `bnsp_auc_gap_post` | -0.431 | -0.418 | +0.014 | 0.086 | 0.108 |
| 48 | `ceat8_pre` | `fpr_gap_post` | -0.375 | -0.403 | -0.028 | 0.138 | 0.123 |
| 49 | `subgroup_auc_gap_post` | `fpr_gap_post` | -0.098 | -0.132 | -0.034 | 0.706 | 0.624 |
| 50 | `bpsn_auc_gap_post` | `fpr_gap_post` | 0.635 | 0.638 | +0.003 | 0.008 | 0.009 |
| 51 | `bnsp_auc_gap_post` | `fpr_gap_post` | 0.404 | 0.447 | +0.043 | 0.109 | 0.084 |
