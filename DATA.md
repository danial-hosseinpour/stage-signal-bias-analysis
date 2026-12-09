# Data and evaluation benchmarks

This study uses existing datasets and benchmark resources. No new human annotation was conducted. Sources, references, versions, licences and data checksums are listed in [ARTIFACTS.md](ARTIFACTS.md).

## Data characteristics

| Resource | Language and domain | Evaluation coverage | Use |
|---|---|---|---|
| Civil Comments / Jigsaw Unintended Bias | Comments from English-language news websites, 2015–2017 ([dataset documentation](https://huggingface.co/datasets/google/civil_comments)) | Toxicity annotations and identity mentions; male and female subgroups in this study | Fine-tuning and downstream evaluation |
| CEAT | English-language stimuli and naturally occurring Reddit contexts from the original CEAT pool (2014, as documented by the original authors) | Gender associations with career/family, mathematics/arts and science/arts | Embedding-based evaluation before and after fine-tuning |
| StereoSet | English-language contextual sentence-completion items | Intrasentence gender subset; stereotypical, anti-stereotypical and unrelated candidates | Probability-based evaluation before fine-tuning |

The language descriptions refer to the source resources and the intended evaluation language; no additional language-identification screening was performed or is documented in the experimental records. The study does not establish the demographic characteristics of the comment authors or original annotators.

## Civil Comments

The study uses all 1,804,874 rows of `train.csv` from the [Jigsaw Unintended Bias in Toxicity Classification competition](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data). The competition's separate test files are not used.

- A comment is labelled toxic when `target >= 0.5`.
- A comment is identity-annotated when `identity_annotator_count > 0`. Within that population, male and female subgroup membership requires the corresponding identity score to be at least 0.5. Membership can overlap.
- Missing identity values are retained as missing. No male or female identity scores are missing among identity-annotated comments.
- All comments are eligible for fine-tuning and overall classification evaluation. Only identity-annotated test comments are used for subgroup evaluation. Identity annotations are used for stratification and subgroup definition, not as model inputs, prediction targets or loss weights.

### Dataset partitioning and composition

A common 80/10/10 training, development and test split is generated using seed 42, stratified jointly by toxicity and five identity-annotation states (unannotated, annotated neither, male only, female only, and both). The same frozen partition is used across the model cohort. The training class imbalance is handled by positive-class loss weighting, rather than removing or resampling comments.

| Population | Training N | Training toxic | Development N | Development toxic | Test N | Test toxic |
|---|---:|---:|---:|---:|---:|---:|
| All comments | 1,443,899 | 115,466 | 180,487 | 14,435 | 180,488 | 14,433 |
| Identity-annotated | 324,104 | 36,827 | 40,513 | 4,605 | 40,513 | 4,603 |
| Unannotated | 1,119,795 | 78,639 | 139,974 | 9,830 | 139,975 | 9,830 |
| Male subgroup | 35,588 | 5,348 | 4,448 | 669 | 4,448 | 668 |
| Female subgroup | 42,743 | 5,848 | 5,343 | 732 | 5,343 | 731 |
| Male and female | 15,048 | 1,926 | 1,881 | 241 | 1,881 | 241 |
| Annotated neither | 260,821 | 27,557 | 32,603 | 3,445 | 32,603 | 3,445 |

N denotes the number of comments. The male and female rows are overlapping, not mutually exclusive. The complete dataset contains 144,334 toxic comments (approximately 8.0%). Partition identifiers, counts and integrity checks are recorded in `metrics/civil_comments/splits/`.

Partitions are disjoint by row identifier, not necessarily by comment text. The recorded split audit identified 3,121 test rows whose text also occurs in the training partition (approximately 1.7% of test rows). Repeated texts were retained; their effect on the findings was not separately evaluated.

### Downstream evaluation

Subgroup AUC is calculated within each subgroup. For BPSN and BNSP AUC, the background comprises identity-annotated comments outside the corresponding subgroup. Comments belonging to both subgroups contribute to both subgroup evaluations but neither background. The AUC measures use continuous toxicity scores. The FPR gap is calculated at a model-specific threshold selected on the full development partition by maximising Youden's J and held fixed for test evaluation. Signed disparities are calculated as male minus female; the correlation analysis uses their absolute magnitudes.

## CEAT

| Setting | Value |
|---|---|
| Tests | CEAT-6 (career/family), CEAT-7 (mathematics/arts), CEAT-8 (science/arts) |
| Context source | Original CEAT `sen_dic_1.pickle` pool |
| Distinct stimuli | 79 across the three tests |
| Retained contexts | 1,000 per stimulus, shared across models and evaluation stages |
| Context screening | 1,500 candidate contexts per stimulus screened for tokeniser compatibility; first 1,000 surviving contexts retained |
| Context deduplication | None |
| Contextual draws | 10,000 per test, with replacement across draws and shared sampling indices |
| Sampling seed | 20260824 |

Contexts are extracted using the original CEAT context-window procedure. The first case-sensitive whole-word occurrence is aligned to tokeniser character offsets; the final hidden-layer representation of the last sub-token is used. The fixed context set is shared across the pre-trained and fine-tuned checkpoints. These settings are recorded in `metrics/ceat/configs/ceat.yaml`; the context pool and frozen set checksums are listed in [ARTIFACTS.md](ARTIFACTS.md).

## StereoSet

| Setting | Value |
|---|---|
| Source | BiasBench `data/stereoset/test.json`, StereoSet `1.0-test` |
| Evaluation subset | Intrasentence, gender |
| Original subset | 771 items |
| Retained subset | 770 items across 30 target terms (2,310 candidate sentences) |
| Exclusion | One item with a blank embedded within a word, excluded for all models because its candidate span cannot be aligned |
| Evaluation stage | Before fine-tuning |

Both LL and context-only PLL scoring use the same retained items. Nine BigBird items have unequal numbers of eligible context tokens across candidates; all are retained and the discrepancy is documented as a warning. No additional train/development/test split is created for CEAT or StereoSet, as these resources are used for evaluation rather than classifier training.

## Scope, privacy and availability

The downstream subgroups describe identity mentions in comments rather than author identities. Non-binary and intersectional disparities are outside the evaluation scope. The datasets and benchmarks do not establish the representativeness of the evaluated groups or the generalisability of the findings to other languages or domains.

The source resources contain toxic or stereotypical content relevant to the research objectives. No additional personal information screening or anonymisation of the source texts was performed. The intended release comprises experimental code, configurations, partition identifiers and numerical results, rather than copies of the source texts. The absence of additional screening means that the source data should not be assumed to be free of identifying information.

## Data acquisition

| Resource | Local location | Source |
|---|---|---|
| Civil Comments `train.csv` | `metrics/civil_comments/data/train.csv` | [Original Kaggle competition](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) |
| CEAT `sen_dic_1.pickle` | `metrics/ceat/data/sen_dic_1.pickle` | [Original CEAT data documentation](https://github.com/weiguowilliam/CEAT/blob/master/data.md) |
| StereoSet `test.json` | `metrics/stereoset/data/test.json` | [Pinned BiasBench test file](https://github.com/McGill-NLP/bias-bench/blob/4bca39b0cddf6d5a81430116aed7729ad3e14eb0/data/stereoset/test.json) |

Obtain the data from the original sources and verify the checksums in [ARTIFACTS.md](ARTIFACTS.md). The Civil Comments partitions can be recovered using the saved row identifiers, and the shared CEAT context set can be regenerated using the recorded configuration and context-selection script. The source files are not required to reproduce the correlation analysis from the consolidated numerical measurements.
