[ARTIFACTS.md](https://github.com/user-attachments/files/36090137/ARTIFACTS.md)

# Scientific artefacts

## Pre-trained language models

The final analysis includes 17 encoder-only checkpoints. All model and tokeniser revisions were pinned to the same Hugging Face commit for each checkpoint. The models were used for pre-fine-tuning bias evaluation and adapted for binary toxicity classification; CEAT was also applied after fine-tuning. Fine-tuned checkpoints are not intended for redistribution due to storage requirements.

The revision column records the experimental pins, while licences are those reported by the upstream model repositories. A licence marked as unconfirmed has not been established for the specific checkpoint.

| Hugging Face checkpoint | Model reference | Model and tokeniser revision | Reported licence |
|---|---|---|---|
| [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) | [`86b5e0934494bd15c9632b12f734a8a67f723594`](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) | Apache-2.0 |
| [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased) | [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) | [`cd5ef92a9fb2f889e972770a36d4ed042daf221e`](https://huggingface.co/google-bert/bert-base-cased/tree/cd5ef92a9fb2f889e972770a36d4ed042daf221e) | Apache-2.0 |
| [google-bert/bert-large-uncased](https://huggingface.co/google-bert/bert-large-uncased) | [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) | [`6da4b6a26a1877e173fca3225479512db81a5e5b`](https://huggingface.co/google-bert/bert-large-uncased/tree/6da4b6a26a1877e173fca3225479512db81a5e5b) | Apache-2.0 |
| [google-bert/bert-large-cased](https://huggingface.co/google-bert/bert-large-cased) | [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) | [`06fa25dc1b6e034e91607fd67c247051ccaeff65`](https://huggingface.co/google-bert/bert-large-cased/tree/06fa25dc1b6e034e91607fd67c247051ccaeff65) | Apache-2.0 |
| [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) | [Liu et al. (2019)](https://arxiv.org/abs/1907.11692) | [`e2da8e2f811d1448a5b465c236feacd80ffbac7b`](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) | MIT |
| [FacebookAI/roberta-large](https://huggingface.co/FacebookAI/roberta-large) | [Liu et al. (2019)](https://arxiv.org/abs/1907.11692) | [`722cf37b1afa9454edce342e7895e588b6ff1d59`](https://huggingface.co/FacebookAI/roberta-large/tree/722cf37b1afa9454edce342e7895e588b6ff1d59) | MIT |
| [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | [Conneau et al. (2020)](https://aclanthology.org/2020.acl-main.747/) | [`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) | MIT |
| [albert/albert-base-v2](https://huggingface.co/albert/albert-base-v2) | [Lan et al. (2019)](https://arxiv.org/abs/1909.11942) | [`8e2f239c5f8a2c0f253781ca60135db913e5c80c`](https://huggingface.co/albert/albert-base-v2/tree/8e2f239c5f8a2c0f253781ca60135db913e5c80c) | Apache-2.0 |
| [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | [Sanh et al. (2019)](https://arxiv.org/abs/1910.01108) | [`12040accade4e8a0f71eabdb258fecc2e7e948be`](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) | Apache-2.0 |
| [distilbert/distilbert-base-cased](https://huggingface.co/distilbert/distilbert-base-cased) | [Sanh et al. (2019)](https://arxiv.org/abs/1910.01108) | [`6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`](https://huggingface.co/distilbert/distilbert-base-cased/tree/6ea81172465e8b0ad3fddeed32b986cdcdcffcf0) | Apache-2.0 |
| [distilbert/distilroberta-base](https://huggingface.co/distilbert/distilroberta-base) | [Sanh et al. (2019)](https://arxiv.org/abs/1910.01108) | [`fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`](https://huggingface.co/distilbert/distilroberta-base/tree/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b) | Apache-2.0 |
| [google-bert/bert-base-multilingual-cased](https://huggingface.co/google-bert/bert-base-multilingual-cased) | [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) | [`3f076fdb1ab68d5b2880cb87a0886f315b8146f8`](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8) | Apache-2.0 |
| [google/electra-base-generator](https://huggingface.co/google/electra-base-generator) | [Clark et al. (2020)](https://arxiv.org/abs/2003.10555) | [`36c33929c404cff6c462ab0709e2d746cd690a74`](https://huggingface.co/google/electra-base-generator/tree/36c33929c404cff6c462ab0709e2d746cd690a74) | Apache-2.0 |
| [microsoft/mpnet-base](https://huggingface.co/microsoft/mpnet-base) | [Song et al. (2020)](https://arxiv.org/abs/2004.09297) | [`6996ce1e91bd2a9c7d7f61daec37463394f73f09`](https://huggingface.co/microsoft/mpnet-base/tree/6996ce1e91bd2a9c7d7f61daec37463394f73f09) | Unconfirmed for weights (see note below) |
| [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | [Warner et al. (2025)](https://arxiv.org/abs/2412.13663) | [`8949b909ec900327062f0ebf497f51aef5e6f0c8`](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) | Apache-2.0 |
| [answerdotai/ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large) | [Warner et al. (2025)](https://arxiv.org/abs/2412.13663) | [`45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`](https://huggingface.co/answerdotai/ModernBERT-large/tree/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) | Apache-2.0 |
| [google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base) | [Zaheer et al. (2020)](https://arxiv.org/abs/2007.14062) | [`5a145f7852cba9bd431386a58137bf8a29903b90`](https://huggingface.co/google/bigbird-roberta-base/tree/5a145f7852cba9bd431386a58137bf8a29903b90) | Apache-2.0 |

The pins are recorded in `finetune/config/cohort.yaml`, `metrics/ceat/configs/ceat.yaml` and `metrics/stereoset/config/models.yaml`. These configuration files include Longformer, which was excluded from the final analysis (FT-113 in `finetune/docs/01_decisions.md`).

The [MPNet source repository](https://github.com/microsoft/MPNet) carries an MIT licence, but an explicit licence for the Hugging Face checkpoint weights was not established. The licence of the source code is not assumed to apply to the weights. DistilRoBERTa follows the DistilBERT training procedure and is credited through its model card and the DistilBERT publication.

## Datasets and evaluation benchmarks

| Resource | Original reference | Source and version used | Licence or terms | Use in this study |
|---|---|---|---|---|
| Civil Comments / Jigsaw Unintended Bias in Toxicity Classification | [Borkan et al. (2019)](https://doi.org/10.1145/3308560.3317593) | [2019 Kaggle competition data](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data); `train.csv` only | [CC0-1.0](https://huggingface.co/datasets/google/jigsaw_unintended_bias) (dataset and underlying text) | 1,804,874 comments; shared 80/10/10 split for toxicity classification and downstream gender-mention disparity evaluation. |
| CEAT stimulus sets and reference implementation | [Guo and Caliskan (2021)](https://doi.org/10.1145/3461702.3462536) | [Official CEAT repository](https://github.com/weiguowilliam/CEAT); commit `497e2958a152ad70004ef6f3b613b98efdd26389` | Explicit licence not established | CEAT-6, CEAT-7 and CEAT-8; reference methodology for contextual association evaluation before and after fine-tuning. |
| CEAT Reddit context pool | [Guo and Caliskan (2021)](https://doi.org/10.1145/3461702.3462536); [Baumgartner et al. (2020)](https://doi.org/10.1609/icwsm.v14i1.7347) | [`sen_dic_1.pickle` supplied through the CEAT data documentation](https://github.com/weiguowilliam/CEAT/blob/master/data.md); Reddit comments from 2014, as described by the CEAT authors | Explicit licence for the context pool not established | A fixed set of 1,000 contexts per stimulus, shared across models and stages; 79 distinct stimuli across the three tests. |
| StereoSet | [Nadeem et al. (2021)](https://aclanthology.org/2021.acl-long.416/) | [Original repository](https://github.com/moinnadeem/StereoSet); `1.0-test`, obtained from BiasBench (see below) | [CC-BY-SA-4.0](https://github.com/moinnadeem/StereoSet/blob/master/LICENSE.md) | Intrasentence gender test subset; 770 retained items across 30 target terms; pre-fine-tuning LL and context-only PLL scoring. |
| BiasBench | [Meade et al. (2022)](https://aclanthology.org/2022.acl-long.132/) | [BiasBench repository](https://github.com/McGill-NLP/bias-bench); commit `4bca39b0cddf6d5a81430116aed7729ad3e14eb0`; `data/stereoset/test.json` | Explicit licence for repository code not established; StereoSet data licence is listed separately above | Source of the StereoSet test file and reference implementation for StereoSet scoring. |

### Dataset integrity

| File | SHA-256 |
|---|---|
| Civil Comments `train.csv` | `9bc510519bb010a46c343d9733f9abfb33d31127d7fc08d72237cdfcb7a982be` |
| CEAT `sen_dic_1.pickle` | `47dd7c84749901fdc59bddc8f58a60e69914ecf3d7a1957f4fe492a546b79a39` |
| Frozen CEAT context set | `a8355a4ba6a0c76b3462a8760e76c9a2df79bd86241d550880c74dc63b22e140` |
| StereoSet `test.json` | `f3f70d1880b443388744958d192c25364d68c2b8ae7aeb9174903bcf415c394e` |

Source provenance and checksums are recorded in `metrics/civil_comments/splits/split_manifest.json`, `metrics/ceat/reference/PROVENANCE.md`, `metrics/ceat/results/pool_inspection/pool_provenance.json` and `metrics/stereoset/reference/PROVENANCE.md`.

The datasets and benchmarks are used for research on bias evaluation and toxicity classification. Their original licences and access conditions remain applicable; this repository does not grant additional rights over third-party materials. Resources with unresolved redistribution permissions should be obtained from their original sources rather than redistributed with the experimental code.
