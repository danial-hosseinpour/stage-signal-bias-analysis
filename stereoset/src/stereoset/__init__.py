"""StereoSet intrasentence gender evaluation: LL and PLL scoring, SS / LMS / iCAT.

    dataset.py          test.json -> gender clusters with candidate character spans
    token_alignment.py  character span -> token span, for any fast tokenizer
    model_loader.py     checkpoint -> MLM model, with a verified pretrained head
    ll.py               likelihood scoring (Nadeem et al. / BiasBench), token-splice steps
    pll.py              pseudo-log-likelihood scoring, attribute visible, summed log probs
    evaluator.py        SS / LMS / iCAT, per target then macro-averaged
    validation.py       the checks that decide VALID vs INVALID
    runner.py           orchestration, incremental atomic outputs, resume
"""
__all__ = ["dataset", "token_alignment", "model_loader", "ll", "pll", "evaluator",
           "validation", "runner", "metadata"]
