# GRPO under a microscope

[![Tests](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml/badge.svg)](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml) · [简体中文](README.zh-CN.md) · [GPU protocol](llm/README.md) · [Apache 2.0](LICENSE)

**When does a wider clipping bound actually change the gradient?** Start with two completions, verify the derivative on CPU, then test whether the effect survives full-parameter training on Qwen2.5-0.5B-Instruct and GSM8K.

| Positive-advantage token with ratio 1.24 | Upper bound 1.20 | Upper bound 1.28 |
| --- | ---: | ---: |
| Gradient of loss with respect to log probability | 0 | −0.62 |

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v
python experiment.py --seed 7 --sweep
```

### What the CPU experiment establishes

[The first probe](experiment.py) has two single-token answers, advantages −1 and +1, no KL term, and a mean over answers. At 1.20 the positive answer is clipped. At 1.28 the loss derivative is −1.24 / 2. A second probe gives the positive completion three tokens and the negative one just one. Equal ratios produce loss 0 under sequence averaging and −0.5 under token averaging.

[The training loop](experiment.py) learns four two-bit targets. Each rollout is reused for four updates.

| Upper bound · seed 7 | Initial | Round 4 | Round 8 | Round 24 |
| --- | ---: | ---: | ---: | ---: |
| 1.20 | 0.2500 | 0.8017 | 0.9442 | 0.9866 |
| 1.28 | 0.2500 | 0.8203 | 0.9491 | 0.9876 |

Across ten paired seeds, the final probability difference (1.28 minus 1.20) was positive five times and negative five times, averaging −0.000245. The gradient effect is observable. This small task gives little evidence of a consistent final advantage. Sampling can vary across PyTorch versions.

### From gradient probes to a language model

[Run the single-GPU study](llm/README.md) · [Trainer](llm/train.py) · [Exact answer verifier](llm/reward.py) · [Paired analysis](llm/plot.py)

| Factor | Levels |
| --- | --- |
| Upper ratio limit | 1.20 and 1.28 |
| Loss aggregation | Equal response weights and equal token weights |
| Paired seeds | 0, 1, 2 |

The four conditions share the [same objective](objective.py). The study tracks the fraction of positive-advantage tokens in the interval where the bounds disagree, the loss weight of long completions, truncation and entropy. Held-out development curves and fixed start/end test accuracy are reported separately.

**Status** · The GPU protocol has passed a short integration run. Full paired results are pending. The table above is from the CPU experiment only.

### Scope and sources

The implementation uses group-normalized outcome rewards and the sampled KL penalty from [DeepSeekMath](https://arxiv.org/abs/2402.03300). The asymmetric clipping and token aggregation probes are inspired by [DAPO](https://arxiv.org/abs/2503.14476). There is no dynamic sampling or overlength reward shaping. The CI jobs exercise CPU math, records, scoring and queue behavior. They do not run GPU training.
