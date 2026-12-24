# GRPO under a microscope

[![Tests](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml/badge.svg)](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml) · [简体中文](README.zh-CN.md) · [GPU protocol](llm/README.md) · [Apache 2.0](LICENSE)

**Does a wider GRPO clipping bound help on GSM8K?** Across 12 full-parameter runs of Qwen2.5-0.5B-Instruct, raising the upper bound from 1.20 to 1.28 lowered test accuracy by **0.52 percentage points** on average. Each seed showed a decrease after averaging over the two weighting schemes.

[![GRPO training reward and three final GSM8K test scores per condition](llm/results/overview.png)](llm/results/README.md)

### Single-GPU results

One A800, 150 rollout steps per run, three paired seeds and 1,319 test questions. The initial model answered **416 correctly (31.54%)** under the same strict numeric-box scoring rule. Scores below are greedy accuracy at the fixed final step, with sample SD across seeds in percentage points.

| Weighting | Upper 1.20 | Upper 1.28 | Effect of raising the bound |
| --- | ---: | ---: | ---: |
| Per completion | 50.39% ± 0.74 | 50.01% ± 0.50 | −0.38 pp |
| Per token | **50.97% ± 1.03** | 50.32% ± 1.79 | −0.66 pp |

At 1.20, token weighting gained 10, lost 2 and gained 15 correct answers across the three seeds relative to completion weighting. The mean gain was **+0.58 pp**. The direction varied across seeds. Improved answer formatting may also account for some of the gain over the initial model.

[Read the full analysis](llm/results/README.md) · [Training curves](llm/results/training.png) · [11 sampled KL spikes](llm/results/stability.png) · [Per-run table](llm/results/summary.md) · [Train on one GPU](llm/README.md)

Verify the archived metrics and rebuild the figures from the repository root. The first command needs only Python 3.11+.

```bash
python -m llm.study
python -m pip install matplotlib==3.11.2 numpy==1.26.4
python -m llm.figures.gen_fig_study --out runs/rebuilt
```

### A gradient you can check by hand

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

The CPU probes and [language-model trainer](llm/train.py) share the [same objective](objective.py). On GSM8K, positive-advantage ratios in (1.20, 1.28] covered only 0.15–0.16% of all valid token visits. The [diagnostic table](llm/results/conditions.csv) shows where weighting and clipping differed.

### Scope and sources

The implementation uses group-normalized outcome rewards and the sampled KL penalty from [DeepSeekMath](https://arxiv.org/abs/2402.03300). The asymmetric clipping and token aggregation probes are inspired by [DAPO](https://arxiv.org/abs/2503.14476). There is no dynamic sampling or overlength reward shaping. The CI jobs exercise CPU math, records, scoring and queue behavior. They do not run GPU training.
