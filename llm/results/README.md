# How much did the GRPO settings change the score?

[中文分析](README.zh-CN.md) · [Protocol](../README.md) · [All 12 runs](summary.md) · [Numeric records](records/) · [Training code at run time](https://github.com/jinxiu0705g/grpo_reproduce/tree/5676e67b16c4b406a2b9b0f9d31be20c6cdcd514/llm)

Qwen2.5-0.5B-Instruct started with **416 / 1,319 correct (31.54%)** and finished between **50.01% and 50.97%** across the four condition means. All runs used the same prompt and strict numeric `\boxed{}` verifier. The metric reflects both arithmetic and adherence to the answer format. The records cannot separate the two.

![Training reward over steps 10–150 and three test scores per condition](overview.png)

## Fixed endpoint

Greedy exact match on the complete GSM8K test split at step 150. Each column labeled by seed gives the same question order across conditions. The ± values are sample standard deviations across three seeds, in percentage points (pp). Gains and relative changes use unrounded scores.

| Run | Weighting | Upper bound | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Gain vs. start | Relative gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | Sequence | 1.20 | 49.58% | 50.57% | 51.02% | 50.39% ± 0.74 | +18.85 pp | +59.78% |
| high | Sequence | 1.28 | 50.27% | 49.43% | 50.34% | 50.01% ± 0.50 | +18.47 pp | +58.57% |
| token | Token | 1.20 | 50.34% | 50.42% | 52.16% | **50.97% ± 1.03** | +19.43 pp | +61.62% |
| high_token | Token | 1.28 | 48.45% | 50.49% | 52.01% | 50.32% ± 1.79 | +18.78 pp | +59.54% |

The best observed mean exceeds the sequence baseline by **0.58 pp**. The much larger +19.43 pp compares a trained model with the initial checkpoint. It cannot be credited to the change in weighting.

## What changes within a seed?

The four direct contrasts subtract two endpoints on the same 1,319 questions. The two average effects give equal weight to each level of the other factor within a seed. The interaction is the change in the clipping effect when switching from sequence to token weighting.

| Contrast in pp | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| 1.28 − 1.20, sequence | +0.68 | −1.14 | −0.68 | −0.38 ± 0.95 |
| 1.28 − 1.20, token | −1.90 | +0.08 | −0.15 | −0.66 ± 1.08 |
| Upper bound, average | −0.61 | −0.53 | −0.42 | **−0.52 ± 0.10** |
| Token − sequence, 1.20 | +0.76 | −0.15 | +1.14 | +0.58 ± 0.66 |
| Token − sequence, 1.28 | −1.82 | +1.06 | +1.67 | +0.30 ± 1.86 |
| Weighting, average | −0.53 | +0.45 | +1.40 | **+0.44 ± 0.97** |
| Interaction | −2.58 | +1.21 | +0.53 | −0.28 ± 2.02 |

**Wider clipping** reduced average accuracy in all three seeds after averaging over weighting. Within either weighting scheme, the sign varies. With three paired seeds, this gives a reason to keep 1.20 as a starting point here. It does not establish a general optimum.

**Token weighting** at 1.20 changed which questions the model solved. In seed 0 it gained 176 and lost 166 relative to sequence weighting. Seed 1 gained 156 and lost 158. Seed 2 gained 175 and lost 160. The net changes are +10, −2 and +15. The same questions recur across seeds. Treating the 3,957 evaluations as independent would overstate precision. [Question flips and contrasts](contrasts.csv)

## What moved during training?

![Dev accuracy, training reward, length, entropy, upper clipping and truncation](training.png)

The 256 development questions were drawn once from the training split and withheld from updates. Across all runs the development mean rose from 37.50% to 63.93% by step 25, reached 64.94% at step 125 and ended at 62.99%. Test measurements exist only at steps 0 and 150. We cannot infer the test score at step 125. Training uses stochastic decoding capped at 512 tokens. Evaluation uses greedy decoding capped at 1,024.

| Weighting and bound | Band / all visits | Long responses | Long derivative share | Upper clip, last 10 | Entropy, last 10 | Truncated, last 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence 1.20 | 0.154% | 63.61% | 67.63% | 0.414% | 0.469 | 9.30% |
| Sequence 1.28 | 0.163% | 63.79% | 66.60% | 0.250% | 0.547 | 11.47% |
| Token 1.20 | 0.156% | 63.62% | 76.51% | 0.397% | 0.443 | 7.81% |
| Token 1.28 | 0.164% | 63.35% | 75.12% | 0.239% | 0.571 | 7.10% |

- **Clipping exposure.** Positive-advantage ratios in (1.20, 1.28] account for about 0.15–0.16% of all valid token visits across both optimizer passes. The wider bound clips fewer tokens and ends with higher entropy in both comparisons. The band measures exposure on each trajectory. It does not measure a counterfactual on identical tokens.
- **Length weighting.** At 1.20, responses longer than 256 tokens account for almost the same fraction of completions. Their share of absolute policy-loss derivatives with respect to sampled log probabilities rises by **8.88 pp** under token weighting. This excludes KL, gradient clipping and the model Jacobian. It does not tell us how much each response changed the model weights.
- The first three diagnostic columns cover the full run and average ratios across seeds. The last three average steps 141–150. Entropy is in nats per token. [Derived measurements](conditions.csv)

## Stability check

![All 1,800 sampled KL and gradient norm observations on logarithmic scales](stability.png)

The median rollout-average sampled KL penalty was 0.06783. **11 of 1,800** values exceeded 1. The largest was **1,220.46** at `high_s0`, step 32. Its mean pre-clip gradient norm was 483,818.84. The next KL was 0.0542. All 11 excursions were followed by values below 0.14. No run or step was excluded. The threshold is a retrospective diagnostic.

The sampled penalty uses `exp(d) − 1 − d`, where `d = log p_ref − log p_current`. Individual low-probability tokens can have a large contribution. Only aggregates were saved, so the triggering tokens and the effect on final accuracy are unknown. Each optimizer step clipped the gradient norm at 1.0. The eight-update mean in the logs cannot recover the fraction of updates clipped. [Spike list](spikes.csv)

**Next check.** Repeat the 1.20 weighting contrast with more paired seeds. Log per-token penalty maxima and the fraction of updates clipped. Test an earlier stopping rule on a fresh development split before any further test comparison.

## Reproduce from the archive

The 12 runs took about 10 h 55 min in sequence on one A800 80 GB. All share the same starting test and dev correctness vectors. The archive includes numeric training metrics, evaluation correctness bits in dataset order, settings, version information and file hashes. It contains no prompts, model weights or generated text.

From the repository root, Python 3.11+ can check all completed-run digests, evaluation counts, paired starts, stored contrasts and derived CSV files using the standard library.

```bash
python -m llm.study
python -m llm.study --out runs/rebuilt
python -m pip install matplotlib==3.11.2 numpy==1.26.4
python -m llm.figures.gen_fig_study --out runs/rebuilt
python -m llm.plot --runs llm/results/records --seeds 0,1,2 --out runs/rebuilt
```

[Overview PDF](overview.pdf) · [Training PDF](training.pdf) · [Stability PDF](stability.pdf) · [Analysis code](../study.py) · [Figure code](../figures/gen_fig_study.py) · [Paired effects](effects.json)

For an exact source match, use [commit 5676e67](https://github.com/jinxiu0705g/grpo_reproduce/tree/5676e67b16c4b406a2b9b0f9d31be20c6cdcd514). The current trainer also checks for nonfinite gradients before an update and logs peak norms, peak sampled penalties and the fraction of updates clipped. These additions postdate the archived runs.
