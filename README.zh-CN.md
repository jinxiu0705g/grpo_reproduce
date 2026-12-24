# GRPO under a microscope

[![Tests](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml/badge.svg)](https://github.com/jinxiu0705g/grpo_reproduce/actions/workflows/tests.yml) · [English](README.md) · [单卡实验方案](llm/README.md) · [Apache 2.0](LICENSE)

**放宽 GRPO 裁剪上界，能让模型多答对几道数学题吗？** 在 Qwen2.5-0.5B-Instruct 和 GSM8K 的 12 次训练中，上界从 1.20 放宽到 1.28 后，测试准确率平均下降 **0.52 个百分点**。对两种聚合方式取平均，三个种子的变化方向一致。

[![四种配置的训练奖励曲线与三个种子的测试集成绩](llm/results/overview.png)](llm/results/README.zh-CN.md)

## 真实模型实验

单张 A800 上依次跑完四种配置，每种三个配对种子。初始模型按严格数值格式答对 416 / 1,319 题（31.54%）。下表是第 150 步在相同测试题上的贪心解码准确率，± 后为跨种子的样本标准差，单位为百分点。

| 聚合方式 | 上界 1.20 | 上界 1.28 | 放宽上界后的变化 |
| --- | ---: | ---: | ---: |
| 按回答平均 | 50.39% ± 0.74 | 50.01% ± 0.50 | −0.38 个百分点 |
| 按 token 平均 | **50.97% ± 1.03** | 50.32% ± 1.79 | −0.66 个百分点 |

上界 1.20 时，改用 token 平均后，三个种子分别净多答对 10 题、少答对 2 题、多答对 15 题。平均提升 **0.58 个百分点**，方向随种子变化。训练前后总分的变化也可能包含答案格式遵循度的提高。

[完整中文分析](llm/results/README.zh-CN.md) · [六项训练曲线](llm/results/training.png) · [11 个采样 KL 尖峰](llm/results/stability.png) · [逐次结果](llm/results/summary.md) · [单卡训练](llm/README.md)

在仓库根目录复核数值和重绘曲线。第一条命令只需 Python 3.11 或更高版本。

```bash
python -m llm.study
python -m pip install matplotlib==3.11.2 numpy==1.26.4
python -m llm.figures.gen_fig_study --out runs/rebuilt
```

## CPU 梯度实验

[目标函数](objective.py) · [实验入口](experiment.py) · [目标函数测试](test_objective.py)

在 Python 3.11 虚拟环境中运行下方的小型实验，唯一直接依赖是 PyTorch。

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python experiment.py --seed 7 --sweep
```

## 两个能手算的对照

**1. 什么时候梯度会被截断？** 同一问题有两个单 token 回答，奖励为 0 和 1，标准化后优势为 −1 和 +1。关闭 KL，保持正优势回答的新旧策略概率比为 1.24，只改变上限。

| 上限 | 正优势回答的损失对新对数概率的导数 |
| ---: | ---: |
| 1.20 | 0 |
| 1.28 | −0.62 |

上限为 1.20 时，正优势项已进入平台区。上限为 1.28 时，导数为 −1.24 / 2。分母 2 来自两个回答的平均。负优势对应的下界行为见测试。

**2. 谁获得更多权重？** 令负优势回答长 1 个 token，正优势回答长 3 个，所有概率比为 1，当前策略等于参考策略。先按每个回答求均值再平均，损失为 0。把四个有效 token 一起平均，损失变为 (1 − 3) / 4 = −0.5。这里比较的是加权方式，不能据此比较策略优劣。

## 微型训练

四个问题分别对应 00、01、10、11。每个位置用独立的二分类分布，两位都正确才给奖励 1。每个问题采样 12 个回答，每轮冻结旧策略并更新 4 次，训练 24 轮。两组都用按回答平均、固定均匀参考策略、β = 0.04、下界 0.8，唯一差异是上界。

指标为策略给正确两位答案分配的精确概率，在四个训练问题上平均。种子 7 的一次运行如下。

| 上限 | 初始 | 第 4 轮 | 第 8 轮 | 第 24 轮 |
| ---: | ---: | ---: | ---: | ---: |
| 1.20 | 0.2500 | 0.8017 | 0.9442 | 0.9866 |
| 1.28 | 0.2500 | 0.8203 | 0.9491 | 0.9876 |

**换种子后还成立吗？** `--sweep` 配对运行种子 0 到 9，按「上界 1.28 减去上界 1.20」计算末轮差值。5 次为正，5 次为负，平均 −0.000245。这个任务展示了局部梯度的变化，未显示稳定的末轮优势。不同 PyTorch 版本的随机采样结果可能不同。

## 实现与出处

- `new / old / ref / mask` 的形状是 `[问题数, 每题回答数, token 数]`，奖励为前两维。逐问题归一化，常数奖励组策略项梯度为零。旧策略、参考策略与奖励均停止梯度。
- 先屏蔽 padding 再求指数，拒绝全空回答。按 [DeepSeekMath，式 4](https://arxiv.org/html/2402.03300v3) 取 `d = log π_ref − log π_new`，KL 样本项为 `expm1(d) − d`。
- 非对称裁剪与 token 级聚合参考 [DAPO](https://arxiv.org/abs/2503.14476)，两个机制可独立设置。CPU 微型训练只改变裁剪上限，GSM8K 实验交叉比较两个因素。两者均未加入动态采样或超长奖励塑形。
