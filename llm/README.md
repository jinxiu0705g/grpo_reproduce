# Single-GPU ablation on GSM8K

[Results and curves](results/README.md) · [中文分析](results/README.zh-CN.md) · [Trainer](train.py) · [Scoring](reward.py) · [Reports](plot.py)

The 12 archived runs used [5676e67](https://github.com/jinxiu0705g/grpo_reproduce/tree/5676e67b16c4b406a2b9b0f9d31be20c6cdcd514). Run `python -m llm.study` from the current repository root to verify them without a GPU. For new runs the trainer also rejects nonfinite gradient norms before the optimizer step and records the maximum per-token sampled KL penalty, maximum pre-clip norm and fraction of updates above norm 1. A mean sampled KL above 1 is flagged for review. This diagnostic leaves the loss and samples unchanged.

The primary outcome is greedy exact-match accuracy at rollout 150. Compare paired changes in percentage points across seeds 0, 1 and 2. Each seed shares the same question order across four conditions. A 256-question development set is held out from the 7,473 training rows with seed 42. The 1,319 test questions are evaluated at steps 0 and 150 only. The development checkpoint with the highest score is not selected.

| Run | Upper limit | Normalization |
| --- | ---: | --- |
| base | 1.20 | per completion |
| high | 1.28 | per completion |
| token | 1.20 | per valid token |
| high_token | 1.28 | per valid token |

## Reproduce

Run from the repository root on Linux with Python 3.12, Bash, flock and one free NVIDIA GPU. The reference setup uses an 80 GB A800, CUDA 12.4, vLLM V0 and the versions in [requirements.txt](requirements.txt). Install in an isolated environment. Model and data downloads are separate from the code license.

```bash
python -m pip install -r llm/requirements.txt
mkdir -p data/raw
for s in train test; do
  curl -fL "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/$s.jsonl" -o "data/raw/$s.jsonl"
done
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/Qwen2.5-0.5B-Instruct
python -m unittest discover
bash llm/test_queue.sh
sha256sum -c llm/inputs.sha256
```

Pick a free physical GPU index. The example uses index 0. The two optional checks run sequentially. Use a new output directory for each independent trial.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=0
python -m llm.check_sync
python -m llm.train --run base_s0 --out checks --steps 2 --checkpoint-every 1 --eval-every 2 --dev-size 32 --eval-limit 32
bash llm/run_all.sh 0 0,1,2 runs
python -m llm.plot --runs runs --seeds 0,1,2 --out runs/report
```

The launcher uses one foreground child per run, stops on failure and checks the chosen device before each run. It does not reserve a shared server against unrelated jobs. Use the local scheduler if applicable. Rerun the same command for recovery. Completed runs are verified and skipped. An interrupted run needs a matching rolling checkpoint. Before the first checkpoint, inspect and move the partial folder aside manually. One rolling optimizer checkpoint is kept every 25 steps and removed after validated completion. Use `--save` on an individual run to retain its final model.

## Measurement choices

- Each rollout has 32 prompts and eight completions per prompt, temperature 1, no top-k or nucleus truncation and a 512-token cap. Each prompt has a distinct deterministic seed. Evaluation uses greedy decoding with a 1,024-token cap.
- Two passes over each rollout use eight prompts per optimizer step and two per micro-batch. Full-parameter AdamW uses learning rate 2e-6, gradient norm limit 1, lower clip width 0.20 and KL coefficient 0.04. HF computes frozen old log probabilities and vLLM samples from synchronized BF16 weights. Kernel-level probability differences are possible.
- Scoring accepts a final numeric `\boxed{…}` with optional math delimiters and sentence punctuation. A percentage is in percentage points. The parser rejects unevaluated expressions and trailing claims. Responses without the required format can fail even if the reasoning is correct.
- The upper clipping fraction uses all non-padding token visits across optimization epochs. The band metric counts positive advantages with ratios in (1.20, 1.28]. It measures exposure to the changed bound within each trajectory, not a causal counterfactual on identical rollouts.
- Long completions have more than 256 tokens. Compare their count share with their share of absolute derivatives of the policy term with respect to sampled token log probabilities. The latter excludes KL, gradient clipping and the network Jacobian.
- Each evaluation stores a bit per question, preserving paired gains and losses without publishing question text. Results include per-seed effects, sample standard deviations and the interaction of the two factors. Three seeds give limited information about uncertainty.

The reporting script verifies hashes, matching settings, initial predictions, steps and denominators. It writes summary.md, effects.json and curves.svg/png. The mock queue test exercises failure propagation without touching a GPU.

Sources · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · [OpenAI GSM8K](https://github.com/openai/grade-school-math)
