"""Sanity check: weights pushed through sync_weights() change what vLLM generates."""
import os
os.environ["VLLM_USE_V1"] = "0"
import torch
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams
from llm.train import sync_weights

if torch.cuda.device_count() != 1:
    raise RuntimeError("Expose one GPU")
M = "models/Qwen2.5-0.5B-Instruct"
llm = LLM(model=M, dtype="bfloat16", gpu_memory_utilization=0.18, enable_prefix_caching=False,
          max_model_len=2048, generation_config="vllm")
sp = SamplingParams(temperature=0, max_tokens=8, logprobs=1)
q = "The capital of France is"
before = llm.generate([q], sp, use_tqdm=False)[0].outputs[0]
hf = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).cuda()
with torch.no_grad():
    hf.model.layers[10].mlp.down_proj.weight.mul_(-3.0)
sync_weights(llm, hf)
after = llm.generate([q], sp, use_tqdm=False)[0].outputs[0]
print("before:", repr(before.text), before.cumulative_logprob)
print("after: ", repr(after.text), after.cumulative_logprob)
with torch.no_grad():
    hf.model.layers[10].mlp.down_proj.weight.div_(-3.0)
sync_weights(llm, hf)
restored = llm.generate([q], sp, use_tqdm=False)[0].outputs[0]
print("restored:", repr(restored.text), restored.cumulative_logprob)
assert after.cumulative_logprob != before.cumulative_logprob
assert abs(restored.cumulative_logprob - before.cumulative_logprob) < 1e-3
print("SYNC OK")
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
