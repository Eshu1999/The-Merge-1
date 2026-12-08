# The-Merge-1

An 8B open-weight merged language model created locally on Windows using **KinetixisMM** by blending `Qwen/Qwen3-8B` and `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` with a **50/50 linear weight average** and **zero post-merge fine-tuning**.

- **Model Weights (Hugging Face):** [10arjan/The-Merge-1](https://huggingface.co/10arjan/The-Merge-1)
- **Merging Tool:** [KinetixisMM](https://kinetixis.com) (by [Kinetixis](https://kinetixis.com))

---

## How `The-Merge-1` Was Created with KinetixisMM

Rather than writing YAML configurations by hand or renting cloud GPUs to hold multiple checkpoints in memory at once, `The-Merge-1` was built locally on a 64-bit Windows machine using **KinetixisMM**:

1. **Layer-by-layer CPU streaming:** KinetixisMM streams weights sequentially on the CPU, keeping RAM usage manageable on 8B checkpoints without modifying the original source files.
2. **Merge configuration:** Applied a **50/50 linear average** (`Average`) across matching tensors of `Qwen/Qwen3-8B` and `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, with no supervised fine-tuning (SFT) or reinforcement learning afterward.
3. **Tokenizer & template setup:** Copied the tokenizer, config, and chat template from `Qwen/Qwen3-8B` so its native chat formatting and thinking mode work out of the box, exporting the merged weights in `float16`.

---

## Evaluation Results

All benchmarks below were run in a Kaggle notebook in `float16` under identical decoding settings (`10arjan/The-Merge-1`, labeled `10arjan/qwen3-r1-merge` in the chart footers, vs. `Qwen/Qwen3-8B` and `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`).

> **Caveat:** These are single-run, small-sample evaluations rather than full leaderboard sweeps. Small differences can fall within sampling noise, and reasoning models are sensitive to maximum token limits.

### Overview (All Benchmarks)

![All Evaluation Results](0_all_results.png)[cite: 6]

### Maths (GSM8K)

Evaluated on the first 100 test questions (0-shot, greedy decoding, max 4,096 tokens):

- **Merged model (`The-Merge-1`):** **98%** (98/100 finished within budget)
- **Qwen3-8B:** **91%** (88/100 finished within budget)
- **DeepSeek-R1-0528-Qwen3-8B:** **70%** (70/100 finished; hit the 4,096-token limit on 30 questions)[cite: 8]

![Maths Evaluation Results](1_maths.png)[cite: 8]

### Coding (EvalPlus)

Evaluated using EvalPlus `pass@1` in thinking mode (vLLM 0.9.2 on 2x T4 GPUs, temperature `0.6`, up to 12,288 tokens):

| Benchmark | `Qwen3-8B` (thinking) | `DeepSeek-R1-Qwen3-8B` | Merged model |
| :--- | :---: | :---: | :---: |
| **HumanEval** | 93.9% | 90.9% | **95.1%** |
| **HumanEval+** | 87.8% | 87.2% | **90.9%** |
| **MBPP** | **91.3%** | 82.8% | 90.5% |
| **MBPP+** | 77.0% | 71.2% | **78.0%** |[cite: 5]

![Coding Evaluation Results](2_coding.png)[cite: 5]

### Reasoning (BBH)

Evaluated on `leaderboard_bbh` (3-shot, ~50 questions per task, `acc_norm` without thinking/chat template):

- **Qwen3-8B:** **58.4%**
- **Merged model (`The-Merge-1`):** **57.9%**
- **DeepSeek-R1-0528-Qwen3-8B:** **35.8%**[cite: 7]

![Reasoning Evaluation Results](3_reasoning.png)[cite: 7]

---

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "10arjan/The-Merge-1"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)

messages = [
    {"role": "user", "content": "Solve 17 * 24 step by step."},
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)

inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.6,
        top_p=0.95,
        do_sample=True,
    )

response = outputs[0][inputs.input_ids.shape[1]:]
print(tokenizer.decode(response, skip_special_tokens=True))