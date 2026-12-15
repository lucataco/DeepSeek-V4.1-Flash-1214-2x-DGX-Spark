# Results

Measured 2026-12-15 on two ASUS Ascent GX10 nodes (NVIDIA GB10, 128 GB unified memory each, DGX OS 7.6.0, kernel
7.0.0-1027-nvidia, driver 580.196.07) joined by one ConnectX-7 cable (two RoCE rails, MTU 9000).

| Component | Version |
|---|---|
| Recipe | [MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks) @ `c7f2b85`, plus [`patches/`](../patches/) |
| Engine | TensorFold's native Zig engine, [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold) `deepseek-v41-zig` @ `fbbc971` (inputs' tools @ `5940208`, kernel kit @ `abe07c7`), image `tensorfold-dsv41:exl3-tp2-8a98ae503d85` on `nvcr.io/nvidia/pytorch:26.07-py3` |
| Weights | [`lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`](https://huggingface.co/lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) @ `9aef1ff6` (EXL3 mul1, 2.9 bpw, 196 GiB; [how it was made](../docs/CONVERSION.md)) |
| Engram tables | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `1589ebaa`, shards 47 and 48, unquantized |
| Chat template | The recipe's `model/chat_template.jinja` (see [Correctness](#correctness)) |
| Settings | TP 2, 262,144-token window per conversation, 1,048,576-position pool, 4 at once, drafts on, images on, both RoCE rails |

Raw files: [`bench/`](bench/) and [`eval/`](eval/).

## Speed

[`bench/run-bench.sh`](../bench/run-bench.sh) uses the engine author's `kit_bench.py`, greedy decoding, with thinking
off. Prompt set b, 384 tokens, median of 3. The right-hand column is the
[1017 repo](https://github.com/lucataco/DeepSeek-V4.1-Flash-2x-DGX-Spark): same hardware, same client, but TensorFold's
Python engine and a different 2.9 bpw pack. The table compares the two setups, not the two model versions.

| | This setup (1214, native engine) | 1017 repo (Python engine) |
|---|---:|---:|
| Decode, 1 stream: code | **105.2 tok/s** | 97.4 |
| Decode, 1 stream: prose | **60.7 tok/s** | 59.6 |
| Decode, 1 stream: structured | **149.0 tok/s** | 144.2 |
| 2 streams, aggregate (2 reps) | **94.0 / 93.1 tok/s** | 71.2 / 81.9 |
| 4 streams, aggregate (2 reps) | **132.1 / 131.3 tok/s** | 118.3 / 118.2 |
| Decode after a 128K-token prompt | **85.9 tok/s** | 71.1 |
| Prefill 8K, first / repeat | **2,136 / 2,154 tok/s** | 1,646 / 2,003 |
| Prefill 32K, first / repeat | **2,199 / 2,204–2,216 tok/s** | 1,341 / 1,279–1,350 |
| Prefill 128K | **2,138 tok/s** (61 s to first token) | 1,319 (99 s) |

Greedy output was identical across repetitions. Compared with the 1017 setup, decode is 2–8% higher on one stream and
11–31% higher with 2 and 4 streams. Prefill is 30–64% higher and stays flat from 8K to 128K. Repeat prefills ran at
the same speed as first ones, so these numbers show no prompt-cache benefit.

Memory while serving: ~7 GiB MemAvailable on the head and ~9 GiB on the worker. Boot: about 30 s once the weight caches
exist.

## Correctness

[`tests/smoke.py`](../tests/smoke.py) passes:
- arithmetic;
- factual recall;
- a correct `is_prime`;
- reasoning with thinking on;
- a tool call (`finish_reason: tool_calls`, valid JSON arguments);
- an image (a generated red/blue PNG, described as red on the left).

**Chat template.** 1214 ships its own Jinja template, and it reproduces all five of the release's golden encodings
([`tests/check_chat_template.py`](../tests/check_chat_template.py)). TensorFold's native engine can't compile it: it uses
a `dict(..., **{k: v})` call, which the engine's Jinja doesn't support, and the server exits with
`TemplateFailed` (tried on this setup). The server therefore uses the recipe's own template, written for 1017. That
template misses three of 1214's five golden encodings, and each miss is on a message field an OpenAI-style request
can't carry:
- `tools` attached to a system message;
- DeepSeek's internal `task` field;
- images as raw content blocks, which the server converts to placeholders before rendering.

[`tests/check_served_template.py`](../tests/check_served_template.py) reshapes each golden case the way it reaches the
server over the API: tools at the top level, no `task`, images as placeholders. The served template then renders
**the same prompt as DeepSeek's in all 60 combinations** of 5 cases × chat and thinking mode × 3 reasoning efforts ×
with and without the generation prompt.

## Quality

[`eval/run-eval.sh`](../eval/run-eval.sh) uses the same fixed, seeded subset as the 1017 repo (digest
`09c2e6cc43e275af`): 200 MMLU questions and 100 GSM8K problems, greedy, each run with thinking off and on (effort
`high`). The same 600 prompts went to the local server and to DeepSeek-V4.1-Flash-1214 on OpenRouter, pinned to each
provider with fallbacks off. DeepSeek (first party) is the reference.

| Test | Local (EXL3 2.9 bpw) | DeepSeek API | DeepInfra (FP8) |
|---|---:|---:|---:|
| MMLU, thinking off (n=200) | **85.5%** | 85.5% | 85.5% |
| MMLU, thinking on | **91.5%** | 93.5% | 93.0% |
| GSM8K, thinking off (n=100) | **97.0%** | 96.0% | 96.0% |
| GSM8K, thinking on | **98.0%** | 98.0% | 98.0% |
| Same answer as DeepSeek | **96.5–100%** | — | 97–100% |

Every local-vs-DeepSeek difference is within noise (paired exact McNemar test, all p ≥ 0.22; full output in
[`eval/compare.txt`](eval/compare.txt)). The largest gap is MMLU with thinking on, 91.5% vs 93.5% (+1/−5 questions,
p = 0.22). Four of the local misses there are replies that ran past the 8,192-token cap, against two on DeepSeek's API.
Local thinking-on replies averaged 583 tokens against the API's 519. The 1017 repo saw the same pattern for the same
test (92.5% vs 93.0%).

What this run can and cannot show: with 200 questions, a single run moves by about ±3 points, so it rules out large
regressions, not subtle ones. Both benchmarks are near saturation for this model. IFEval and a tool-calling benchmark
would be the next, more sensitive tier. OpenRouter cost for both providers: $0.25.
