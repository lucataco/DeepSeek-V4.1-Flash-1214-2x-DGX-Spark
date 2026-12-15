# How the 1214 EXL3 pack was made

When DeepSeek released [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), there
was no 1214 pack that the TensorFold TP2 engine could load. The one 1214 EXL3 pack available stored some layers as
FP8, and the engine's rank-cache builder expects those layers in EXL3. [`convert/`](../convert/) is the pipeline that
made [`lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`](https://huggingface.co/lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw)
on Hugging Face Jobs. You do not need it to serve 1214. It is here so the pack can be checked and remade, and so the next
release can be converted the same way.

## Method

- **Source:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa`. All 48 shards are checked against the release's
  sha256 values before anything else runs ([`manifest.json`](../convert/manifest.json)).
- **Quantizer:** upstream [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 1.7.4. This is the release wheel
  (cu128, torch 2.10), pinned by sha256, not a fork. Settings: mul1 codebook, output scales always, 6-bit head, 4-bit
  MTP, vision tower unquantized, 250 calibration rows of 2,048 tokens.
- **Bit widths:** each tensor's width is taken from Mia-AiLab's 1017 EAQ v1 2.9 bpw pack, the layout TensorFold's TP2
  loader was built and tuned for. Only tensor names, dtypes and shapes were extracted from it
  ([`extract_reference.py`](../convert/extract_reference.py) → [`layout.json.gz`](../convert/layout.json.gz),
  192,495 entries). No 1017 weight values were used. Every value in the pack comes from 1214.
- **The adapter** ([`adapter.py`](../convert/adapter.py)) makes three changes to stock ExLlamaV3 1.7.4:
  1. It quantizes six projections that upstream leaves unquantized: the two Engram `wkv` projections and the
     indexer `wk` projections. TensorFold's loader expects these in EXL3.
  2. During calibration it computes Engram's projection with the reference `Linear.forward` instead of the fused GEMM,
     keeping the n-gram lookup.
  3. It leaves Engram's 203 GB of n-gram tables out of the pack. The server reads them unquantized from the base
     model's shards 47 and 48.
- **Assembly** ([`assemble.py`](../convert/assemble.py)) writes exactly the tensors the TP2 loader accepts, in its dtypes,
  as 41 shards. It checks every tensor is finite, every `mul1` marker is right, and the name, dtype and shape of all
  192,495 entries. Total: 210,580,703,416 bytes (196 GiB).

## Checks before spending GPU time

| Check | Result |
|---|---|
| `preflight.py`: the converter's schedule on a metadata-only copy of 1214 matches the target widths for all 47,900 linears, at 2.90 bpw | pass |
| `fixture.py` + `check_loader.sh`: a sparse, metadata-only pack fed to TensorFold's own `tf-dsv41-rank-cache --index-only` for both ranks | index hashes `274304f9…` and `f4b9c7e9…`, the same as the reference layout's |
| `test_adapter.py`: job payload round-trip, Engram projection, dtype/marker checks, width plan, budget cap | 5 tests pass |
| Pilot job: real 1214 weights through decoder layers 0–2, which cover attention, routed experts, Engram and the indexer | passed, ~647 s a layer on one GPU |

## The run

| Job | Hardware | Time | Notes |
|---|---|---:|---|
| 2 × pilot | 1 × RTX PRO 6000 | 6 s each | Exited on startup: a packaging error, then the container's Python settings. Billed as minimum minutes |
| Pilot | 1 × RTX PRO 6000 | 36.5 min | Layers 0–2 passed |
| Full | 4 × RTX PRO 6000 | 3 h 9 min | 40 decoder layers, ~4.5 min each; uploaded and verified by sha256 |

Total Hugging Face Jobs spend: **$36.62** at $2.75 per GPU-hour, failed starts included. [`budget.py`](../convert/budget.py)
refuses a job if the worst case of every earlier attempt plus the new one would pass `BUDGET_USD` (default 50).

## Reproduce

```bash
cd convert
python3 -m venv .venv && . .venv/bin/activate
pip install 'huggingface_hub==2.7.0' torch==2.10.0 safetensors numpy   # local checks only; the job installs its own
hf auth login                                     # an account with Jobs billing; PACK must be yours to write
export PACK=you/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
python3 -m unittest test_adapter
python3 launch.py pilot --minutes 45 --submit     # ~$2
python3 monitor.py 3600                           # layer timings; "PILOT PASSED" at the end
python3 launch.py full --minutes 258 --submit     # ~$35; creates PACK private, uploads, verifies
```

The job gets its code as a compressed argument and pulls only public inputs: the 1214 shards and the ExLlamaV3 wheel.
The full job also receives your token as a Jobs secret so it can upload to `PACK`. Nothing local is uploaded.

## What this pack is not

It is not Mia-AiLab's EAQ method. It uses the widths of their 1017 pack with standard ExLlamaV3 quantization of the
1214 weights. Quality was measured end to end instead (see [results/RESULTS.md](../results/RESULTS.md)): same seeded
MMLU and GSM8K questions as the 1017 repo, against DeepSeek's own API. No perplexity or KL measurement against the
unquantized model was made. The 1017 Keys overlay is 1017-only and is not part of it.
