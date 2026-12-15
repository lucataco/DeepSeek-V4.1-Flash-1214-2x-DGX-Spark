# DeepSeek-V4.1-Flash-1214 on two DGX Sparks

Serve [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on two NVIDIA DGX Spark /
GB10 nodes (we used ASUS Ascent GX10s) joined by one ConnectX-7 cable. The setup uses tensor parallelism over RoCE with
[TensorFold](https://github.com/bertholomus/TensorFold)'s native DeepSeek-V4.1 engine, through
[MiaAI-Lab's two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks). It serves a 2.9 bpw
EXL3 pack of the 1214 weights that we made for it, with 4 concurrent sessions, DSpark speculative decoding, tool calls
and image input, behind an OpenAI-compatible API.

When 1214 came out, no pack existed that this engine could load. This repo holds:
- the conversion pipeline that made one ([docs/CONVERSION.md](docs/CONVERSION.md), $37 on Hugging Face Jobs);
- the setup that points the recipe at it;
- the speed and quality measurements, so you can reproduce them.

It contains no weights. For 1017, see [DeepSeek-V4.1-Flash-2x-DGX-Spark](https://github.com/lucataco/DeepSeek-V4.1-Flash-2x-DGX-Spark).

| Decode, 1 stream (code / prose / structured) | 105 / 61 / 149 tok/s |
|---|---|
| Decode, 4 streams, aggregate | 132 tok/s |
| Decode after a 128K-token prompt | 86 tok/s |
| Prefill (8K / 32K / 128K) | ~2,150 / ~2,200 / ~2,140 tok/s |
| Quality vs DeepSeek's own API (seeded MMLU + GSM8K, thinking off and on) | same within noise (all p ≥ 0.22); same answer on 96.5–100% of questions |

Full numbers, versions and method: [results/RESULTS.md](results/RESULTS.md).

## What you need

- Two DGX Spark / GB10 nodes (128 GB unified memory each), DGX OS with Docker and the NVIDIA container toolkit,
  driver 580.x.
- One ConnectX-7 cable between them with an IPv4 address on each end. Its two RoCE devices ("rails") are both used.
- Passwordless ssh from the head (rank 0) to the worker over that link, and NFS from the head to the worker (the
  recipe's [requirements](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/blob/c7f2b85100f0a7b099c92a4e21825e30d93c9c51/docs/requirements.md)
  walks through it).
- Free disk:
  - **head:** ~505 GB for the 196 GiB pack, the 190 GiB Engram tables, the ~99 GiB rank-0 weight cache and a ~25 GB image;
  - **worker:** ~300 GB for its own copy of the Engram tables and the rank-1 cache.
- The Hugging Face CLI (`hf`) on the head.
- Optional, for the quality comparison: an [OpenRouter](https://openrouter.ai) API key (about $0.30 a run).

## Quick start

All commands run on the head node.

```bash
git clone https://github.com/lucataco/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark && cd DeepSeek-V4.1-Flash-1214-2x-DGX-Spark
WORKER=user@10.0.0.1 scripts/setup.sh     # recipe @ c7f2b85 + patches/ + 1214 settings in recipe/scripts/local.sh

cd recipe
./start.sh                                # first start: builds the image, downloads ~400 GB, writes both weight caches
cd .. && python3 tests/smoke.py           # arithmetic, recall, code, thinking, tool call, image
```

`recipe/start.sh status | restart`, `recipe/stop.sh`. `VERIFY_SHA=1 ./start.sh` also checks the Engram shards against
1214's sha256 values (added by [`patches/0002`](patches/0002-1214-engram-checks.patch)). For everything else, such as the
memory guard, API keys, the spill tier and systemd, see the recipe's README and `docs/`.

### What changes from the 1017 recipe

- **Weights:** `MODEL_ID` points at the [1214 pack](https://huggingface.co/lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw),
  and the Engram tables come from 1214 at its pinned revision.
- **Keys overlay:** `ABLIT=0`. The overlay is made for 1017's weights.
- **Patches:** two, against the pinned recipe commit.
  - [`0001`](patches/0001-status-nfs-and-flag-fixes.patch): a `start.sh status` command; restores NFS traverse
    after `hf auth login` locks the cache to `0700`; refuses stray bare arguments to `start.sh`.
  - [`0002`](patches/0002-1214-engram-checks.patch): applies the recipe's Engram size and sha256 checks to 1214.
- **Chat template:** unchanged, the recipe's own. 1214 ships an official Jinja template, but the native engine can't
  compile it (`**kwargs` call). [`tests/check_served_template.py`](tests/check_served_template.py) shows the recipe's
  template renders the same prompt as DeepSeek's for every request shape the API accepts. Details in
  [RESULTS](results/RESULTS.md#correctness).

## Measure it yourself

```bash
bench/run-bench.sh                         # on the head, server idle: decode, concurrency, prefill, 128K depth (~5 min)
python3 eval/prepare-data.py               # once (pip install huggingface_hub pandas pyarrow)
OPENROUTER_API_KEY=... LOCAL=http://HEAD:8888 eval/run-eval.sh   # ~25 min; local vs DeepSeek and DeepInfra serving 1214
python3 tests/check_chat_template.py       # 1214's own template vs its golden encodings (pip install jinja2)
python3 tests/check_served_template.py recipe/model/chat_template.jinja
```

## Remake the weights

[`convert/`](convert/) quantizes 1214 with upstream ExLlamaV3 1.7.4 on Hugging Face Jobs (4 × RTX PRO 6000, about 3 hours),
using the per-tensor bit widths of Mia-AiLab's 1017 EAQ v1 pack, the layout TensorFold's loader expects. Before any GPU
time, it checks that the output's TensorFold index hashes match that layout. Method, checks, costs and commands:
[docs/CONVERSION.md](docs/CONVERSION.md).

## Credits

- The engine: [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold), built on ashhart/TensorFold.
- The two-Spark recipe: [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks).
- The quantizer: [turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- The bit-width layout: Mia-AiLab's 1017 EAQ v1 pack.
- The model: DeepSeek.

See [NOTICE](NOTICE) for licenses.
