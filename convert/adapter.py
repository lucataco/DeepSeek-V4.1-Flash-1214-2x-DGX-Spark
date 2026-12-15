"""Adapter for ExLlamaV3 1.7.4 and the TensorFold TP2 CUDA loader."""
import gzip
import os
import json
import math
import struct
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parent
BASE = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
PACK = os.environ.get("PACK", "lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")   # the output repo
PARTS = (".trellis", ".suh", ".svh", ".mul1")


def layout():
    with gzip.open(ROOT / "layout.json.gz") as f:
        return json.load(f)


def widths():
    return {k.removesuffix(".trellis"): shape[-1] // 16
            for k, (_, shape) in layout().items() if k.endswith(".trellis")}


def write_recipe(path):
    recipe = {k: v for k, v in widths().items() if k.startswith("layers.")}
    path.write_text(json.dumps({"target_bpw": 2.9, "head_bits": 6, "tensors": recipe}, indent=1))


def engram_projection(self, streams, token_history, params, conv_state=None):
    # Keep the n-gram lookup and use Linear.forward for calibration instead of the fused GEMM.
    assert self.head_norm is None and self.kv_proj is not None and not self.conv_kernel_size
    emb = self.ple_embedding.forward(token_history, params)
    return self.forward_streams_reference(streams, emb, params, conv_state)


def configure(model):
    from exllamav3.modules.linear import Linear
    from exllamav3.modules.ple import PLELayer
    extra = []
    for module in model.modules:
        for part in module:
            if isinstance(part, Linear) and part.key.endswith((".engram.wkv", ".indexer.wk")):
                part.qmap = part.key
                extra.append(part.key)
        if isinstance(module, PLELayer):
            module.forward_streams = MethodType(engram_projection, module)
    assert len(extra) == 6, extra
    return model


def install_adapter(pilot=False):
    from exllamav3.conversion import convert_model, ngram
    from exllamav3.version import __version__
    assert __version__ == "1.7.4"
    factory = convert_model.Model.from_config

    def build(config, component="text", **kwargs):
        result = factory(config, component=component, **kwargs)
        return configure(result) if component == "text" else result

    convert_model.Model.from_config = staticmethod(build)
    # Source STC already references both native Engram shards. Do not copy 203 GB into the pack.
    def use_native_tables(args, config, model):
        for idx in ((1,) if pilot else (1, 14)):
            for suffix in ("weight", "scale"):
                assert config.stc.has_tensor(f"layers.{idx}.engram.embed.{suffix}")
    ngram.prepare_ngram_table_for_conversion = use_native_tables


def header(path):
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        assert 0 < length < 100_000_000
        obj = json.loads(f.read(length))
    obj.pop("__metadata__", None)
    return obj


def check_output(folder):
    want = layout()
    seen = {}
    total = 0
    for shard in sorted(folder.glob("*.safetensors")):
        for key, h in header(shard).items():
            assert key not in seen and want.get(key) == [h["dtype"], h["shape"]], key
            seen[key] = shard.name
            total += h["data_offsets"][1] - h["data_offsets"][0]
    assert seen.keys() == want.keys(), list(want.keys() - seen.keys())[:10]
    assert total == 210580703416, total
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == seen and index["metadata"]["total_size"] == total
    print("Validated", len(seen), "tensor entries and", total, "bytes", flush=True)


def config_for_pack(source):
    config = json.loads((source / "config.json").read_text())
    assert config["model_type"] == "deepseek_v41"
    config["quantization_config"] = dict(
        quant_method="exl3", version="1.7.4", avg_bits=2.9, head_bits=6,
        out_scales="always", codebook="mul1", mtp_bits=4,
        original_quantization_config=config["quantization_config"])
    config["engram_table_dir"] = None
    return config


def group(key):
    parts = key.split(".")
    if parts[0] == "layers":
        return int(parts[1])
    return 40


def groups():
    result = [[] for _ in range(41)]
    for key in layout():
        result[group(key)].append(key)
    return [(f"model-{idx:05d}-of-00041.safetensors", keys)
            for idx, keys in enumerate(result, 1)]
