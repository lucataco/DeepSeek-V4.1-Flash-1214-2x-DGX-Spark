"""Assemble EXL3 trellises and original 1214 plain tensors in TensorFold's expected dtypes."""
import json
import shutil
from collections import defaultdict
from pathlib import Path

from adapter import PARTS, BASE, REV, check_output, config_for_pack, groups, header, layout


def sources(source, quant):
    expected = layout()
    raw = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    files = {k:source/raw[k] for k in expected if not k.endswith(PARTS)}
    for path in sorted(quant.glob("*.safetensors")):
        for k, v in header(path).items():
            if not k.endswith(PARTS):
                continue
            assert k not in files and expected.get(k) == [v["dtype"],v["shape"]], k
            files[k] = path
    assert files.keys() == expected.keys(), list(expected.keys()-files.keys())[:10]
    return files


def read_tensors(files, keys, want):
    import torch
    from safetensors import safe_open
    by_name = defaultdict(list)
    for k in keys:
        by_name[files[k]].append(k)
    data = {}
    for name, subset in by_name.items():
        with safe_open(name, framework="pt", device="cpu") as f:
            for k in subset:
                dtype, shape = want[k]
                t = f.get_tensor(k)
                assert list(t.shape) == shape, k
                if not k.endswith(PARTS):
                    t = t.to({"F16":torch.float16, "F32":torch.float32, "BF16":torch.bfloat16}[dtype])
                if t.is_floating_point():
                    for chunk in t.flatten().split(4*1024**2):
                        assert torch.isfinite(chunk).all(), k
                    if k.endswith((".suh", ".svh")):
                        assert t.abs().max() > 0, k
                elif k.endswith(".mul1"):
                    assert t.item() & 0xffffffff == 0x83DCD12D, k
                data[k] = t.contiguous()
    return data


def assemble(source, quant, output):
    from safetensors.torch import save_file
    files = sources(source,quant)
    want = layout()
    output.mkdir(exist_ok=True)
    assert not list(output.glob("*.safetensors"))
    index, total = {}, 0
    for name, keys in groups():
        data = read_tensors(files, keys, want)
        total += sum(t.numel()*t.element_size() for t in data.values())
        index.update(dict.fromkeys(keys,name))
        save_file(data, output/name)
        del data
        print("Written", name, flush=True)
    for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","LICENSE"):
        shutil.copyfile(source/name,output/name)
    (output/"config.json").write_text(json.dumps(config_for_pack(source),indent=2))
    (output/"model.safetensors.index.json").write_text(json.dumps(
        {"metadata":{"total_size":total},"weight_map":index}, indent=2))
    (output/"README.md").write_text(f"""---
license: mit
base_model: {BASE}
base_model_relation: quantized
library_name: exllamav3
---
# DeepSeek V4.1 Flash 1214 EXL3 2.9 bpw

Private TensorFold TP2 candidate converted with ExLlamaV3 1.7.4, mul1, output scales always.
The main model uses the per-tensor bit widths of the Mia-AiLab 1017 EAQ v1 pack.
All values are derived from {BASE} at {REV}. Use Engram shards 47 and 48 from that revision.
The 1017 Keys overlay is excluded. No EAQ quality equivalence or inference validation is claimed.
""")
    check_output(output)
