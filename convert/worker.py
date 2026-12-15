"""Hugging Face Jobs entry point. The pilot consumes real weights through decoder layer 2."""
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from adapter import BASE, REV, PACK, PARTS, layout, write_recipe, install_adapter, header

META = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "model.safetensors.index.json", "LICENSE"]
PILOT = (1, 2, 3, 4, 5, 47)


def fetch(source, pilot):
    from huggingface_hub import snapshot_download
    manifest = json.loads(Path("manifest.json").read_text())
    assert manifest["sha"] == REV and manifest["id"] == BASE
    selected = PILOT if pilot else range(1,49)
    weights = [f"model-{idx:05d}-of-00048.safetensors" for idx in selected]
    print("Downloading", len(weights), "source shards", flush=True)
    snapshot_download(BASE, revision=REV, local_dir=source, allow_patterns=META+weights, max_workers=5)
    fileinfo = {f["rfilename"]:f for f in manifest["siblings"]}
    def verify(name):
        path = source / name
        spec = fileinfo[name]
        assert path.stat().st_size == spec["size"], name
        if "lfs" in spec:
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == spec["lfs"]["sha256"], name
        else:
            assert hashlib.sha1(b"blob %d\0"%spec["size"] + path.read_bytes()).hexdigest() == spec["blobId"], name
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(verify, weights+META))
    print("Verified source data", REV, flush=True)


def convert(source, work, output, pilot, devices, rows):
    from exllamav3.conversion import convert_model as cm
    from assemble import assemble
    install_adapter(pilot)
    write_recipe(Path("recipe.yaml"))
    flags = ["-i",str(source), "-w",str(work), "-o",str(output), "-rcp","recipe.yaml",
             "-hb","6","-mb","4","-vb","16","--codebook","mul1","--out_scales","always",
             "--devices",devices, "-cr",str(rows), "-cc","2048","-cpi","3600"]
    if pilot:
        flags.extend(["--max_module","5"])
    args, state, ok, error = cm.prepare(cm.parser.parse_args(flags))
    if not ok:
        raise ValueError(error)
    # Emit exactly the tensors the TP2 loader accepts. Get plain weights directly from the base.
    cm.compile_model = lambda *a, **kw: assemble(source, work/"qtensors", output)
    started = time.monotonic()
    try:
        cm.main(args, state)
    except SystemExit as ex:
        if not pilot or ex.code not in (0,None):
            raise
    print(f"Conversion seconds {time.monotonic()-started:.1f}", flush=True)
    if pilot:
        validate_pilot(work/"qtensors")
    else:
        publish_private(output)


def validate_pilot(folder):
    from safetensors import safe_open
    import torch
    target = {k:v for k,v in layout().items() if k.startswith(("layers.0.","layers.1.","layers.2.")) and k.endswith(PARTS)}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key, data in header(path).items():
                if not key.endswith(PARTS):
                    continue
                assert target.pop(key) == [data["dtype"],data["shape"]], key
                if key.endswith((".suh",".svh")):
                    t = f.get_tensor(key)
                    assert torch.isfinite(t).all() and t.abs().max() > 0, key
                elif key.endswith(".mul1"):
                    assert f.get_tensor(key).item() & 0xffffffff == 0x83DCD12D, key
    assert not target, list(target)[:10]
    print("PILOT PASSED: real 1214 layers 0, 1, 2 including Engram and indexer", flush=True)


def publish_private(output):
    from huggingface_hub import HfApi
    api = HfApi()
    assert api.whoami()["name"] == PACK.split("/")[0]
    before = api.model_info(PACK)
    assert before.private and not {f.rfilename for f in before.siblings} - {".gitattributes"}
    for delay in [0, 10, 30, 60]:
        time.sleep(delay)
        try:
            print("Uploading private checkpoint",flush=True)
            commit = api.upload_folder(repo_id=PACK, folder_path=output, parent_commit=before.sha,
                                       commit_message="Add private 1214 EXL3 TP2 candidate")
            info = api.model_info(PACK, revision=commit.oid, files_metadata=True)
            break
        except Exception as exc:
            print("Upload attempt failed", type(exc).__name__, flush=True)
            info = api.model_info(PACK, files_metadata=True)
            if info.sha != before.sha:
                break
            if delay == 60:
                raise
    assert info.private
    remote = {s.rfilename:s for s in info.siblings}
    def verify(p):
        assert p.stat().st_size == remote[p.name].size, p.name
        if p.suffix == ".safetensors":
            with p.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest() == remote[p.name].lfs.sha256
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(verify, output.iterdir()))
    print("PRIVATE OUTPUT VERIFIED", PACK, info.sha, flush=True)


if __name__ == "__main__":
    import torch
    mode = os.environ["MODE"]
    assert mode in ("pilot", "full")
    pilot = mode == "pilot"
    n = torch.cuda.device_count()
    assert n > 0 and torch.__version__.startswith("2.10.0")
    print("Hardware", n, torch.cuda.get_device_name(0), "free disk", shutil.disk_usage(".").free, flush=True)
    assert shutil.disk_usage(".").free > (170 if pilot else 1040)*10**9
    torch.set_num_threads(4)
    if not pilot:
        from huggingface_hub import HfApi
        api = HfApi()
        assert api.whoami()["name"] == PACK.split("/")[0] and api.model_info(PACK).private
    source, work, output = map(Path, ("source","work","output"))
    fetch(source,pilot)
    convert(source,work,output,pilot,",".join(map(str,range(n))),int(os.environ["ROWS"]))
