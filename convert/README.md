# convert/

The pipeline that made `lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` from `deepseek-ai/DeepSeek-V4.1-Flash-1214` on
Hugging Face Jobs. Method, checks, costs and commands: [docs/CONVERSION.md](../docs/CONVERSION.md).

| File | What it does |
|---|---|
| `adapter.py` | ExLlamaV3 1.7.4 changes (6 extra projections, Engram calibration, no Engram tables in the pack), layout helpers, output check |
| `assemble.py` | Writes the 41 output shards in the TP2 loader's dtypes and checks every tensor |
| `worker.py` | The job: download and verify 1214, convert, validate (pilot) or upload and verify (full) |
| `launch.py` | Packs the code into one job command and submits it (`pilot` / `full`, `--submit`) |
| `budget.py` | Refuses a job whose worst case, with every earlier attempt, would pass `BUDGET_USD` |
| `monitor.py`, `status.py` | Job progress, layer timings and log tails |
| `extract_reference.py` | Makes `layout.json.gz` from a reference pack's headers (names, dtypes, shapes only) |
| `headers.py`, `preflight.py` | Sparse metadata-only copy of 1214 (`input/`), then the converter's schedule checked against the layout |
| `fixture.py`, `check_loader.sh` | A sparse pack fed to TensorFold's `tf-dsv41-rank-cache --index-only` on the head (`HEAD=user@host`) |
| `test_adapter.py` | Unit tests |
| `layout.json.gz` | 192,495 target tensors: name → [dtype, shape] |
| `manifest.json` | 1214's file list, sizes and sha256 values at `1589ebaa` |
