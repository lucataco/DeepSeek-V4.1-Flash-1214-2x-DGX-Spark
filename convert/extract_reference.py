"""Export only tensor names, shapes and dtypes (never weights) of a reference EXL3 pack, as layout.json.gz.

  python3 extract_reference.py /path/to/Mia-AiLab-1017-EAQ-v1-snapshot > layout.json.gz
"""
import gzip, json, struct, sys
from pathlib import Path
snap=Path(sys.argv[1])
layout={}
for shard in sorted(snap.glob('*.safetensors')):
    with shard.open('rb') as f:
        header=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    for k,v in header.items():
        if k!='__metadata__':
            assert k not in layout
            layout[k]=[v['dtype'],v['shape']]
assert len(layout)==192495
sys.stdout.buffer.write(gzip.compress(json.dumps(layout,sort_keys=True).encode(),mtime=0))
