"""Temporary sparse TensorFold index test. No weight data is populated."""
import json, math, struct, sys
from pathlib import Path
from adapter import check_output, config_for_pack, groups, layout
folder = Path(sys.argv[1])
folder.mkdir(exist_ok=False)
want = layout()
index = {}
total = 0
for name, keys in groups():
    header = {}
    offset = 0
    for key in keys:
        dtype, shape = want[key]
        size = math.prod(shape)*dict(I16=2,I32=4,F16=2,BF16=2,F32=4)[dtype]
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset+size])
        index[key] = name
        offset += size
    data = json.dumps(header, separators=(',',':')).encode()
    data += b' '*(-len(data)%8)
    with (folder/name).open('wb') as f:
        f.write(struct.pack('<Q',len(data))+data)
        f.truncate(f.tell()+offset)
    total += offset
(folder/'config.json').write_text(json.dumps(config_for_pack(Path('input'))))
(folder/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total),weight_map=index)))
check_output(folder)
