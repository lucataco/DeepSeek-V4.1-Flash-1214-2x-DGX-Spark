"""Create sparse metadata fixtures only, outside any Hugging Face cache."""
import concurrent.futures,json,struct,subprocess
from pathlib import Path
root=Path('input')
manifest=json.load(open('manifest.json'))
def get(entry):
    name=entry['rfilename']
    if not name.endswith('.safetensors'):return
    url=f'https://huggingface.co/{manifest["id"]}/resolve/{manifest["sha"]}/{name}'
    path=root/name
    if path.exists() and path.stat().st_size==entry['size']: return
    data=subprocess.check_output(['curl','--retry','3','--max-time','90','--max-filesize','2097152','-fsSL','-r','0-1048575',url])
    length=struct.unpack('<Q',data[:8])[0]+8
    assert length<=len(data)
    tensors=json.loads(data[8:length])
    assert max(v['data_offsets'][1] for k,v in tensors.items() if k!='__metadata__')+length==entry['size']
    with path.open('wb') as f:
        f.write(data[:length])
        f.truncate(entry['size'])
    print(name,length,flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(get,manifest['siblings']))
