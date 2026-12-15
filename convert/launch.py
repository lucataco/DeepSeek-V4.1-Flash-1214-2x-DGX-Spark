"""Package a bounded, single-attempt HF Job without sending local weights or credentials in the command."""
import argparse
import base64
import gzip
import json
import os
import pathlib
import zlib
from huggingface_hub import HfApi, get_token
from adapter import PACK, ROOT, layout
IMAGE = "pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime"
WHEEL = ("https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/"
         "exllamav3-1.7.4%2Bcu128.torch2.10.0-cp312-cp312-linux_x86_64.whl"
         "#sha256=f804b4d2b632488adb64bc15ae3eae0821c2e42afbbc48c2f270af872d4b3df5")
BOOT = """
import base64,gzip,json,sys,zlib,pathlib,tempfile,os,subprocess
os.chdir(tempfile.mkdtemp(prefix='ds41-',dir=os.getcwd()))
files=json.loads(zlib.decompress(base64.b64decode(sys.argv[1])))
compact=files.pop('layout')
expected={}
for k,v in compact.items():
    if '.experts.0.' in k:
        for e in range(128 if k.startswith('mtp.') else 384):
            expected[k.replace('.experts.0.',f'.experts.{e}.')]=v
    else:
        expected[k]=v
if os.getenv('MODE')=='unpack':
    print(json.dumps(expected))
    sys.exit(0)
tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel=sys.argv[2].split('#')[0].replace('cp312',tag)+'#sha256='+{'cp310': '483f6f193f2597748796ec3c901ae44f63350f1bbbc123d0a32feb3e9a77f5f1', 'cp311': 'f476df998638adb0a87fa757576c4341e5aaea704610b994e9aed24c9f7467d4', 'cp312': 'f804b4d2b632488adb64bc15ae3eae0821c2e42afbbc48c2f270af872d4b3df5', 'cp313': 'ce283ae8c666f03d00b634e87faa2d367e382ddfeadf9922aa319e97166bae87', 'cp314': '92af63b9c6722dd748f314a60ceaeeb98da4bf77deb00dd3c31d3cfbc53a24ab'}[tag]
assert len(expected)==192495
pathlib.Path('layout.json.gz').write_bytes(gzip.compress(json.dumps(expected).encode()))
for name,value in files.items():pathlib.Path(name).write_text(value)
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir','--break-system-packages',
                'huggingface_hub==2.7.0','numpy>=2.1','pyyaml','pillow','ninja','marisa-trie','rich','llguidance>=1.7.0',wheel],check=True)
os.execv(sys.executable,[sys.executable,'-u','worker.py'])
"""


def command():
    payload = {s:(ROOT/s).read_text() for s in ('adapter.py','assemble.py','worker.py')}
    meta=json.loads((ROOT/'manifest.json').read_text())
    payload['manifest.json']=json.dumps({k:meta[k] for k in ('id','sha','siblings')})
    payload['layout']={k:v for k,v in layout().items() if '.experts.' not in k or '.experts.0.' in k}
    encoded=base64.b64encode(zlib.compress(json.dumps(payload).encode(),9)).decode()
    assert len(encoded)<100000
    return ["python","-u","-c",BOOT,encoded,WHEEL]


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode', choices=['pilot','full'])
    p.add_argument('--minutes', type=int, required=True)
    p.add_argument('--rows', type=int, default=250)
    p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    assert 0 < a.minutes <= 1440 and 8 <= a.rows <= 250
    pilot=a.mode=='pilot'
    flavor='rtx-pro-6000' if pilot else 'rtx-pro-6000x4'
    api=HfApi()
    owner=PACK.split('/')[0]
    assert api.whoami()['name']==owner, 'log in as the owner of PACK (or set PACK=you/name)'
    if not pilot and api.repo_exists(PACK):
        info=api.model_info(PACK)
        assert info.private and not {f.rfilename for f in info.siblings} - {".gitattributes"}, "Output must be new or private and empty" 
    cmd=command()
    compile(BOOT,"bootstrap","exec")
    print(a.mode, flavor, a.minutes, 'minutes', a.rows, 'rows, payload bytes',len(cmd[-2]))
    if a.submit:
        from budget import check_budget
        price = check_budget(api, flavor, a.minutes)
        if not pilot:
            if not api.repo_exists(PACK):
                api.create_repo(PACK, private=True, exist_ok=False)
            assert api.model_info(PACK).private
        job=api.run_job(image=IMAGE, command=cmd, flavor=flavor, name='ds41-1214-'+a.mode,
            env=dict(MODE=a.mode,ROWS=str(a.rows),HF_HUB_DISABLE_PROGRESS_BARS='1',PYTHONUNBUFFERED='1'),
            secrets=None if pilot else {'HF_TOKEN':get_token()}, timeout=f'{a.minutes}m',
            scheduling_timeout='10m',attempts=1,namespace=owner)
        print(job.id,job.url)
        with (ROOT/'jobs.jsonl').open('a') as f:
            f.write(json.dumps(dict(id=job.id,mode=a.mode,flavor=flavor,minutes=a.minutes,rows=a.rows,rate=price))+'\n')
