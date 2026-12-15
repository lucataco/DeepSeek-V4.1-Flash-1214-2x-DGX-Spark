import json,sys,re
from huggingface_hub import HfApi
from pathlib import Path
api=HfApi()
jobs=[json.loads(x) for x in Path("jobs.jsonl").read_text().splitlines()]
for j in jobs:
    item=api.inspect_job(job_id=j['id'])
    print(item.id,item.status.stage,str(item.status.message)[:190],item.durations)
for part in api.fetch_job_logs(job_id=jobs[-1]["id"],tail=int(sys.argv[1]) if len(sys.argv)>1 else 15):
    part=re.sub(r'\x1b\[[0-9;?.]*[A-Za-z]', '',part)
    print(part.strip().split('\r')[-1][:290])
