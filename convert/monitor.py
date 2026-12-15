"""Capture progress and layer timings without printing the packaged job command."""
from huggingface_hub import HfApi
from pathlib import Path
import json, re, sys, time

job=json.loads(Path('jobs.jsonl').read_text().splitlines()[-1])['id']
api=HfApi()
seen=set()
end=time.monotonic()+int(sys.argv[1] if len(sys.argv)>1 else 1)
pattern=re.compile(r'(?:-- (?:Quantized:|Advanced:|Loading unquantized|ETA|Performing|Quantizing |Final bitrate|Saving checkpoint)|^Verified|^Hardware|^Downloading [0-9]+ source|PILOT PASSED|PRIVATE OUTPUT|Conversion seconds|Traceback|Error:|--max_module|^Written model|^Validated|-- All done)')
while True:
    info=api.inspect_job(job_id=job)
    done=info.status.stage not in ('RUNNING','SCHEDULING','PENDING','STARTING','QUEUED')
    last=[]
    for line in api.fetch_job_logs(job_id=job,tail=400):
        line=re.sub(r'\x1b\[[0-9;?.]*[A-Za-z]','',line).strip()
        if line: last.append(line[-350:])
        if line not in seen and pattern.search(line):
            print(line[-320:],flush=True)
            seen.add(line)
    print(info.status.stage,info.durations.total_secs,'s',flush=True)
    if done:
        print('\n'.join(last[-10:]))
        break
    if time.monotonic()>=end:break
    time.sleep(min(110,end-time.monotonic()))
