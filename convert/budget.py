"""Cap this project's Jobs spending, including failed attempts and rounded partial minutes."""
import json
import os
from math import ceil
from pathlib import Path

LIMIT = int(float(os.environ.get("BUDGET_USD", "50")) * 1_000_000)   # micro-USD
LEDGER = Path(__file__).with_name("jobs.jsonl")


def check_budget(api, flavor, minutes):
    prices = {h.name:h for h in api.list_jobs_hardware()}
    def rate(name):
        if prices[name].unit_label != "minute":
            raise ValueError("Unexpected HF Jobs billing unit")
        return prices[name].unit_cost_micro_usd
    spent = 0
    for line in LEDGER.read_text().splitlines() if LEDGER.exists() else []:
        entry = json.loads(line)
        job = api.inspect_job(job_id=entry["id"])
        if job.status.stage not in {"COMPLETED","ERROR","CANCELED","DELETED","TIMEOUT","CANCELLED"}:
            raise RuntimeError(f"Previous job {job.id} is still {job.status.stage}")
        # Include scheduling time and round up even if the job failed before billing started.
        duration = job.durations.total_secs
        billed = max(1, ceil(duration/60)) if duration is not None else entry["minutes"]+1
        spent += billed*max(rate(entry["flavor"]), entry.get("rate", 45834))
    price = rate(flavor)
    upper = spent + price*(minutes+2)
    print(f"Prior runs bounded at ${spent/1e6:.3f}. Including this run and 2 spare minutes: ${upper/1e6:.3f}")
    if upper > LIMIT:
        raise ValueError(f"Would exceed the ${LIMIT/1e6:.0f} HF Jobs limit (BUDGET_USD)")
    return price
