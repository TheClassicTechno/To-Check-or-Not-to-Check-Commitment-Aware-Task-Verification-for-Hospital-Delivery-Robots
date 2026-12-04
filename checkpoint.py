"""Crash-safe parallel episode runs for the long solver evaluations.

Pool.map keeps every result in memory until the end, and it waits forever if
the operating system kills a worker (this happened once under memory
pressure). run_resumable instead appends each finished row to a JSON-lines
file as soon as it arrives, skips jobs already in that file when restarted,
and prints progress with an ETA. Each episode is seeded by its own job, so a
resumed run gives the same rows as an uninterrupted one.
"""

import json
import sys
import time
from multiprocessing import Pool


def run_resumable(fn, jobs, job_key, row_key, path, workers=8, every=100):
    """Run fn over jobs in worker processes. Returns the rows for all jobs
    (finished earlier or now), in job order. job_key(job) and row_key(row)
    must give the same key for a job and its row."""
    done = {}
    if path.exists():
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                done[row_key(row)] = row
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{path.name}: {len(jobs) - len(todo)} of {len(jobs)} already done", flush=True)
    if todo:
        start = time.time()
        # maxtasksperchild bounds the memory any one worker can accumulate.
        with Pool(workers, maxtasksperchild=50) as pool, open(path, "a") as f:
            for i, row in enumerate(pool.imap_unordered(fn, todo), 1):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[row_key(row)] = row
                if i % every == 0 or i == len(todo):
                    rate = (time.time() - start) / i
                    print(f"  {i}/{len(todo)} done, ETA {rate * (len(todo) - i) / 60:.0f} min",
                          file=sys.stdout, flush=True)
    return [done[job_key(j)] for j in jobs]
