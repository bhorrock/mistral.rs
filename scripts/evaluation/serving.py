"""Closed-loop SystemOne throughput with sampled server memory."""

import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import cycle, islice
from statistics import fmean

from scripts.bench_nvfp4_serving import percentile

from .core import Case, quality
from .quantization import compare

SAMPLE_SECONDS = 0.5
SAMPLE_TIMEOUT = 5


def memory(pid, backend):
    rss = subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "rss="], text=True, timeout=SAMPLE_TIMEOUT
    )
    values = {"rss_mib": int(rss) / 1024}
    if backend == "cuda":
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=SAMPLE_TIMEOUT,
        )
        amounts = [
            int(m)
            for p, m in (line.split(",") for line in gpu.splitlines())
            if int(p) == pid and m.strip().isdigit()
        ]
        if amounts:
            values["gpu_mib"] = sum(amounts)
    return values


@contextmanager
def monitor(pid, backend):
    peaks = {}
    if not pid:
        yield peaks
        return
    stop = threading.Event()

    def poll():
        while True:
            try:
                for name, value in memory(pid, backend).items():
                    peaks[name] = max(peaks.get(name, 0), value)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                peaks["error"] = str(exc)
                return
            if stop.wait(SAMPLE_SECONDS):
                return

    thread = threading.Thread(target=poll)
    thread.start()
    try:
        yield peaks
    finally:
        stop.set()
        thread.join()


def expand(case, count):
    names = list(islice(cycle(case.questions), count))
    return Case(
        f"{case.id}-{count}",
        case.state,
        {f"q{i}": case.questions[n] for i, n in enumerate(names)},
        {f"q{i}": case.labels[n] for i, n in enumerate(names)},
    )


def bench(client, case, size, workers, repeat):
    reference = client.run(case, size)

    def send(_):
        return client.run(case, size)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = time.perf_counter()
        rows = list(pool.map(send, range(workers * repeat)))
        seconds = time.perf_counter() - start
    times = [r["seconds"] for r in rows]
    drifts = [compare([reference], [r])[str(size)]["probability_max"] for r in rows]
    return {
        "concurrency": workers,
        "request_hash": reference["request_hash"],
        "tokens": reference["tokens"],
        "questions": len(case.questions),
        "set_size": size,
        "requests": len(rows),
        "seconds": seconds,
        "mean_s": fmean(times),
        "p50_s": percentile(times, 0.5),
        "p95_s": percentile(times, 0.95),
        "requests_s": len(rows) / seconds,
        "decisions_s": len(rows) * len(case.questions) / seconds,
        "tokens_s": sum(r["tokens"] for r in rows) / seconds,
        "probability_max": max(drifts),
        "quality": quality(rows),
    }


def matrix(client, case, counts, workers, repeat):
    for count in counts:
        batch = expand(case, count)
        for size in sorted({1, count}):
            for n in workers:
                yield bench(client, batch, size, n, repeat)
