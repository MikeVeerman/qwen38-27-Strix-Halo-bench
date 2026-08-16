#!/usr/bin/env python3
"""Measure llama-server throughput under concurrent load.

For each concurrency level, N requests start at the same moment and each
generates a fixed number of tokens. Reports aggregate throughput (system view)
and per-request decode speed (user view).
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "Write a Python class for a binary search tree with insert, search and "
    "in-order traversal methods. Include docstrings.",
    "A widget factory makes 240 widgets per hour on line A and 180 per hour on "
    "line B. Line B stops for 20 minutes every 3 hours for maintenance. How "
    "many widgets do both lines make in a 12 hour shift? Show the steps.",
    "Extract the entities from this text as JSON with keys person, company, "
    "location, amount: 'Maria Gonzalez, CFO of Northwind Traders, approved a "
    "1.4 million euro expansion of the Rotterdam warehouse in March 2025.'",
    "Explain the difference between unified memory architecture and discrete "
    "GPU memory for large language model inference. Write four paragraphs.",
]


def post(base, path, payload, timeout):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_for_health(base, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                if json.load(r).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def run_level(base, prompts, n_predict):
    """Fire len(prompts) requests at once. Return per-request stats and wall time."""
    results = [None] * len(prompts)
    start_gate = threading.Barrier(len(prompts) + 1)

    def worker(i, prompt):
        start_gate.wait()
        try:
            out = post(base, "/completion", {
                "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                "top_k": 1, "cache_prompt": False}, 3600)
            t = out["timings"]
            results[i] = {
                "predicted_n": t["predicted_n"],
                "predicted_per_second": t["predicted_per_second"],
                "prompt_n": t["prompt_n"],
                "prompt_per_second": t["prompt_per_second"],
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
            }
        except Exception as exc:
            results[i] = {"error": str(exc)}

    threads = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(prompts)]
    for th in threads:
        th.start()
    start_gate.wait()
    t0 = time.time()
    for th in threads:
        th.join()
    wall = time.time() - t0

    ok = [r for r in results if r and "error" not in r]
    if not ok:
        raise SystemExit("all requests failed: %s" % results)
    total_tokens = sum(r["predicted_n"] for r in ok)
    stats = {
        "concurrency": len(prompts),
        "wall_s": round(wall, 2),
        "requests_ok": len(ok),
        "total_generated_tokens": total_tokens,
        "aggregate_tokens_per_second": round(total_tokens / wall, 2),
        "per_request_tps_mean": round(statistics.mean(r["predicted_per_second"] for r in ok), 2),
        "per_request_tps_min": round(min(r["predicted_per_second"] for r in ok), 2),
        "per_request_tps_max": round(max(r["predicted_per_second"] for r in ok), 2),
        "requests": ok,
    }
    drafted = sum(r["draft_n"] or 0 for r in ok)
    if drafted:
        stats["draft_acceptance_pct"] = round(
            100.0 * sum(r["draft_n_accepted"] or 0 for r in ok) / drafted, 1)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8099")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--levels", default="1,2,4")
    args = ap.parse_args()

    if not wait_for_health(args.base, 900):
        print("server not healthy", file=sys.stderr)
        return 1

    tmpl = [post(args.base, "/apply-template",
                 {"messages": [{"role": "user", "content": p}]}, 60)["prompt"]
            for p in PROMPTS]

    post(args.base, "/completion", {"prompt": tmpl[0], "n_predict": 32,
                                    "temperature": 0.0, "top_k": 1,
                                    "cache_prompt": False}, 900)

    levels = [int(x) for x in args.levels.split(",")]
    report = {"label": args.label, "n_predict": args.n_predict, "levels": []}
    for n in levels:
        prompts = [tmpl[i % len(tmpl)] for i in range(n)]
        st = run_level(args.base, prompts, args.n_predict)
        report["levels"].append(st)
        acc = ("  accept %.1f%%" % st["draft_acceptance_pct"]) if "draft_acceptance_pct" in st else ""
        print("c=%d  aggregate %6.2f tok/s   per-request %5.2f tok/s (min %.2f)   wall %.1fs%s"
              % (n, st["aggregate_tokens_per_second"], st["per_request_tps_mean"],
                 st["per_request_tps_min"], st["wall_s"], acc))

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
