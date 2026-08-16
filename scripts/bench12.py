#!/usr/bin/env python3
"""Benchmark every qwen3.8-27b entry in the staged llama-swap config.

For each entry the script starts llama-server with the exact command from the
config, runs a single-threaded prompt set, and stops the server again.
"""

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

import yaml

PORT = 8099
BASE = "http://127.0.0.1:%d" % PORT

GEN_PROMPTS = [
    ("code", "Write a Python class for a binary search tree with insert, search "
             "and in-order traversal methods. Include docstrings."),
    ("reasoning", "A widget factory makes 240 widgets per hour on line A and 180 "
                  "per hour on line B. Line B stops for 20 minutes every 3 hours "
                  "for maintenance. How many widgets do both lines make in a 12 "
                  "hour shift? Show the steps."),
    ("json", "Extract the entities from this text as JSON with keys person, "
             "company, location, amount: 'Maria Gonzalez, CFO of Northwind "
             "Traders, approved a 1.4 million euro expansion of the Rotterdam "
             "warehouse in March 2025.'"),
    ("prose", "Explain the difference between unified memory architecture and "
              "discrete GPU memory for large language model inference. Write "
              "four paragraphs."),
]

PREFILL_SEED = (
    "The unified memory architecture of a modern APU lets the graphics core and "
    "the processor cores share one physical memory pool. This removes the copy "
    "step across the PCI Express bus. The memory bandwidth becomes the limit for "
    "token generation. A larger model needs more bandwidth for each token. ")


def post(path, payload, timeout):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_health(proc, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
                if json.load(r).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def completion(prompt, n_predict):
    return post("/completion", {"prompt": prompt, "n_predict": n_predict,
                                "temperature": 0.0, "top_k": 1,
                                "cache_prompt": False}, 3600)


def templated(text):
    return post("/apply-template",
                {"messages": [{"role": "user", "content": text}]}, 60)["prompt"]


def bench_one(name, cmd, log_dir, prefill_repeats):
    log_path = os.path.join(log_dir, "srv-%s.log" % name)
    t_load = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=lf,
                                stdin=subprocess.DEVNULL, preexec_fn=os.setsid)
    try:
        if not wait_health(proc, 1200):
            return {"model": name, "error": "server did not start, see " + log_path}
        load_s = round(time.time() - t_load, 1)

        completion(templated("hi"), 16)  # warm up

        gen = []
        for label, text in GEN_PROMPTS:
            out = completion(templated(text), 256)
            t = out["timings"]
            gen.append({
                "prompt": label,
                "tg": t["predicted_per_second"],
                "pp": t["prompt_per_second"],
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
            })

        long_text = PREFILL_SEED * prefill_repeats + "\nSummarize the text above in one sentence."
        out = completion(templated(long_text), 16)
        t = out["timings"]

        res = {
            "model": name,
            "load_s": load_s,
            "gen_tps_mean": round(statistics.mean(g["tg"] for g in gen), 2),
            "gen_tps_min": round(min(g["tg"] for g in gen), 2),
            "gen_tps_max": round(max(g["tg"] for g in gen), 2),
            "short_pp_mean": round(statistics.mean(g["pp"] for g in gen), 1),
            "long_prefill_tokens": t["prompt_n"],
            "long_pp": round(t["prompt_per_second"], 1),
            "per_prompt": gen,
        }
        drafted = sum(g["draft_n"] or 0 for g in gen)
        if drafted:
            res["draft_acceptance_pct"] = round(
                100.0 * sum(g["draft_n_accepted"] or 0 for g in gen) / drafted, 1)
        return res
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        for _ in range(60):
            if proc.poll() is not None:
                break
            time.sleep(1)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="llama-swap-config.yaml")
    ap.add_argument("--pattern", default=r"^qwen3\.8-27b-q[68]-")
    ap.add_argument("--out", default="bench12.json")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--prefill-repeats", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    cfg = yaml.safe_load(open(args.config))
    models = [m for m in cfg["models"] if re.search(args.pattern, m)]
    print("benchmarking %d entries" % len(models), flush=True)

    results = []
    for i, name in enumerate(models, 1):
        cmd = " ".join(cfg["models"][name]["cmd"].split())
        cmd = cmd.replace("${PORT}", str(PORT))
        print("[%d/%d] %s" % (i, len(models), name), flush=True)
        r = bench_one(name, cmd, args.log_dir, args.prefill_repeats)
        results.append(r)
        if "error" in r:
            print("   FAILED: %s" % r["error"], flush=True)
        else:
            acc = ("  accept %.1f%%" % r["draft_acceptance_pct"]) if "draft_acceptance_pct" in r else ""
            print("   gen %.2f tok/s   long pp %.1f tok/s   load %.1fs%s"
                  % (r["gen_tps_mean"], r["long_pp"], r["load_s"], acc), flush=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)

    print("\nwrote " + args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
