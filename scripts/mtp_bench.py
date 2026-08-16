#!/usr/bin/env python3
"""Measure prefill and generation speed of a llama-server instance.

Runs a fixed prompt set with greedy sampling so that the generated tokens are
identical with and without speculative decoding. Writes a JSON report.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

GEN_PROMPTS = [
    (
        "code",
        "Write a Python class for a binary search tree with insert, search and "
        "in-order traversal methods. Include docstrings.",
    ),
    (
        "reasoning",
        "A widget factory makes 240 widgets per hour on line A and 180 per hour "
        "on line B. Line B stops for 20 minutes every 3 hours for maintenance. "
        "How many widgets do both lines make in a 12 hour shift? Show the steps.",
    ),
    (
        "json",
        "Extract the entities from this text as JSON with keys person, company, "
        "location, amount: 'Maria Gonzalez, CFO of Northwind Traders, approved a "
        "1.4 million euro expansion of the Rotterdam warehouse in March 2025.'",
    ),
    (
        "prose",
        "Explain the difference between unified memory architecture and discrete "
        "GPU memory for large language model inference. Write four paragraphs.",
    ),
]

PREFILL_SEED_TEXT = (
    "The unified memory architecture of a modern APU lets the graphics core and "
    "the processor cores share one physical memory pool. This removes the copy "
    "step across the PCI Express bus. The memory bandwidth becomes the limit for "
    "token generation. A larger model needs more bandwidth for each token. "
)


def post(base, path, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_for_health(base, timeout_s):
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as resp:
                if json.load(resp).get("status") == "ok":
                    return True
        except Exception as exc:  # server still loading
            last = str(exc)
        time.sleep(3)
    print(f"server did not become healthy: {last}", file=sys.stderr)
    return False


def templated(base, user_text):
    out = post(base, "/apply-template", {"messages": [{"role": "user", "content": user_text}]}, 60)
    return out["prompt"]


def run_completion(base, prompt, n_predict, timeout):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False,
    }
    t0 = time.time()
    out = post(base, "/completion", payload, timeout)
    wall = time.time() - t0
    t = out.get("timings", {})
    return {
        "wall_s": round(wall, 3),
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_n": t.get("predicted_n"),
        "predicted_ms": t.get("predicted_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
        "content_sha256": hashlib.sha256(out.get("content", "").encode()).hexdigest()[:16],
        "content_head": out.get("content", "")[:80],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8099")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--prefill-repeats", type=int, default=200)
    ap.add_argument("--health-timeout", type=int, default=900)
    args = ap.parse_args()

    if not wait_for_health(args.base, args.health_timeout):
        return 1

    props = post(args.base, "/apply-template", {"messages": [{"role": "user", "content": "hi"}]}, 60)
    warm = run_completion(args.base, props["prompt"], 32, 600)
    print(f"warmup: {warm['predicted_per_second']} tok/s")

    results = []
    for name, text in GEN_PROMPTS:
        prompt = templated(args.base, text)
        r = run_completion(args.base, prompt, args.n_predict, 1800)
        r["name"] = name
        r["kind"] = "generation"
        results.append(r)
        acc = ""
        if r["draft_n"]:
            acc = f" draft {r['draft_n_accepted']}/{r['draft_n']}"
        print(f"{name:10s} pp {r['prompt_per_second']:.2f} t/s  tg {r['predicted_per_second']:.2f} t/s{acc}")

    long_text = PREFILL_SEED_TEXT * args.prefill_repeats + "\nSummarize the text above in one sentence."
    prompt = templated(args.base, long_text)
    r = run_completion(args.base, prompt, 16, 1800)
    r["name"] = "long_prefill"
    r["kind"] = "prefill"
    results.append(r)
    print(f"long_prefill  {r['prompt_n']} tokens  pp {r['prompt_per_second']:.2f} t/s")

    gen = [r for r in results if r["kind"] == "generation"]
    report = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_predict": args.n_predict,
        "summary": {
            "mean_prompt_per_second": round(sum(r["prompt_per_second"] for r in gen) / len(gen), 2),
            "mean_predicted_per_second": round(sum(r["predicted_per_second"] for r in gen) / len(gen), 2),
            "long_prefill_tokens": results[-1]["prompt_n"],
            "long_prefill_per_second": round(results[-1]["prompt_per_second"], 2),
        },
        "results": results,
    }
    draft_total = sum(r["draft_n"] or 0 for r in gen)
    if draft_total:
        accepted = sum(r["draft_n_accepted"] or 0 for r in gen)
        report["summary"]["draft_acceptance_pct"] = round(100.0 * accepted / draft_total, 1)

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
