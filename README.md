# Qwen3.8-27B on AMD Strix Halo: what MTP speculative decoding gives you

Measured numbers for **Qwen3.8-27B** on an **AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151)** with 128 GB of
unified memory. The tests compare MTP self-speculative decoding against plain decoding, across two
quantisations, three context sizes, and four levels of concurrency.

Short answer: MTP makes a single user **2.1x to 2.2x faster**. It makes four parallel users **22% slower**.

All raw data is in [`data/`](data/). All scripts are in [`scripts/`](scripts/). Run them yourself.

---

## The machine

| Item | Value |
|---|---|
| APU | AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151, Radeon 8060S) |
| Memory | 128 GB unified LPDDR5X |
| OS | Ubuntu 26.04 LTS, kernel 7.0.0-29 |
| Driver | Mesa 26.0.3, RADV STRIX_HALO |
| Engine | llama.cpp build 9867 (`152d337fa`), Vulkan backend |
| Model | Qwen3.8-27B, Unsloth GGUF (`UD-Q8_K_XL` 31.5 GB, `UD-Q6_K_XL` 25.9 GB) |
| Server flags | `-ngl 999 -fa on -b 2048 -ub 512 --no-mmap --cache-reuse 256` |

The model is a hybrid. It has 65 blocks, 16 full-attention layers, and SSM layers between them. This
matters for one of the results below.

---

## What MTP is

Qwen3.8-27B ships with an extra small layer, the NextN head. In the GGUF it appears as
`blk.64.nextn.*`, and the metadata key `qwen35.nextn_predict_layers = 1` marks it. llama.cpp uses it
for self-speculative decoding with `--spec-type draft-mtp`. No separate draft model is needed.

Each step works like this:

1. The NextN head cheaply guesses the next few tokens. In these tests it guessed **3.2 tokens** per step.
2. The full 27B model checks all guesses in **one** pass.
3. A guess that matches what the full model would produce is **accepted**. A guess that does not match is
   thrown away.

**Acceptance** is the share of guesses that survive. A real line from the server log:

```
draft acceptance = 0.74262 (176 accepted / 237 generated), mean len = 3.23
```

Reading 26–31 GB of weights is the slow part of decoding. One pass costs about the same whether it
checks one token or four. So if three guesses in four stick, you get three tokens for the price of one.

The full model still decides every token that reaches the user. A rejected guess costs time, never
correctness.

---

## Method

Each test sends one request at a time, unless stated otherwise. Sampling is greedy (`temperature 0`,
`top_k 1`). Each generation prompt produces 256 tokens. Four prompt types cover code, reasoning, JSON
extraction, and prose. Prefill is measured on a separate 10,863-token prompt.

Prompt caching is off (`cache_prompt: false`), so every measurement starts cold.

One warning about reproducibility: **this server is not bit-deterministic.** The same greedy prompt
sent twice to the same server returns two different outputs. That is normal for batched GPU inference,
and it happens with MTP off as well. Do not use output equality to test whether speculation is lossless.

---

## Result 1: MTP on and off, one request at a time

Q8 quant, 131k context.

| Prompt type | No MTP | MTP | Speedup | Acceptance |
|---|---|---|---|---|
| Code | 7.24 tok/s | 16.46 tok/s | 2.27x | 74.3% |
| JSON extraction | 7.23 tok/s | 16.18 tok/s | 2.24x | 73.2% |
| Reasoning | 7.23 tok/s | 15.83 tok/s | 2.19x | 71.2% |
| Prose | 7.23 tok/s | 12.72 tok/s | 1.76x | 50.8% |
| **Mean** | **7.23 tok/s** | **15.29 tok/s** | **2.11x** | 66.4% |

Acceptance predicts the speedup. Code drafts well, because the next token is often obvious — a closing
bracket, a repeated identifier. Prose drafts badly, because word choice is genuinely open.

Prefill pays a small price for the extra head:

| Test | No MTP | MTP | Change |
|---|---|---|---|
| 10,863-token prompt | 262.3 tok/s | 251.2 tok/s | −4.2% |
| Short prompts (mean) | 133.6 tok/s | 123.2 tok/s | −7.8% |

---

## Result 2: quant and context, 12 configurations

Two quants, MTP on and off, three context sizes. One request at a time.

| Configuration | Generation | Prefill 10.9k | Prefill short | Acceptance | Load |
|---|---|---|---|---|---|
| **Q6 + MTP, 16k** | **18.72 tok/s** | 246.0 | 131.0 | 65.4% | 6.0 s |
| **Q6 + MTP, 50k** | **18.72 tok/s** | 210.2 | 123.0 | 65.4% | 6.0 s |
| **Q6 + MTP, 250k** | **18.67 tok/s** | 209.7 | 122.3 | 65.4% | 10.0 s |
| Q8 + MTP, 16k | 15.20 tok/s | 249.8 | 124.3 | 65.8% | 6.0 s |
| Q8 + MTP, 50k | 15.19 tok/s | 213.4 | 114.7 | 65.8% | 8.0 s |
| Q8 + MTP, 250k | 15.15 tok/s | 213.6 | 114.6 | 65.8% | 10.0 s |
| Q6, no MTP, 16k | 8.44 tok/s | 257.1 | 141.0 | — | 6.0 s |
| Q6, no MTP, 50k | 8.43 tok/s | 218.5 | 132.9 | — | 6.0 s |
| Q6, no MTP, 250k | 8.43 tok/s | 217.8 | 132.2 | — | 8.0 s |
| Q8, no MTP, 16k | 7.24 tok/s | **262.3** | 133.5 | — | 6.0 s |
| Q8, no MTP, 50k | 7.24 tok/s | 220.9 | 123.2 | — | 6.0 s |
| Q8, no MTP, 250k | 7.24 tok/s | 221.4 | 123.3 | — | 10.0 s |

Context sizes are 16384, 51200, and 256000 tokens. Speeds are in tokens per second.

### Three things this shows

**Context size does not change generation speed.** From 16k to 250k the difference stays under 0.3%.
The hybrid attention design keeps decode flat. A 250k entry costs nothing while you use it for short
chats.

**Context size does change prefill.** 16k prefills at 246–262 tok/s. Both 50k and 250k sit at
210–221 tok/s. So the step from 16k to 50k costs about 15%, and the step from 50k to 250k is free.

**Q6 gains more than its size.** The Q6 file is 18% smaller than Q8, but it decodes 17% faster without
MTP and 23% faster with it. Together, Q6 with MTP reaches 2.58x the speed of Q8 without MTP.

---

## Result 3: concurrency, where MTP turns bad

This is the result that changes how you configure the server. Q8 quant, four server slots, each request
generating 256 tokens.

### Total throughput, all requests together

| Concurrent requests | No MTP | MTP | Ratio |
|---|---|---|---|
| 1 | 7.10 tok/s | **15.53 tok/s** | 2.19x |
| 2 | 13.01 tok/s | **16.63 tok/s** | 1.28x |
| 3 | 17.52 tok/s | 18.15 tok/s | 1.04x |
| 4 | **21.75 tok/s** | 16.94 tok/s | **0.78x** |

### Speed felt by one user

| Concurrent requests | No MTP | MTP | Ratio |
|---|---|---|---|
| 1 | 7.23 tok/s | **16.22 tok/s** | 2.24x |
| 2 | 6.79 tok/s | **8.88 tok/s** | 1.31x |
| 3 | 6.48 tok/s | 6.78 tok/s | 1.05x |
| 4 | 6.16 tok/s | 4.97 tok/s | 0.81x |

To finish four parallel requests, the plain server needed 45.1 s. The MTP server needed 58.4 s.

### Why it flips

Acceptance stays high the whole time: 72.9%, 70.8%, 76.8%, and 67.5% at one to four requests. Drafting
does not get worse. What changes is the spare compute.

With one request the GPU idles while it waits for 31 GB of weight reads per token. MTP fills that idle
time for free. Each added request reuses the same weight read for another token, so plain throughput
climbs almost linearly: 7.1, 13.0, 17.5, 21.8. By four requests the GPU has no idle time left. The 33%
of drafted tokens that get discarded now come straight out of real work.

Note that MTP throughput is nearly flat across the whole range: 15.5, 16.6, 18.2, 16.9. It is already
saturated at a single request.

**The crossover is three concurrent requests.**

---

## How to enable it

The model file must carry the NextN layer. Both Unsloth quants tested here do. Check before you start:

```bash
strings -n 8 model.gguf | grep nextn | head
# blk.64.nextn.eh_proj.weight
# blk.64.nextn.enorm.weight
# ...
```

You can check a file on Hugging Face without downloading all of it. The tensor names sit in the header:

```bash
curl -sL -r 0-40000000 "https://huggingface.co/<repo>/resolve/main/<file>.gguf" -o head.bin
strings -n 8 head.bin | grep nextn
```

Then add one flag to llama-server:

```
llama-server -m Qwen3.8-27B-UD-Q6_K_XL.gguf \
  -ngl 999 -fa on -c 51200 -b 2048 -ub 512 --no-mmap \
  --cache-reuse 256 \
  --spec-type draft-mtp \
  --jinja
```

Defaults used here: `--spec-draft-n-max 3` and `--spec-draft-p-min 0.00`. Neither was tuned.

### Suggested setup

| Use | Configuration |
|---|---|
| Interactive chat and coding | Q6 + MTP, 50k context |
| Long documents | Q6 + MTP, 250k context — same speed |
| Short prompts, fast first token | Q6 + MTP, 16k context |
| Parallel batch jobs | No MTP |

If you serve both interactive and batch work, define two entries that point at the same GGUF, one with
the flag and one without, and pick per job.

---

## What this does not measure

- **Quality.** Every number here is speed. Q6 was not compared against Q8 for output quality, and MTP
  was not verified as lossless. Speculative decoding should not change what the full model produces,
  but this repository does not prove it. Use perplexity or KLD for that.
- **Tuning.** `--spec-draft-n-max` and `--spec-draft-p-min` stayed at their defaults.
- **Other backends.** Vulkan only. ROCm/HIP was not tested.
- **Long-context decode.** Generation was measured with short prompts. A 200k-token conversation may
  behave differently.
- **Batch sizes above four.** The server ran with four slots.

---

## Reproduce

The scripts need only Python 3 and a running `llama-server`.

```bash
# 1. MTP on or off, one request at a time
python3 scripts/mtp_bench.py --base http://127.0.0.1:8099 --label mtp --out mtp.json

# 2. Concurrency sweep
python3 scripts/conc_bench.py --base http://127.0.0.1:8099 --label mtp --out conc.json --levels 1,2,3,4

# 3. Every entry in a llama-swap config, started and stopped one by one
python3 scripts/bench12.py --config llama-swap-config.yaml --out bench12.json
```

`bench12.py` reads a llama-swap YAML file, starts each entry with its exact command line, benchmarks it,
and stops it again. That way the numbers describe the configuration you actually deploy.

### Data files

| File | Contents |
|---|---|
| `data/baseline.json` | Q8, no MTP, single request |
| `data/mtp.json` | Q8, MTP, single request |
| `data/conc_baseline.json`, `data/conc_baseline_c3.json` | No MTP at 1, 2, 3, 4 requests |
| `data/conc_mtp.json`, `data/conc_mtp_c3.json` | MTP at 1, 2, 3, 4 requests |
| `data/bench12.json` | All 12 configurations, with per-prompt detail |

---

## Licence

MIT for the scripts and the text. The model weights keep their own licence (Apache 2.0, from Qwen).
