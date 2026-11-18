# kv-tier-bench

[![CI](https://github.com/d-nyamkhuu/kv-tier-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/d-nyamkhuu/kv-tier-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

When GPU memory fills up, an LLM server throws away cached prompts. When the user comes back, the server can
recompute the prompt, or load the saved cache from somewhere slower. Which is faster? Which is cheaper?

I measured it with vLLM: 1,422 measurements, with the cache in seven places:

- GPU memory and CPU memory
- another VM's memory
- Object Storage, in two classes: Enhanced (faster) and Standard (cheaper)
- a network disk and a shared filesystem

**The answer: usually load it.** Memory (GPU, CPU or another VM's) and Enhanced Object Storage beat recomputing at
every prompt length tested, often by 10–300× for long prompts. Slower storage (the network disk, Standard Object
Storage, the shared filesystem) can lose, mostly on short prompts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/s1-speedup-dark.svg">
  <img alt="Chart: with one request at a time, memory tiers and Object Storage load 10 to 300 times faster than recomputing on long prompts; of these five tiers, only the network disk lost, on short prompts" src="docs/figures/s1-speedup-light.svg">
</picture>

Load time for the longest prompt each model ran:

| Where the cache is | Qwen3.8-27B, 128K tokens | Qwen3-VL-32B, 64K tokens |
|---|---|---|
| GPU memory | 0.15 s | 0.09 s |
| CPU memory | 0.31 s | 0.40 s |
| Another VM's memory | 0.69 s | 1.0 s |
| Object Storage, Enhanced | 1.3 s | 2.3 s |
| Network disk | 6.5 s | 16 s |
| **Recompute** | **29 s** | **26 s** |

All the details are in the full report: **[docs/report.md](docs/report.md)**.

## What I found

### 1. Batching speeds up loading, but not recomputing

Recomputing 8 prompts at once takes 8 times as long as one. One long prompt already keeps the GPU busy. Loading from
a cache is different: with 8 requests at once, most tiers serve 1.2–2.3× more tokens per second, because the reads
overlap. So the more cache misses arrive together, the more loading wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/s2-batching-dark.svg">
  <img alt="Chart: with 8 requests at once, recompute serves the same tokens per second, while most cache tiers serve 1.2 to 2.3 times more" src="docs/figures/s2-batching-light.svg">
</picture>

### 2. Fewer bytes per token make cheap storage pay off

A standard model (Qwen3-8B) stores 144 KiB of cache per token. A hybrid model (Qwen3.5-9B) stores 32 KiB, because
only a quarter of its layers keep a cache. Moving 4.5× more bytes makes slow storage cost more than it saves.

At 16K tokens, most storage tiers save money on the hybrid model, and all of them lose money on the standard one.
The chart assumes $1.80 per GPU-hour, list storage prices, and one hour of storage per prompt. Other prices would
move the break-even.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/s2-savings-16k-dark.svg">
  <img alt="Chart: at 16K tokens, most storage tiers save money on the hybrid model, while all of them cost 25 to 194 percent more on the standard model" src="docs/figures/s2-savings-16k-light.svg">
</picture>

### 3. Over TCP, a small NIXL patch made loading from another VM at least 5× faster

vLLM loads cache from another VM with the NIXL library. These VMs had no RDMA (direct memory access over the
network), so NIXL used plain TCP. Its default settings send each transfer over one TCP connection and receive it on
one thread. A small patch ([scripts/nixl_patch/](scripts/nixl_patch/)) fixes that without rebuilding anything.

With the patch, transfers ran at 23–28 GiB/s and a 128K prompt loaded in 0.69 s. With only the first fix below, it
took 3.45 s, so the full patch is at least 5× faster than the defaults. On a second pair of VMs, the same setup
stopped at 10–12 GiB/s; I didn't find why.

<details>
<summary>What the patch changes</summary>

- **Split each transfer.** NIXL only splits a transfer across workers at 1,024 or more pieces. It first merges a
  prompt's blocks, so a 128K prompt becomes about one piece and uses one TCP connection. Turning off the merge gave
  16 connections, but only 2.3–2.8 GiB/s.
- **Use more receive threads.** Each NIXL agent receives on one thread. The patch stripes each pull across 32 agents.
- **Let idle threads sleep.** The Python `nixl_agent` sets `pthrDelay = 0`, so every progress thread spins at 100% of
  a core and holds the UCX lock. The patch lets them sleep.
- **Send stripes in parallel.** Posting a stripe blocked until it was sent, so stripes ran one after another. The
  patch posts each stripe from its own thread.

The first patch (16 connections) loaded the 128K prompt in 3.45 s. The full patch did it in 0.69 s.

</details>

The [full report](docs/report.md) has every tier at every prompt length, the cost estimate, and how close each tier
gets to its hardware limit.

## Setup

| Model | Attention | Cache per token | Prompt lengths | Requests at once |
|---|---|---|---|---|
| Qwen3.8-27B | hybrid | 64 KiB | 1K–128K | 1 |
| Qwen3-VL-32B | standard | 256 KiB | 1K–64K | 1 |
| Qwen3.5-9B | hybrid | 32 KiB | 4K–128K | 1–16 |
| Qwen3-8B | standard | 144 KiB | 4K–128K | 1–16 |

- **Hybrid models** keep a cache in only some of their layers, so they store fewer bytes per token.
- **Hardware and software.** One RTX PRO 6000 GPU (96 GB) per VM, VMs connected over plain TCP. vLLM v0.34.0, bf16
  weights and cache, text-only prompts.
- **The disk** is a network SSD rated at 2 GiB/s.
- **How each load is measured.** Each prompt is computed once and saved to every tier. Before each read, the faster
  tiers are cleared, so the read must come from the tier under test.
- **What counts.** A measurement counts only if vLLM's own counters show every cached token came from that tier. All
  1,422 passed.
- **Measured vs estimated.** Times are measured. Dollar savings are estimated from them, using $1.80 per GPU-hour and
  list storage prices ([configs/prices.yaml](configs/prices.yaml)).
- **Outputs** were compared with recompute only on small test models. The full runs check where each cached token
  came from, not the generated text.

## Reproduce the analysis

You don't need a GPU. All raw results are committed in [results/](results/).

```bash
uv sync
uv run kvtb sizes                                         # KV bytes/token and linear-attention state per model
uv run kvtb cost --stage s1 --results results/s1.jsonl    # latency, bandwidth and $/1M tokens; also s2
uv run python scripts/export-report-data.py               # rebuild results/report/*.json
uv run python scripts/report-figures.py                   # rebuild docs/figures/*.svg
make lint && make test
```

## Run the benchmark

You need two GPU VMs in the same subnet, with Docker and 300 GiB boot disks. VM A also needs a network disk and an
S3-compatible bucket. Everything runs on VM A unless marked.

```bash
# from your machine: copy the repo to VM A
rsync -a --exclude .venv ./ <user>@<VM A>:kv-tier-bench/

# on VM A, once
sudo mkfs.ext4 /dev/<kv disk> && sudo mkdir -p /mnt/kv && sudo mount /dev/<kv disk> /mnt/kv
ssh-keygen -t ed25519 && ssh-copy-id <user>@<VM B private IP>   # VM A starts vLLM on VM B over ssh
printf 'AWS_ACCESS_KEY_ID=...\nAWS_SECRET_ACCESS_KEY=...\n' > ~/kvtb-s3.env && chmod 600 ~/kvtb-s3.env
curl -LsSf https://astral.sh/uv/install.sh | sh && cd kv-tier-bench && uv sync
export PEER=<user>@<VM B private IP>
./scripts/stage-weights.sh                          # both VMs, in parallel

# check one deployment by hand before the sweep
eval "$(uv run kvtb serve-cmd --stage s1 --model qwen3.8-27b --deploy fs --host-ip "$(hostname -I | awk '{print $1}')")"
./scripts/day1-checks.sh | tee results/day1-fs.txt
docker rm -f kvtb-vllm

# the sweep, inside tmux. Rerun the same command to resume, also on a replacement VM:
# it restores finished points from the bucket first.
tmux new -s kvtb
./scripts/sweep.sh s1
```

`DEPLOYS="fs obj" ./scripts/sweep.sh s1` runs the deployments that need only VM A (`fs` is the disk, `obj` is
Object Storage). Start VM B afterwards for `DEPLOYS=p2p` (another VM's memory). `s1` is one request at a time, and `s2` adds batches.

## Repo layout

```text
docs/report.md        the full results write-up
results/              raw validated runs (.jsonl), fio and VM logs, aggregated report data
src/kv_tier_bench/    the `kvtb` CLI: KV sizing, sweep runner, Prometheus validation, cost model, charts
scripts/              VM setup, resumable sweep, figure generation
scripts/nixl_patch/   the NIXL/UCX TCP fix (32-agent striping, sleeping progress threads)
configs/              test matrices (experiment.yaml) and prices (prices.yaml)
web/                  the KV cache simulator (see below)
```

## Side project: a KV cache simulator

While working on this I also built **[KV Cache Studio](https://d-nyamkhuu.github.io/kv-tier-bench/)**, a browser
simulator. You drag GPUs, RAM, NVMe and object storage into a cluster, then watch chat traffic fill the tiers and
start evicting. Its numbers come from datasheets, not from these measurements. It's a study tool, not part of the
results. Screenshots and details are in **[web/README.md](web/README.md)**.

## License

Apache-2.0
