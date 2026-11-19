# KV Tier Bench: full results

When an LLM server runs out of GPU memory, it drops cached prompts. This report measures how long vLLM takes to load
a cached prompt back from each storage tier, and whether that beats recomputing it.

Raw results: [results/s1.jsonl](../results/s1.jsonl), [results/s2.jsonl](../results/s2.jsonl). The tables behind every figure: [results/report/](../results/report/).

## The short version

- **Loading usually beats recomputing.** A 64K-token prompt took 26 s to recompute and 1.0 s to load from another
  VM's memory. Memory tiers and Object Storage (Enhanced) won at every length tested.
- **Slow storage can lose, mostly on short prompts.** On Qwen3-8B, which stores 144 KiB per token, the network
  disk, Standard Object Storage and the shared filesystem were slower than recomputing on short prompts.
- **Batching helps loading, not recomputing.** Recomputing 8 prompts takes 8 times as long as one. Loading 8 at once
  is 1.2–2.3× faster per token on most tiers.
- **Fewer bytes per token make storage pay off.** Qwen3-8B stores 3.6–4.5× more bytes per token than Qwen3.5-9B. At
  these prices, Object Storage saves money on it only from about 32K tokens, and the disk from 64K–128K.
- **Over TCP, NIXL needs a patch.** A small patch lifted pulls from another VM to 23–28 GiB/s
  ([details](../README.md#3-over-tcp-a-small-nixl-patch-made-loading-from-another-vm-at-least-5-faster)).

## Setup

| Model | Attention | Cache per token | Prompt lengths | Requests at once |
|---|---|---|---|---|
| Qwen3.8-27B | hybrid | 64 KiB | 1K–128K | 1 |
| Qwen3-VL-32B | standard | 256 KiB | 1K–64K | 1 |
| Qwen3.5-9B | hybrid | 32 KiB | 4K–128K | 1–16 |
| Qwen3-8B | standard | 144 KiB | 4K–128K | 1–16 |

Each VM has one RTX PRO 6000 GPU (96 GB). VMs talk over plain TCP, with no RDMA. vLLM v0.34.0, bf16 weights and
cache.

Where each tier keeps the cache:
- **GPU and CPU memory:** vLLM's own prefix cache and its CPU tier.
- **Another VM's memory:** a second GPU VM's CPU memory, read over TCP with NIXL.
- **Object Storage:** a bucket near the VMs, Enhanced or Standard class.
- **Network disk:** a network SSD rated at 2 GiB/s.
- **Shared filesystem:** a 1 TiB network filesystem.

A measurement counts only if vLLM's own counters show that every cached token came from the tier under test. All
1,422 measurements passed.

## One request at a time

**Recomputing a long prompt takes 26–29 s. Loading it from any memory tier takes 1 s or less.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/s1-load-time-dark.svg">
  <img alt="Chart: recompute time grows fastest with prompt length, reaching 26 to 29 seconds; memory tiers load in 1 second or less" src="figures/s1-load-time-light.svg">
</picture>

*Median of 5 reads per point; recompute measured once per length.*

The longest prompt each model ran. "Saved" is the estimated cost saving against recomputing.

| Where the cache is | Qwen3.8-27B, 128K: time | Saved | Qwen3-VL-32B, 64K: time | Saved |
|---|---|---|---|---|
| GPU memory | 0.15 s | 99% | 0.09 s | 100% |
| CPU memory | 0.31 s | 99% | 0.40 s | 98% |
| Another VM's memory | 0.69 s | 98% | 1.0 s | 96% |
| Object Storage, Enhanced | 1.3 s | 87% | 2.3 s | 72% |
| Network disk | 6.5 s | 74% | 16 s | 28% |
| **Recompute** | **29 s** | | **26 s** | |

- **Only the disk lost here.** On Qwen3-VL-32B, which stores 4× more bytes per token, the disk was slower than
  recomputing up to 16K tokens. At 32K it was faster, but still cost slightly more (−3%).
- **Top speeds:** another VM's memory up to 28 GiB/s, Object Storage up to 10 GiB/s, the disk 1.0–1.4 GiB/s.
- **Qwen3-VL-32B stops at 64K tokens.** A 128K prompt needs about 32 GiB of cache, and only about 25 GB is free
  next to its weights.

## Many requests at once

**Recomputing gets no faster with batching. Loading from a cache does.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/s2-batching-dark.svg">
  <img alt="Chart: with 8 requests at once, recompute serves the same tokens per second, while most cache tiers serve 1.2 to 2.3 times more" src="figures/s2-batching-light.svg">
</picture>

*Median of 3 batches. Qwen3-8B's largest batch at 32K that fits in GPU memory is 8, so both panels use 8.*

- **Recompute** serves about 14K tokens/s on Qwen3-8B and 20K on Qwen3.5-9B, at every batch size.
- **Another VM's memory** gains on both models. On Qwen3.5-9B it goes from 172K to 348K tokens/s between 1 and 16
  requests.
- **Object Storage, Enhanced** gains only 1.2–1.4×, but starts fast.
- **The disk** stops at about 2 GiB/s, its rated limit.
- **Object Storage, Standard** gets slower with bigger batches on Qwen3-8B (2.3 to 1.5 GiB/s), and on Qwen3.5-9B at
  16 requests.

### When storage saves money

**On the standard model, storage tiers lose money on short prompts. On the hybrid model, almost everything
saves.**

The cost estimate charges the GPU at $1.80 an hour for the load time, plus one hour of storage for each prompt. It
compares that with the GPU time to recompute the same batch. Other prices would move the break-even points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/s2-savings-dark.svg">
  <img alt="Heatmap: estimated saving against recompute for each tier, prompt length and batch size; on Qwen3-8B the storage tiers lose money on short prompts" src="figures/s2-savings-light.svg">
</picture>

*Missing cells are batches that don't fit in GPU memory.*

- On Qwen3-8B, Object Storage (Enhanced) is faster than recomputing from 4K tokens, but saves money only from 32K.
  The disk is faster from 64K and saves from 128K. With 2 or more requests, both happen one step earlier
  (32K and 64K). In between, an hour of storage costs more than the GPU time saved. A prompt read more than once an
  hour would come out ahead.
- One cell is noise: another VM's memory at 4K × 1 on Qwen3-8B (18%). Its three batches took 0.09, 0.16 and 0.28 s.

One 128K prompt:

| Where the cache is | Storage price, $/GiB-month | Qwen3-8B: time | Saved | Qwen3.5-9B: time | Saved |
|---|---|---|---|---|---|
| GPU memory | in the VM price | 0.14 s | 99% | 0.12 s | 99% |
| CPU memory | in the VM price | 0.50 s | 98% | 0.21 s | 98% |
| Another VM's memory | in the VM price | 2.1 s | 90% | 0.66 s | 93% |
| Object Storage, Enhanced | 0.11 | 3.5 s | 58% | 1.2 s | 73% |
| Object Storage, Standard | 0.0147 | 11 s | 47% | 2.0 s | 76% |
| Network disk | 0.053 | 13 s | 28% | 2.5 s | 66% |
| Shared filesystem | 0.08 | 37 s | −91% | 8.1 s | 1% |
| **Recompute** | | **22 s** | | **9.1 s** | |

This counts CPU memory and the other VM's memory as free, because those VMs run anyway.

## How close to the hardware limit

**CPU memory gets 88% of PCIe 5.0. Another VM's memory loses a third of its network speed.**

Speeds for one request, from fitting each tier's load time, minus a GPU hit at the same length, as fixed time +
bytes ÷ speed (R² 0.998–1.000):

| Tier | Extra fixed time over a GPU hit | Speed |
|---|---|---|
| CPU memory | +4 ms | 52 GiB/s (88% of PCIe 5.0 x16 [^pcie]) |
| Another VM's memory | +11–13 ms | 15–18 GiB/s; the network pull alone 23–28 GiB/s |
| Object Storage, Enhanced | +32–39 ms | 7.3–7.5 GiB/s |
| Network disk | +10–16 ms | 1.0–1.3 GiB/s (50–64% of its rated 2 GiB/s) |

- **Fixed costs are vLLM's, not the tiers'.** A GPU hit takes 48–58 ms for a short prompt on Qwen3.8-27B and
  Qwen3-VL-32B. The tiers add only 4–39 ms. The time outside the engine (the HTTP hop and request parsing) also grows
  about 0.7 ms per 1,000 prompt tokens, to 93 ms at 128K.
- **CPU memory gets 52 GiB/s on both models.** That's the copy into GPU memory, the last step of every tier.
- **Another VM's memory: the pull and the copy run one after the other.** On Qwen3-VL-32B at 64K, 0.09 s GPU hit +
  0.31 s copy + 0.58 s pull = 0.98 s, against 1.00 s measured. Overlapping them is the next thing to try.
- **The disk reaches its limit with batches.** One read gets 50–64% of 2 GiB/s. Several reads reach 2.0–2.3 GiB/s.
- **Object Storage (Enhanced)** reached 7–10 GiB/s. This run didn't find its limit.

[^pcie]: PCIe 5.0 runs 32 GT/s per lane with 128b/130b encoding: 16 lanes × 32 GT/s ÷ 8 × 128/130 ≈ 63 GB/s (58.7 GiB/s) each way, before protocol overhead.

## How it was measured

- **One prefill per prompt length.** Each prompt is computed once, and vLLM saves it to every tier. Before each read,
  the faster tiers are cleared, so the read must come from the tier under test.
- **Batches.** A batch's prompts are saved one at a time, then all read at once. The baseline is recomputing the same
  batch.
- **Validity.** A batch counts only if vLLM's counters show every cached token came from the tier under test.
- **Measured vs estimated.** Times and speeds are measured. Savings are estimated:
  - GPU at $1.80 an hour;
  - each prompt stored for one hour per read;
  - storage billed on bytes used (cache plus linear-attention state: 74.8 MiB on Qwen3.8-27B, 25.1 MiB on
    Qwen3.5-9B);
  - Standard Object Storage request fees ($0.0034 per 1,000 writes) left out.

  Prices are list prices, in [configs/prices.yaml](../configs/prices.yaml).
- **Speeds.** One-request speeds are one transfer. Batch speeds are the whole batch, end to end, including the copy
  into GPU memory. The two are not directly comparable.

## Checks

- **One excluded disk run.** The first disk run on Qwen3.5-9B sometimes read 3.1–3.8 GiB/s, above the disk's limit,
  so a cache probably helped. It is kept apart in [results/s2-fs-nrd-disk.jsonl](../results/s2-fs-nrd-disk.jsonl)
  and not used. One batch in the kept run (Qwen3.5-9B, 16K × 4) also read 3.5 GiB/s. That point's median is
  2.6 GiB/s, and no result here depends on it.

## Limits

- **TCP only.** There was no RDMA. RDMA would change the remote tiers most.
- **One kind of traffic.** No other requests ran during the loads, and no GPU was bigger than 96 GB.
- **Output checks.** Outputs were compared with recompute only on small test models. The full runs check where each
  cached token came from, not the generated text.

## Reproduce

```bash
uv run kvtb cost --stage s2 --results results/s2.jsonl      # cost table, one row per point
uv run python scripts/export-report-data.py                 # results/report/*.json
uv run python scripts/report-figures.py                     # docs/figures/*.svg
```

Running the benchmark itself is in the [README](../README.md#run-the-benchmark).
