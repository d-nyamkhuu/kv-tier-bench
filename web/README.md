# KV Cache Studio

**[Open it in the browser →](https://d-nyamkhuu.github.io/kv-tier-bench/)**

An interactive simulator of KV-cache tiering in LLM serving. You build a cluster out of GPUs, host RAM, NVMe and
shared storage, and pick a model and a network fabric. Then you watch multi-turn chat traffic fill GPU memory,
spill down the tiers and start evicting.

It is a side project of [kv-tier-bench](../README.md), built while learning how KV-cache tiers behave. It is not
part of the benchmark's results:

- **Theoretical, not measured.** Every bandwidth, capacity and latency comes from a datasheet, listed in
  [js/catalog.js](js/catalog.js). The simulator isn't calibrated against the benchmark's measurements.
- **Latency and capacity only.** It doesn't model cost.
- **Zero dependencies.** Plain HTML, CSS and ES modules, with no build step and no framework.

## Screenshots

<img alt="KV Cache Studio running the Host RAM Spillover scenario after 60 simulated minutes" src="../docs/figures/sim-screenshot-ram-spillover.png">

*Host RAM Spillover after 60 simulated minutes. Qwen3-32B in BF16 runs on 2× H100 with 256 GB of host RAM. Both the
GPU and RAM are full, so 16% of prompt tokens are now recomputed after eviction, at about 480 ms each.*

<img alt="Two-node cluster over 100GbE where follow-up turns read their prefix from the other node" src="../docs/figures/sim-screenshot-eth-vs-ib.png">

*Ethernet vs InfiniBand. Llama-3.1-70B runs on two nodes over 100GbE. Round-robin routing sends follow-up turns to
the other node, so 19% of prompt tokens cross the fabric, at about 176 ms per read. The scenario's one-click
experiment upgrades the fabric to InfiniBand XDR 800G.*

<img alt="Four-tier cascade from GPU to RAM to NVMe to S3 Express on Qwen3-235B" src="../docs/figures/sim-screenshot-cascade.png">

*4-Tier Cascade after 70 simulated minutes. Qwen3-235B-A22B runs on 2× (2× B300). Every tier is full, from GPU
through RAM and NVMe to a 1 TB S3 Express store, and most hits now come from the shared store.*

## What you can do

- **Build a cluster.** Drag compute nodes, GPUs and storage from the palette onto the canvas. You can also click any
  object to inspect it or change its capacity while the simulation runs.
  - **GPUs:** H100, H200, B200, B300, GB200 and VR200.
  - **Memory and storage:** host RAM, NVMe Gen5, a 4× NVMe GDS array, BlueField-4 ICMS flash, S3 Standard,
    S3 Express and a parallel filesystem.
- **Switch the fabric** between 10/100/400 GbE, InfiniBand NDR 400G and XDR 800G, and NVLink 5 or NVLink 6 NVL72
  racks. The peer read times react right away.
- **Pick from 17 models.** They cover dense and MoE GQA, MLA, sliding-window, and hybrid linear attention. They range
  from Qwen3-8B to Kimi K3, at BF16, FP8 or FP4.
- **Shape the traffic:**
  - request rate, turns per chat, time between turns, and tokens per turn;
  - round-robin or cache-aware routing;
  - an optional system prompt shared by many chats.
- **Read the math.** The *Study Material* drawer shows the formulas behind each number, filled in with the current
  values, next to a live request log.

### Guided scenarios

Each scenario sets up a baseline and offers a one-click experiment that changes one thing:

| # | Scenario | Setup | The experiment |
|---|---|---|---|
| 1 | Host RAM Spillover | Qwen3-32B BF16, 2× H100, GPU → host RAM | Switch to FP8 |
| 2 | GPU Eviction Cliff | Qwen3-8B BF16, 1× H100, no RAM offload | Add 256 GB of RAM |
| 3 | Ethernet vs InfiniBand | Llama-3.1-70B, 2 nodes over 100GbE | Upgrade to IB XDR 800G |
| 4 | Agentic NVFP4 | Nemotron 3 Ultra (NVFP4), 3× (4× B200), cache-aware routing, shared system prompt | Switch to round-robin |
| 5 | DeepSeek PP=2 → FP4 | DeepSeek-V3 (FP8, MLA), 4× (2× B300), pipeline parallelism | Quantize to NVFP4 |
| 6 | Rubin NVLink 6 | MiniMax-M3, 3× (4× VR200), peer HBM over NVLink 6 | Drop to 100GbE |
| 7 | 4-Tier Cascade | Qwen3-235B-A22B, 2× (2× B300), GPU → RAM → NVMe → S3 Express | Upgrade to BF-4 ICMS |

## How it works

| File | What it does |
|---|---|
| [js/engine.js](js/engine.js) | A seeded, deterministic discrete-event simulator with no DOM code |
| [js/physics.js](js/physics.js) | The closed-form math: KV bytes per token, TP/PP packing, capacity, transfer and recompute time |
| [js/catalog.js](js/catalog.js) | Datasheet specs for GPUs, storage, fabrics and models, plus the scenarios |
| [js/iso-renderer.js](js/iso-renderer.js), [js/drag-drop.js](js/drag-drop.js), [js/app.js](js/app.js) | The isometric SVG canvas, drag and drop, and the UI |

The engine models these behaviours:

- **Inclusive write-through tiers.** Every block written to GPU HBM is also written through to host RAM, local NVMe
  and shared storage. A block is truly evicted, and has to be recomputed, only once its last copy leaves every tier.
- **Causal prefix lookup.** Blocks are 512 tokens. A lookup walks the prefix and stops at the first miss. LRU evicts
  from the tail, so a conversation's root block stays most recently used.
- **Hybrid models.** For hybrid linear-attention models, each sequence keeps a fixed-size recurrent checkpoint
  alongside its paged KV blocks.
- **Contention.** Peer fabric traffic contends in both directions, and S3 or shared storage gets its own NIC lane.
  Each GPU queue is unbounded, so recompute waits behind queued work, and an overload shows up as longer miss
  times.
- **Rolling metrics** over 30 simulated minutes:
  - the share of prompt tokens served by each tier or recomputed;
  - the average cache read time, both alone and including GPU queueing and recompute on a miss;
  - GPU load over the last 5 simulated minutes.

Two charts computed with the simulator's own catalog and math
([scripts/sim-figures.py](../scripts/sim-figures.py)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/figures/sim-kv-architecture-scaling-dark.svg">
  <img alt="Bar chart: a 128K-token request's KV cache is 18 to 40 GiB with standard attention and 0.1 to 8 GiB with newer attention designs" src="../docs/figures/sim-kv-architecture-scaling-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/figures/sim-recompute-vs-fetch-dark.svg">
  <img alt="Line chart: fetching a Llama-3.1-70B cache from RAM, NVMe, S3 Express or another node beats recomputing it at every length, except over 10GbE" src="../docs/figures/sim-recompute-vs-fetch-light.svg">
</picture>

## Run it locally

From the repo root, start a local server and open http://localhost:8000:

```bash
python -m http.server -d web
```

Run the tests. They cover the physics formulas, the engine and the UI wiring:

```bash
node --test "web/test/*.test.js"
```

Every push to `main` runs the tests and publishes `web/` to GitHub Pages
([.github/workflows/pages.yml](../.github/workflows/pages.yml)).
