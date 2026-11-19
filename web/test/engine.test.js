import assert from "node:assert/strict";
import { test } from "node:test";

import { MODELS, SCENARIOS } from "../js/catalog.js";
import { KVClusterSim, LRUStore } from "../js/engine.js";

test("LRUStore evicts oldest unpinned blocks in O(1) order while protecting pinned active blocks", () => {
  const lru = new LRUStore(300);
  assert.deepEqual(lru.put({ id: "a", bytes: 100, tokens: 512 }), []);
  assert.deepEqual(lru.put({ id: "b", bytes: 100, tokens: 512 }), []);
  assert.deepEqual(lru.put({ id: "c", bytes: 100, tokens: 512 }), []);
  lru.pin("b"); // protect b even though it is oldest after touching a
  lru.touch("a"); // order oldest->newest: b (pinned), c, a

  const ev1 = lru.put({ id: "d", bytes: 100, tokens: 512 });
  assert.deepEqual(ev1.map((x) => x.id), ["c"], "Pinned oldest block 'b' survived; unpinned 'c' evicted");
  lru.unpin("b");

  const ev2 = lru.resize(150);
  assert.deepEqual(ev2.map((x) => x.id), ["b", "a"]);
  assert.deepEqual(lru.keysOldestFirst(), ["d"]);
  assert.equal(lru.usedBytes, 100);
});

test("exclusive cascading LRU fills GPU -> spills to RAM -> NVMe -> Shared -> Evicts without exceeding tier limits", () => {
  const sc = SCENARIOS.find((s) => s.id === "full-cascade");
  const sim = new KVClusterSim({
    topology: sc.topology,
    modelId: sc.modelId,
    precision: sc.precision,
    workload: sc.workload,
    seed: 7,
  });

  // Run 60 simulated minutes: the preset stays below GPU capacity, so the cascade fills gradually
  sim.fastForward(3600);
  const snap = sim.getSnapshot();

  // All 4 tiers must stay strictly within capacity
  assert.ok(snap.usedBytes.gpu <= snap.capacity.bytes.gpu);
  assert.ok(snap.usedBytes.ram <= snap.capacity.bytes.ram);
  assert.ok(snap.usedBytes.nvme <= snap.capacity.bytes.nvme);
  assert.ok(snap.usedBytes.shared <= snap.capacity.bytes.shared);

  // Every cascade stage must have triggered within 60 minutes of load
  assert.ok(snap.spills.gpuToRam > 0, "GPU spilled to Host RAM");
  assert.ok(snap.spills.ramToNvme > 0, "Host RAM spilled to Local NVMe");
  assert.ok(snap.spills.toShared > 0, "Local NVMe spilled to Shared Storage");
  assert.ok(snap.evictedTokens > 0, "Deepest tier overflowed and evicted old cache blocks");
  assert.ok(snap.avgCacheReadMs > 0);
  assert.ok(snap.avgEffectivePrefixMs >= snap.avgCacheReadMs);
});

test("switching network fabric from Ethernet 100G -> InfiniBand XDR 800G -> NVLink 72 lowers average cache read time", () => {
  const baseNodes = [
    { id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
    { id: "n2", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
  ];
  const workload = { requestRatePerMin: 240, avgTurns: 8, thinkTimeS: 25, tokensPerTurn: 2048, routing: "round-robin" };

  const runFabric = (fabricId) => {
    const sim = new KVClusterSim({
      topology: { fabricId, shared: null, nodes: baseNodes },
      modelId: "qwen3-32b",
      precision: "bf16",
      workload,
      seed: 19,
    });
    sim.fastForward(240);
    return sim.getSnapshot();
  };

  const eth = runFabric("eth-100g");
  const ib = runFabric("ib-xdr-800g");
  const nvl = runFabric("nvl72-5");

  assert.ok(eth.tokenShare.peer > 0.1, "Ethernet run has cross-node peer hits");
  assert.ok(ib.tokenShare.peer > 0.1, "InfiniBand run has cross-node peer hits");
  assert.ok(nvl.tokenShare["peer-nvl"] > 0.2, "NVLink 72 run hits peer GPU HBM directly over NVSwitch");

  assert.ok(
    ib.avgCacheReadMs < eth.avgCacheReadMs,
    `IB XDR avg read (${ib.avgCacheReadMs.toFixed(2)} ms) < Ethernet 100G (${eth.avgCacheReadMs.toFixed(2)} ms)`,
  );
  assert.ok(
    nvl.avgCacheReadMs < ib.avgCacheReadMs,
    `NVLink 72 avg read (${nvl.avgCacheReadMs.toFixed(2)} ms) < IB XDR (${ib.avgCacheReadMs.toFixed(2)} ms)`,
  );
});

test("adding GPUs and Host RAM increases total token capacity and reduces evictions under identical traffic", () => {
  const workload = { requestRatePerMin: 200, avgTurns: 7, thinkTimeS: 40, tokensPerTurn: 2048, routing: "round-robin" };

  const tiny = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: null }] },
    modelId: "qwen3-8b",
    precision: "bf16",
    workload,
    seed: 11,
  });
  tiny.fastForward(300);
  const sTiny = tiny.getSnapshot();

  const upgraded = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null }] },
    modelId: "qwen3-8b",
    precision: "bf16",
    workload,
    seed: 11,
  });
  upgraded.fastForward(300);
  const sUp = upgraded.getSnapshot();

  assert.ok(sUp.capacity.tokens.total > sTiny.capacity.tokens.total * 4);
  assert.ok(sTiny.evictedTokens > 0, "Single H100 without RAM evicts blocks");
  assert.ok(sUp.evictedTokens < sTiny.evictedTokens, "Upgraded node evicts far fewer tokens");
  assert.ok(sUp.hitRate > sTiny.hitRate, "Upgraded node achieves higher prefix hit rate");
});

test("live hot-editing topology shrinks/grows tiers safely and populates newly attached NVMe via write-through", () => {
  const sim = new KVClusterSim({
    topology: {
      fabricId: "eth-100g",
      shared: null,
      nodes: [{ id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null }],
    },
    modelId: "qwen3-32b",
    precision: "bf16",
    workload: { requestRatePerMin: 200, avgTurns: 6, thinkTimeS: 30, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 3,
  });
  sim.fastForward(180);
  const before = sim.getSnapshot();
  assert.ok(before.usedBytes.ram > 0, "RAM mirrors written blocks before shrink");

  // Hot-shrink RAM from 256 GB down to 128 GB while attaching a 512 GB Local NVMe tier
  sim.updateTopology({
    fabricId: "eth-100g",
    shared: null,
    nodes: [{ id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 128, nvme: { tierId: "nvme-gen5", capacityGB: 512 } }],
  });
  assert.ok(sim.getSnapshot().usedBytes.ram <= sim.getSnapshot().capacity.bytes.ram);
  sim.fastForward(60);
  const after = sim.getSnapshot();
  assert.ok(after.usedBytes.ram <= after.capacity.bytes.ram);
  assert.ok(after.usedBytes.nvme > 0, "Newly attached NVMe populates via async write-through");
});

test("reverse-order prefix LRU preserves root blocks longer than tails and hybrid fixed state adds transfer time", () => {
  // 1. Reverse-order prefix LRU: root block b0 is more recently used than tail block b3
  const sim = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: null }] },
    modelId: "qwen3-8b",
    precision: "bf16",
    workload: { requestRatePerMin: 60, avgTurns: 4, thinkTimeS: 5, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 9,
  });
  sim.stepNextRequest();
  const keys = sim.nodeStores[0].gpuReplicas[0].keysOldestFirst();
  assert.ok(keys.length >= 4);
  assert.ok(keys[keys.length - 1].endsWith(":b0"), `Prefix root block b0 stays MRU (got ${keys[keys.length - 1]})`);

  // 2. Hybrid model (Qwen3.8-27B) includes its 74.8 MiB fixed recurrent state when restoring from RAM
  const hyb = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 256, nvme: null }] },
    modelId: "qwen3.8-27b",
    precision: "bf16",
    workload: { requestRatePerMin: 300, avgTurns: 8, thinkTimeS: 35, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 5,
  });
  hyb.fastForward(240);
  const hSnap = hyb.getSnapshot();
  assert.ok(hSnap.tierAvgMs.ram != null && hSnap.tierAvgMs.ram > 3.0, `Hybrid RAM restore charges the recurrent state (${hSnap.tierAvgMs.ram?.toFixed(2)} ms)`);
});

test("all guided study scenarios and their one-click experiments fit cleanly and simulate without warnings", () => {
  assert.equal(SCENARIOS.length, 7);
  const modelIds = new Set(SCENARIOS.map((s) => s.modelId));
  assert.equal(modelIds.size, SCENARIOS.length, "Every guided scenario should showcase a distinct model");

  for (const sc of SCENARIOS) {
    const sim = new KVClusterSim({
      topology: sc.topology,
      modelId: sc.modelId,
      precision: sc.precision,
      workload: sc.workload,
      seed: 42,
    });
    assert.equal(sim.capacity.fits, true, `Scenario ${sc.id} fits its model`);
    assert.equal(sim.capacity.sizingWarning, null, `Scenario ${sc.id} baseline has no sizing warning (${sim.capacity.sizingWarning})`);
    assert.ok(sim.capacity.tokens.total > 0, `Scenario ${sc.id} has positive KV token capacity`);
    sim.fastForward(900);
    const snap = sim.getSnapshot();
    assert.ok(snap.requestsTotal > 50, `Scenario ${sc.id} processed requests`);
    assert.ok(snap.followUpRequests > 20, `Scenario ${sc.id} processed follow-up turns`);
    assert.ok(Number.isFinite(snap.avgEffectivePrefixMs), `Scenario ${sc.id} has finite prefix latency`);

    // Verify each scenario's one-click experiment patch also fits cleanly without warnings
    assert.ok(sc.experiment?.label && sc.experiment?.resultPrompt, `Scenario ${sc.id} defines an experiment`);
    const p = sc.experiment.patch ?? {};
    const expTopo = {
      fabricId: p.fabricId ?? sc.topology.fabricId,
      shared: sc.topology.shared ? { ...sc.topology.shared } : null,
      nodes: sc.topology.nodes.map((n) => ({
        ...n,
        ramGB: p.ramGB != null ? p.ramGB : n.ramGB,
        nvme: n.nvme ? { ...n.nvme, tierId: p.nvmeTierId ?? n.nvme.tierId } : null,
      })),
    };
    const expSim = new KVClusterSim({
      topology: expTopo,
      modelId: p.modelId ?? sc.modelId,
      precision: p.precision ?? sc.precision,
      workload: { ...sc.workload, ...(p.routing ? { routing: p.routing } : {}) },
      seed: 42,
    });
    assert.equal(expSim.capacity.fits, true, `Scenario ${sc.id} experiment fits`);
    assert.equal(expSim.capacity.sizingWarning, null, `Scenario ${sc.id} experiment has no sizing warning (${expSim.capacity.sizingWarning})`);
  }
});

test("cache-aware routing stays local at low load and spills overloaded turns across the fabric at high load", () => {
  const nodes = [
    { id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
    { id: "n2", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
  ];

  const run = (fabricId, requestRatePerMin) => {
    const sim = new KVClusterSim({
      topology: { fabricId, shared: null, nodes },
      modelId: "qwen3-32b",
      precision: "bf16",
      workload: { requestRatePerMin, avgTurns: 8, thinkTimeS: 20, tokensPerTurn: 2048, routing: "cache-aware" },
      seed: 17,
    });
    sim.fastForward(240);
    return sim.getSnapshot();
  };

  const idleIb = run("ib-xdr-800g", 40);
  const busyIb = run("ib-xdr-800g", 480);
  const busyEth = run("eth-100g", 480);

  assert.ok(idleIb.tokenShare.peer < 0.15, `Low-load cache-aware stays mostly local (peer=${(idleIb.tokenShare.peer * 100).toFixed(1)}%)`);
  assert.ok(busyIb.overloadSpills > idleIb.overloadSpills, "Heavy load triggers more overload spills to free peers");
  assert.ok(busyIb.tokenShare.peer > idleIb.tokenShare.peer, "Heavy load causes peer fabric reads when home node is busy");
  assert.ok(
    busyIb.overloadSpills >= busyEth.overloadSpills,
    `Fast IB fabric (${busyIb.overloadSpills} spills) allows spilling earlier than slow 100GbE (${busyEth.overloadSpills} spills)`,
  );
});

test("adding new compute nodes mid-simulation immediately routes balanced traffic to the new nodes", () => {
  for (const routing of ["round-robin", "cache-aware"]) {
    const topo = {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [{ id: "node-1", gpuId: "h100", gpuCount: 4, ramGB: 256, nvme: null }],
    };
    const sim = new KVClusterSim({
      topology: topo,
      modelId: "qwen3-8b",
      precision: "bf16",
      workload: { requestRatePerMin: 240, avgTurns: 6, thinkTimeS: 20, tokensPerTurn: 2048, routing },
      seed: 42,
    });
    sim.fastForward(120);

    // Add Node 2 and Node 3 after Node 1 is already warmed up
    topo.nodes.push({ id: "node-2", gpuId: "h100", gpuCount: 4, ramGB: 256, nvme: null });
    topo.nodes.push({ id: "node-3", gpuId: "h100", gpuCount: 4, ramGB: 256, nvme: null });
    sim.updateTopology(topo);
    sim.fastForward(120);

    const snap = sim.getSnapshot();
    assert.ok(snap.nodes[1].gpu.usedBytes > 0, `${routing}: newly added Node 2 receives and caches traffic`);
    assert.ok(snap.nodes[2].gpu.usedBytes > 0, `${routing}: newly added Node 3 receives and caches traffic`);
    assert.ok(
      snap.nodes[2].gpu.fill >= 0.4 * snap.nodes[0].gpu.fill,
      `${routing}: Node 3 (${Math.round(snap.nodes[2].gpu.fill * 100)}%) balances cleanly against Node 1 (${Math.round(snap.nodes[0].gpu.fill * 100)}%)`,
    );
  }
});

test("Turn 2+ reverse-order prefix LRU keeps root b0 MRU and hybrid models keep only one recurrent checkpoint", () => {
  // Single conversation advancing through Turn 1 -> Turn 2+ (low arrival rate so same chat dominates)
  const sim = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: null }] },
    modelId: "qwen3.8-27b",
    precision: "bf16",
    workload: { requestRatePerMin: 2, avgTurns: 12, thinkTimeS: 2, tokensPerTurn: 1024, routing: "round-robin" },
    seed: 13,
  });

  // Step until at least 5 follow-up turns have occurred for Chat #1
  let safety = 0;
  while (sim.getSnapshot().followUpRequests < 5 && safety++ < 200) {
    sim.stepNextRequest();
  }
  const gpu = sim.nodeStores[0].gpuReplicas[0];
  const keys = gpu.keysOldestFirst();
  assert.ok(keys.length >= 6);
  assert.ok(keys[keys.length - 1].endsWith(":b0"), `After Turn 2+, root block b0 must still be MRU (got ${keys[keys.length - 1]})`);

  // Check hybrid fixedStateBytes is stripped from superseded tails: at most 1 checkpoint per active conversation
  const distinctChats = new Set(keys.map((k) => k.split(":")[0])).size;
  const maxExpectedBytes = gpu.usedTokens * sim.capacity.nodes[0].gpuKvBpt + distinctChats * MODELS["qwen3.8-27b"].fixedStateBytes;
  assert.ok(
    gpu.usedBytes <= maxExpectedBytes + 1024,
    `Hybrid fixed state must not accumulate per turn (used=${gpu.usedBytes}, maxExpected=${maxExpectedBytes})`,
  );
});

test("30-minute rolling metrics retain recent history, age out traffic older than 30m, and reflect Shared System Prompt toggle", () => {
  const topo = {
    fabricId: "ib-xdr-800g",
    shared: null,
    nodes: [
      { id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
      { id: "n2", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null },
    ],
  };
  const sim = new KVClusterSim({
    topology: topo,
    modelId: "qwen3-32b",
    precision: "bf16",
    workload: { requestRatePerMin: 240, avgTurns: 8, thinkTimeS: 20, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 42,
  });
  sim.fastForward(180);
  const multi = sim.getSnapshot();
  assert.ok(multi.hitRate > 0.5, "Multi-turn run starts with high hit rate");
  assert.equal(multi.rollingWindowMaxS, 1800, "Rolling window max span is 30 simulated minutes (1800s)");

  // Switch to single-turn chats (avgTurns = 1, sharedSystemPrompt = false default):
  // After 5m (300s), prior multi-turn traffic is still inside the 30m window; after 33m (>1800s), it expires completely -> strictly 0%!
  sim.updateWorkload({ avgTurns: 1 });
  sim.fastForward(300);
  const midWindow = sim.getSnapshot();
  assert.ok(midWindow.hitRate > 0 && midWindow.hitRate < multi.hitRate, "5m after change, 30m rolling window blends old and new traffic");

  sim.fastForward(1680); // total 33m since switching -> all old multi-turn traffic >30m old has expired!
  const singleOff = sim.getSnapshot();
  const shareSumOff = Object.values(singleOff.tokenShare).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(shareSumOff - 1) < 1e-6, `tokenShare sums to 1.0 (got ${shareSumOff})`);
  assert.equal(singleOff.hitRate, 0, "Once >30m elapses with avgTurns=1 & sharedSystemPrompt=false, hitRate is strictly 0%");
  assert.equal(singleOff.tokenShare.cold, 1, "All Turn-1 tokens are cold when sharedSystemPrompt=false");
  assert.equal(singleOff.avgCacheReadMs, null, "No cache hits in 30m window -> avgCacheReadMs clears to null");

  // Enable cross-user sharedSystemPrompt=true and advance 32m -> ~12.5% GPU HBM hit rate from 512-tok shared system prompts
  sim.updateWorkload({ sharedSystemPrompt: true });
  sim.fastForward(1920);
  const singleOn = sim.getSnapshot();
  const shareSumOn = Object.values(singleOn.tokenShare).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(shareSumOn - 1) < 1e-6, `tokenShare sums to 1.0 (got ${shareSumOn})`);
  assert.ok(singleOn.hitRate > 0.08 && singleOn.hitRate < 0.18, `With sharedSystemPrompt=true, 30m hitRate converges near 12.5% (got ${(singleOn.hitRate * 100).toFixed(1)}%)`);
  assert.equal(singleOn.tokenShare.ram, 0, "Single-turn has 0% RAM hits");
  assert.equal(singleOn.tokenShare.peer, 0, "Single-turn has 0% Peer hits");
  assert.equal(singleOn.tokenShare.miss, 0, "Single-turn has 0% Evicted misses");
  assert.ok(singleOn.tokenShare.cold > 0.8, "User prompt tokens remain cold");
  assert.ok(singleOn.avgCacheReadMs != null && singleOn.avgCacheReadMs < 1.0, "avgCacheReadMs reflects fast GPU system-prompt hit");

  // At 512 tok/turn (1 block) after 32m, no shared system prompt prefix can exist even when enabled -> 0% hit rate
  sim.updateWorkload({ tokensPerTurn: 512 });
  sim.fastForward(1920);
  const tinySingle = sim.getSnapshot();
  assert.equal(tinySingle.hitRate, 0);
  assert.equal(tinySingle.tokenShare.cold, 1);
  assert.equal(tinySingle.avgCacheReadMs, null);
});

test("hot-upgrading from PP=2 to replicated releases all active HBM pins and heterogeneous PP respects tightest stage", () => {
  // 1. Pin leak check across PP -> replicated topology transition
  const ppTopo = {
    fabricId: "ib-xdr-800g",
    shared: null,
    nodes: [
      { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: null },
      { id: "n2", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null },
    ],
  };
  const sim = new KVClusterSim({
    topology: ppTopo,
    modelId: "llama-3.1-70b",
    precision: "bf16",
    workload: { requestRatePerMin: 240, avgTurns: 6, thinkTimeS: 15, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 21,
  });
  sim.fastForward(90);
  const hetSnap = sim.getSnapshot();
  assert.equal(hetSnap.placement, "pipeline");
  assert.equal(hetSnap.tokenShare.ram, 0, "Heterogeneous PP=2 where Stage 0 has 0 RAM must never report phantom local RAM hits");

  // Upgrade both nodes to 4x H100 -> transitions from PP=2 to replicated
  sim.updateTopology({
    fabricId: "ib-xdr-800g",
    shared: null,
    nodes: [
      { id: "n1", gpuId: "h100", gpuCount: 4, ramGB: 256, nvme: null },
      { id: "n2", gpuId: "h100", gpuCount: 4, ramGB: 256, nvme: null },
    ],
  });
  assert.equal(sim.capacity.placement, "replicated");
  // Pause arrivals by advancing past any pin releases with zero new arrivals? Or verify immediately after updateTopology!
  for (const ns of sim.nodeStores) {
    for (const rep of ns.gpuReplicas) {
      assert.equal(rep.pinnedBytes, 0, "All stale PP pins cleared on placement change");
    }
  }
});

test("RAM-to-Shared spills record without NVMe and Cache-Aware routing preserves local NVMe hits", () => {
  // 1. GPU + RAM + Shared (no NVMe) must record spills.toShared > 0
  const noNvme = new KVClusterSim({
    topology: {
      fabricId: "eth-100g",
      shared: { tierId: "s3-express", capacityGB: 512 },
      nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 64, nvme: null }],
    },
    modelId: "qwen3-32b",
    precision: "bf16",
    workload: { requestRatePerMin: 300, avgTurns: 6, thinkTimeS: 20, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 15,
  });
  noNvme.fastForward(300);
  assert.ok(noNvme.getSnapshot().spills.toShared > 0, "RAM -> Shared spill recorded even when NVMe is Off");

  // 2. Cache-Aware routing recognizes local NVMe blocks on GPU + NVMe (0 RAM) nodes
  const nvmeNodes = [
    { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: { tierId: "nvme-gen5", capacityGB: 256 } },
    { id: "n2", gpuId: "h100", gpuCount: 1, ramGB: 0, nvme: { tierId: "nvme-gen5", capacityGB: 256 } },
  ];
  const runNvme = (routing) => {
    const s = new KVClusterSim({
      topology: { fabricId: "eth-100g", shared: null, nodes: nvmeNodes },
      modelId: "qwen3-8b",
      precision: "bf16",
      workload: { requestRatePerMin: 240, avgTurns: 8, thinkTimeS: 45, tokensPerTurn: 2048, routing },
      seed: 31,
    });
    s.fastForward(300);
    return s.getSnapshot();
  };
  const rr = runNvme("round-robin");
  const ca = runNvme("cache-aware");
  assert.ok(
    ca.tokenShare.nvme + ca.tokenShare.gpu >= rr.tokenShare.nvme + rr.tokenShare.gpu,
    `Cache-Aware local GPU+NVMe share (${((ca.tokenShare.nvme + ca.tokenShare.gpu) * 100).toFixed(1)}%) >= Round-Robin (${((rr.tokenShare.nvme + rr.tokenShare.gpu) * 100).toFixed(1)}%)`,
  );
});

test("edge cases: 0-node empty cluster, NaN workload sanitization, instant rate scrubbing, and hot overflow recovery", () => {
  // 1. 0-node empty cluster handles advanceBy/fastForward/stepNextRequest cleanly and recovers when Node 1 is added
  const emptySim = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [] },
    modelId: "qwen3-32b",
    precision: "bf16",
    seed: 7,
  });
  assert.equal(emptySim.capacity.placement, "empty");
  assert.equal(emptySim.advanceBy(60), 0);
  assert.equal(emptySim.stepNextRequest(), false);
  emptySim.updateTopology({
    fabricId: "eth-100g",
    shared: null,
    nodes: [{ id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null }],
  });
  assert.ok(emptySim.fastForward(60) > 0, "Cluster immediately begins serving once Node 1 is added");

  // 2. NaN / zero workload values sanitize cleanly instead of stalling queue with NaN timestamps
  const nanSim = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null }] },
    modelId: "qwen3-32b",
    precision: "bf16",
    workload: { requestRatePerMin: NaN, avgTurns: 0, thinkTimeS: -5, tokensPerTurn: NaN },
    seed: 11,
  });
  nanSim.fastForward(60);
  assert.ok(nanSim.getSnapshot().requestsTotal > 0, "Sanitized workload processes requests without stalling");

  // 3. Scrubbing from 10 req/min & 20 turns up to 800 req/min & 1 turn takes effect immediately (no 2-min dead pause)
  const scrubSim = new KVClusterSim({
    topology: { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null }] },
    modelId: "qwen3-32b",
    precision: "bf16",
    workload: { requestRatePerMin: 10, avgTurns: 20, thinkTimeS: 300, tokensPerTurn: 2048, routing: "round-robin" },
    seed: 7,
  });
  scrubSim.stepNextRequest();
  const reqBefore = scrubSim.getSnapshot().requestsTotal;
  scrubSim.updateWorkload({ requestRatePerMin: 800, avgTurns: 1 });
  scrubSim.advanceBy(2.0);
  assert.ok(scrubSim.getSnapshot().requestsTotal - reqBefore >= 5, "Rate scrub reschedules distant arrival immediately");

  // 4. Heterogeneous PP=2 instance tracks exact totalGpus sum (1 + 3 = 4) and ignores standby nodes in partial replicated mode
  const hetPpSim = new KVClusterSim({
    topology: {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [
        { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
        { id: "n2", gpuId: "h100", gpuCount: 3, ramGB: 128, nvme: null },
      ],
    },
    modelId: "llama-3.1-70b",
    precision: "bf16",
  });
  assert.equal(hetPpSim.instances[0].totalGpus, 4);

  // 5. Engine clamps unsupported precisions for native FP8 and native FP4 models on init and updateModel
  const fp8NativeSim = new KVClusterSim({
    topology: {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [{ id: "n1", gpuId: "b300", gpuCount: 4, ramGB: 512, nvme: null }],
    },
    modelId: "deepseek-v3",
    precision: "bf16",
  });
  assert.equal(fp8NativeSim.precision, "fp8");
  assert.equal(fp8NativeSim.capacity.precision, "fp8");

  fp8NativeSim.updateModel("gpt-oss-120b", "bf16");
  assert.equal(fp8NativeSim.precision, "fp4");
  assert.equal(fp8NativeSim.capacity.fits, true);
  assert.equal(fp8NativeSim.capacity.kvBytesPerToken, 18 * 1024);
});
