import assert from "node:assert/strict";
import { test } from "node:test";

import { MIB, MODELS, SCENARIOS } from "../js/catalog.js";
import { KVClusterSim } from "../js/engine.js";
import { buildFormulaCards, theoreticalRecomputeS, theoreticalTurnComputeS } from "../js/physics.js";

const singleH100 = (ramGB = 0) => ({
  fabricId: "eth-100g",
  shared: null,
  nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB, nvme: null }],
});

test("formula cards size the typical cached prefix as the mean follow-up prefix (avgTurns × tokensPerTurn)", () => {
  const workload = { tokensPerTurn: 2048, avgTurns: 7 };
  const cards = buildFormulaCards(singleH100(256), "qwen3-8b", "bf16", workload);
  // Turns are geometric with mean 7, so a follow-up carries 7 turns of history on average
  assert.match(cards[3].rows[0].value, /^14\.3K tokens$/);
  // A local GPU hit is read in place: no copy time
  assert.equal(cards[2].rows[0].value, "0 ms");
});

test("PP recompute latency uses one stage's FLOPs, not the sum over all stages", () => {
  const sc = SCENARIOS.find((s) => s.id === "deepseek-pp2");
  const cards = buildFormulaCards(sc.topology, sc.modelId, sc.precision, sc.workload);
  const peakRow = cards[3].rows.find((r) => r.labelHtml.startsWith("Peak compute"));
  assert.match(peakRow.labelHtml, /2× B300 per PP stage/);
  assert.equal(peakRow.value, "10,000 TFLOP/s");
});

test("reply length is a workload property: a cache miss adds only its prefill FLOPs, not a longer reply", () => {
  const model = MODELS["qwen3-8b"];
  const node = { gpuId: "h100", gpuCount: 1 };
  const opts = { outputTokens: 512 };
  const hit = theoreticalTurnComputeS(2048, 16384, model, "bf16", node, 1, opts);
  const miss = theoreticalTurnComputeS(16384, 16384, model, "bf16", node, 1, opts);
  const extraPrefill =
    theoreticalRecomputeS(16384, 16384, model, "bf16", node, 1) - theoreticalRecomputeS(2048, 16384, model, "bf16", node, 1);
  assert.ok(Math.abs(miss - hit - extraPrefill) < 1e-9, `miss − hit (${miss - hit}) equals extra prefill (${extraPrefill})`);
});

test("GPU overload is reported (load > 100%, growing queue) and the queue is not silently capped", () => {
  const sim = new KVClusterSim({
    topology: singleH100(0),
    modelId: "qwen3-8b",
    precision: "bf16",
    workload: { requestRatePerMin: 400, avgTurns: 7, thinkTimeS: 30, tokensPerTurn: 2048 },
    seed: 3,
  });
  sim.fastForward(1200);
  const snap = sim.getSnapshot();
  assert.ok(snap.gpuLoad > 1, `GPU load ${snap.gpuLoad} exceeds capacity`);
  assert.ok(snap.gpuBacklogS > 3, `backlog ${snap.gpuBacklogS} s grows past the old 3 s cap`);
  assert.ok(snap.avgGpuQueueMs > 1000, `average GPU queue ${snap.avgGpuQueueMs} ms`);
  // A recompute cannot start before the queued work drains, so misses cost more than the bare recompute
  assert.ok(snap.tierAvgMs.miss > snap.avgGpuQueueMs * 0.5, `miss time ${snap.tierAvgMs.miss} ms includes queue wait`);
});

test("light load keeps the GPU under capacity with a near-empty queue", () => {
  const sim = new KVClusterSim({
    topology: singleH100(256),
    modelId: "qwen3-8b",
    precision: "bf16",
    workload: { requestRatePerMin: 20, avgTurns: 4, thinkTimeS: 60, tokensPerTurn: 1024 },
    seed: 3,
  });
  sim.fastForward(1800);
  const snap = sim.getSnapshot();
  assert.ok(snap.gpuLoad > 0 && snap.gpuLoad < 0.5, `GPU load ${snap.gpuLoad}`);
  assert.ok(snap.avgGpuQueueMs < 200, `average GPU queue ${snap.avgGpuQueueMs} ms`);
});

test("recurrent hybrid models only resume from a state checkpoint: no partial prefix hits", () => {
  const sim = new KVClusterSim({
    topology: singleH100(0),
    modelId: "qwen3.8-27b",
    precision: "fp8",
    workload: { requestRatePerMin: 300, avgTurns: 6, thinkTimeS: 45, tokensPerTurn: 2048, sharedSystemPrompt: true },
    seed: 1,
  });
  sim.fastForward(1800);
  let followUps = 0;
  for (let i = 0; i < 3000; i++) {
    sim.stepNextRequest();
    const e = sim.recentLog[0];
    if (e.turn < 2) continue;
    followUps++;
    const partial = e.hitTokens > 0 && e.missTokens > 0;
    // The only allowed partial hit is a resume from the 512-token shared system prompt checkpoint
    assert.ok(!partial || e.hitTokens === 512, `turn ${e.turn}: ${e.hitTokens} hit + ${e.missTokens} miss tokens`);
  }
  assert.ok(followUps > 500);
});

test("Qwen3.8-27B recurrent state matches the measured 74.8 MiB from results/report/models.json", () => {
  assert.equal(MODELS["qwen3.8-27b"].fixedStateBytes, 74.8 * MIB);
});

test("resetMetrics starts a clean window without dropping cached blocks", () => {
  const sc = SCENARIOS.find((s) => s.id === "ram-spillover");
  const sim = new KVClusterSim({ topology: sc.topology, modelId: sc.modelId, precision: sc.precision, workload: sc.workload, seed: 42 });
  sim.fastForward(900);
  const before = sim.getSnapshot();
  assert.ok(before.requestsTotal > 0 && before.usedTokens.gpu > 0);
  sim.resetMetrics();
  const after = sim.getSnapshot();
  assert.equal(after.requestsTotal, 0);
  assert.equal(after.hitRate, null);
  assert.equal(after.evictionRateTokPerS, 0);
  assert.equal(after.usedTokens.gpu, before.usedTokens.gpu, "cached blocks survive the metrics reset");
  sim.fastForward(300);
  assert.ok(sim.getSnapshot().requestsTotal > 0);
});
