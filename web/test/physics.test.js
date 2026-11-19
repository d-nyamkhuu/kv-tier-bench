import assert from "node:assert/strict";
import { test } from "node:test";

import { GB, KIB, MODEL_LIST, MODELS } from "../js/catalog.js";
import {
  buildFormulaCards,
  computeClusterCapacity,
  gpuKvBytesPerToken,
  kvBytesPerToken,
  modelWeightsBytes,
  precisionWeightLabel,
  resolveModelPrecision,
  theoreticalReadTimeS,
  theoreticalRecomputeS,
  theoreticalTurnComputeS,
} from "../js/physics.js";

test("theoretical KV bytes per token matches architecture equations across GQA, MLA, Hybrid, SWA, Sparse, and Compressed models", () => {
  // Llama-3.1-70B: 2 * 80 * 8 * 128 * 2 = 320 KiB/tok BF16; 160 KiB/tok FP8/FP4
  assert.equal(kvBytesPerToken(MODELS["llama-3.1-70b"], "bf16"), 320 * KIB);
  assert.equal(kvBytesPerToken(MODELS["llama-3.1-70b"], "fp8"), 160 * KIB);
  assert.equal(kvBytesPerToken(MODELS["llama-3.1-70b"], "fp4"), 160 * KIB);

  // Qwen3-32B: 2 * 64 * 8 * 128 * 2 = 256 KiB/tok BF16
  assert.equal(kvBytesPerToken(MODELS["qwen3-32b"], "bf16"), 256 * KIB);

  // Qwen3-8B: 2 * 36 * 8 * 128 * 2 = 144 KiB/tok BF16
  assert.equal(kvBytesPerToken(MODELS["qwen3-8b"], "bf16"), 144 * KIB);

  // Gemma 4 31B (SWA + Global K=V): 1 * 10 * 4 * 512 * 2 = 40 KiB/tok BF16; 20 KiB/tok FP8/FP4
  assert.equal(kvBytesPerToken(MODELS["gemma-4-31b"], "bf16"), 40 * KIB);
  assert.equal(kvBytesPerToken(MODELS["gemma-4-31b"], "fp8"), 20 * KIB);

  // gpt-oss-120b (Native MXFP4, SWA-128 + 18 global): 2 * 18 * 8 * 64 * 1 = 18 KiB/tok (clamps bf16/fp8 -> fp4)
  assert.equal(resolveModelPrecision(MODELS["gpt-oss-120b"], "bf16"), "fp4");
  assert.equal(resolveModelPrecision(MODELS["gpt-oss-120b"], "fp8"), "fp4");
  assert.equal(kvBytesPerToken(MODELS["gpt-oss-120b"], "bf16"), 18 * KIB);
  assert.equal(kvBytesPerToken(MODELS["gpt-oss-120b"], "fp4"), 18 * KIB);

  // Qwen3.8 Flash Next: 12 * 2 * 2 * 256 * b + 12 * 64 indexer
  assert.equal(kvBytesPerToken(MODELS["qwen3.8-flash-next"], "bf16"), 24 * KIB + 768);
  assert.equal(kvBytesPerToken(MODELS["qwen3.8-flash-next"], "fp8"), 12 * KIB + 768);

  // Qwen3-235B-A22B: 2 * 94 * 4 * 128 * 2 = 188 KiB/tok BF16
  assert.equal(kvBytesPerToken(MODELS["qwen3-235b-a22b"], "bf16"), 188 * KIB);

  // DeepSeek-V3 MLA (Native FP8 — clamps unsupported BF16 to FP8): 61 * (512 + 64) * 1 = 35,136 B/tok
  assert.equal(resolveModelPrecision(MODELS["deepseek-v3"], "bf16"), "fp8");
  assert.equal(resolveModelPrecision(MODELS["deepseek-v3"], "fp4"), "fp4");
  assert.equal(kvBytesPerToken(MODELS["deepseek-v3"], "bf16"), 35136);
  assert.equal(kvBytesPerToken(MODELS["deepseek-v3"], "fp8"), 35136);
  assert.equal(kvBytesPerToken(MODELS["deepseek-v3"], "fp4"), 35136);

  // GLM-5.3 Flash (Native FP8): 11 * 512 * 1 + 11 * 132 = 7,084 B/tok
  assert.equal(kvBytesPerToken(MODELS["glm-5.3-flash"], "bf16"), 7084);
  assert.equal(kvBytesPerToken(MODELS["glm-5.3-flash"], "fp8"), 7084);

  // GLM-5.3 (Native FP8): 78 * 576 * 1 + 21 * 132 = 47,700 B/tok
  assert.equal(kvBytesPerToken(MODELS["glm-5.3"], "fp8"), 47700);

  // Mistral Large 4 (Native FP8, 63 unique KV layers): 63 * 576 * 1 + 44 * 132 = 42,096 B/tok
  assert.equal(kvBytesPerToken(MODELS["mistral-large-4"], "fp8"), 42096);

  // MiniMax-M3 (BF16 native, 57 sparse MSA layers): 2 * 60 * 4 * 128 * 2 + 57 * 256 = 137,472 B/tok
  assert.equal(kvBytesPerToken(MODELS["minimax-m3"], "bf16"), 137472);
  assert.equal(kvBytesPerToken(MODELS["minimax-m3"], "fp8"), 76032);

  // Nemotron 3 Ultra (550B Native NVFP4, 48 Mamba-2 + 12 GQA layers, 2 KV heads): 2 * 12 * 2 * 128 * 1 = 6 KiB/tok
  assert.equal(resolveModelPrecision(MODELS["nemotron-3-ultra"], "bf16"), "fp4");
  assert.equal(resolveModelPrecision(MODELS["nemotron-3-ultra"], "fp8"), "fp4");
  assert.equal(kvBytesPerToken(MODELS["nemotron-3-ultra"], "bf16"), 6 * KIB);
  assert.equal(kvBytesPerToken(MODELS["nemotron-3-ultra"], "fp4"), 6 * KIB);
  assert.equal(modelWeightsBytes(MODELS["nemotron-3-ultra"], "fp4"), 352 * GB);
  assert.equal(precisionWeightLabel(MODELS["nemotron-3-ultra"], "fp4"), "NVFP4");

  // Qwen3.8-27B Hybrid: 16 full GQA layers * 2 * 4 * 256 * 2 = 64 KiB/tok BF16
  assert.equal(kvBytesPerToken(MODELS["qwen3.8-27b"], "bf16"), 64 * KIB);

  // Qwen3.8-2.4T-A95B Hybrid: 23 full GQA layers * 2 * 4 * 256 * 2 = 92 KiB/tok BF16
  assert.equal(kvBytesPerToken(MODELS["qwen3.8-2.4t-a95b"], "bf16"), 92 * KIB);

  // Kimi K3 Hybrid NoPE-MLA (Native MXFP4): 24 * 512 * 1 = 12 KiB/tok
  assert.equal(resolveModelPrecision(MODELS["kimi-k3"], "bf16"), "fp4");
  assert.equal(resolveModelPrecision(MODELS["kimi-k3"], "fp8"), "fp4");
  assert.equal(kvBytesPerToken(MODELS["kimi-k3"], "fp4"), 12 * KIB);

  // DeepSeek-V4.1-Flash compressed FP4: 890 B/tok in all precision modes
  assert.equal(resolveModelPrecision(MODELS["deepseek-v4.1-flash"], "bf16"), "fp4");
  assert.equal(kvBytesPerToken(MODELS["deepseek-v4.1-flash"], "fp4"), 890);
});

test("modelWeightsBytes scales BF16/FP8 quantization to FP4 and clamps unsupported precisions on native FP8/FP4 models", () => {
  // BF16-native model scales across BF16 (1.0x), FP8 (0.5x), NVFP4 (0.28x)
  assert.equal(modelWeightsBytes(MODELS["llama-3.1-70b"], "bf16"), 141.1 * GB);
  assert.equal(modelWeightsBytes(MODELS["llama-3.1-70b"], "fp8"), 141.1 * 0.5 * GB);
  assert.ok(Math.abs(modelWeightsBytes(MODELS["llama-3.1-70b"], "fp4") - 141.1 * 0.28 * GB) < 1e3);

  // Native FP8 model rejects BF16 (clamps to native 671 GB) and supports NVFP4 (0.55x ~ 369 GB)
  assert.equal(modelWeightsBytes(MODELS["deepseek-v3"], "bf16"), 671 * GB);
  assert.equal(modelWeightsBytes(MODELS["deepseek-v3"], "fp8"), 671 * GB);
  assert.ok(Math.abs(modelWeightsBytes(MODELS["deepseek-v3"], "fp4") - 671 * 0.55 * GB) < 1e3);

  // Native MXFP4 models stay at exact released footprint and never upscale
  assert.equal(modelWeightsBytes(MODELS["gpt-oss-120b"], "bf16"), 65.2 * GB);
  assert.equal(modelWeightsBytes(MODELS["gpt-oss-120b"], "fp4"), 65.2 * GB);
  assert.equal(modelWeightsBytes(MODELS["kimi-k3"], "bf16"), 1560.9 * GB);
  assert.equal(precisionWeightLabel(MODELS["gpt-oss-120b"], "fp4"), "MXFP4");
  assert.equal(precisionWeightLabel(MODELS["llama-3.1-70b"], "fp4"), "NVFP4");
});

test("computeClusterCapacity calculates exact per-tier token capacity and detects weight overflow", () => {
  // 1x H100 (80 GB * 0.9 = 72 GB usable) fits Qwen3-32B (65.6 GB weights -> 6.4 GB KV)
  const smallTopo = {
    fabricId: "eth-100g",
    shared: { tierId: "s3-express", capacityGB: 256 },
    nodes: [{ id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: { tierId: "nvme-gen5", capacityGB: 512 } }],
  };
  const cap = computeClusterCapacity(smallTopo, "qwen3-32b", "bf16");
  assert.equal(cap.fits, true);
  assert.equal(cap.placement, "replicated");
  assert.ok(Math.abs(cap.bytes.gpu - 6.4 * GB) < 1e3);
  assert.equal(cap.tokens.gpu, Math.floor((6.4 * GB) / (256 * KIB)));
  assert.equal(cap.tokens.ram, Math.floor((128 * GB) / (256 * KIB)));
  assert.equal(cap.tokens.nvme, Math.floor((512 * GB) / (256 * KIB)));
  assert.equal(cap.tokens.shared, Math.floor((256 * GB) / (256 * KIB)));

  // Llama-3.1-70B (141.1 GB weights) does NOT fit on 1x H100 (72 GB usable)
  const overflow = computeClusterCapacity(smallTopo, "llama-3.1-70b", "bf16");
  assert.equal(overflow.fits, false);
  assert.equal(overflow.placement, "overflow");
  assert.ok(overflow.deficitBytes > 60 * GB);

  // Adding a 2nd node with 2x H100 allows multi-node Pipeline Parallelism (PP=2) across nodes
  const ppTopo = {
    fabricId: "ib-ndr-400g",
    shared: null,
    nodes: [
      { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
      { id: "n2", gpuId: "h100", gpuCount: 2, ramGB: 128, nvme: null },
    ],
  };
  const pp = computeClusterCapacity(ppTopo, "llama-3.1-70b", "bf16");
  assert.equal(pp.fits, true);
  assert.equal(pp.placement, "pipeline");
  assert.equal(pp.pp, 2);
  assert.ok(pp.tokens.gpu > 0);
});

test("production TP/PP packing, GQA KV head duplication, MLA DP-Attention, and write-through sizing warnings", () => {
  // Small model (Qwen3-8B, 16.4 GB) on 8x H100 packs 8 independent TP=1 replicas
  const smallOn8 = computeClusterCapacity(
    { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 8, ramGB: 512, nvme: null }] },
    "qwen3-8b",
    "bf16",
  );
  assert.equal(smallOn8.nodes[0].tp, 1);
  assert.equal(smallOn8.nodes[0].replicasPerNode, 8);
  assert.equal(smallOn8.totalReplicas, 8);

  // Qwen3.8-27B (4 KV heads) at TP=8 replicates KV heads 2x in GPU HBM, while DeepSeek-V3 MLA uses DP-Attn (1x)
  assert.equal(gpuKvBytesPerToken(MODELS["qwen3.8-27b"], "bf16", 4), 64 * KIB);
  assert.equal(gpuKvBytesPerToken(MODELS["qwen3.8-27b"], "bf16", 8), 128 * KIB);
  assert.equal(gpuKvBytesPerToken(MODELS["deepseek-v3"], "fp8", 8), 35136);

  // Giant model (Kimi K3, 1561 GB) on 4 nodes x 4 H200 (507.6 GB usable/node) forms PP=4; 3 nodes overflows
  const kimi4 = computeClusterCapacity(
    {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: Array.from({ length: 4 }, (_, i) => ({ id: `n${i}`, gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null })),
    },
    "kimi-k3",
    "fp8",
  );
  assert.equal(kimi4.fits, true);
  assert.equal(kimi4.placement, "pipeline");
  assert.equal(kimi4.pp, 4);

  const kimi3 = computeClusterCapacity(
    {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: Array.from({ length: 3 }, (_, i) => ({ id: `n${i}`, gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null })),
    },
    "kimi-k3",
    "fp8",
  );
  assert.equal(kimi3.fits, false);
  assert.equal(kimi3.placement, "overflow");

  // Write-through sizing warning triggers when Host RAM <= GPU KV HBM
  const smallRam = computeClusterCapacity(
    { fabricId: "eth-100g", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 64, nvme: null }] },
    "qwen3-32b",
    "bf16",
  );
  assert.ok(smallRam.sizingWarning && smallRam.sizingWarning.includes("write-through"));

  // Odd node count under PP=2: 3 nodes of 4x H200 with DeepSeek-V3 (671 GB) -> Nodes 1-2 active, Node 3 standby
  const mkH200Nodes = (count) =>
    Array.from({ length: count }, (_, i) => ({ id: `n${i + 1}`, gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null }));
  const ds2 = computeClusterCapacity({ fabricId: "ib-xdr-800g", shared: null, nodes: mkH200Nodes(2) }, "deepseek-v3", "fp8");
  const ds3 = computeClusterCapacity({ fabricId: "ib-xdr-800g", shared: null, nodes: mkH200Nodes(3) }, "deepseek-v3", "fp8");
  const ds4 = computeClusterCapacity({ fabricId: "ib-xdr-800g", shared: null, nodes: mkH200Nodes(4) }, "deepseek-v3", "fp8");

  assert.equal(ds3.placement, "pipeline");
  assert.equal(ds3.pp, 2);
  assert.equal(ds3.totalReplicas, 1);
  assert.deepEqual(ds3.pipelineGroups, [[0, 1]]);
  assert.deepEqual(ds3.standbyNodeIndices, [2]);
  assert.equal(ds3.nodes[0].role, "active");
  assert.equal(ds3.nodes[1].role, "active");
  assert.equal(ds3.nodes[2].role, "standby");
  assert.equal(ds3.nodes[2].weightsOnNodeBytes, 0);
  assert.equal(ds3.nodes[2].gpuKvBytes, 0);
  assert.equal(ds3.tokens.total, ds2.tokens.total, "Idle standby Node 3 must not inflate active cluster KV capacity");
  assert.match(ds3.sizingWarning, /standby/i);

  // Adding a 4th node activates a 2nd full PP=2 instance and doubles active capacity
  assert.equal(ds4.totalReplicas, 2);
  assert.deepEqual(ds4.pipelineGroups, [[0, 1], [2, 3]]);
  assert.deepEqual(ds4.standbyNodeIndices, []);
  assert.equal(ds4.tokens.total, ds2.tokens.total * 2);
});

test("NVLink 72 peer HBM beats Grace C2C peer RAM, which beats PCIe peer RAM, while S3 stays NIC-capped", () => {
  const bytes = 1 * GB;
  const gbNode = { id: "n1", gpuId: "gb200", gpuCount: 2, ramGB: 1024, nvme: null };
  const h100Node = { id: "n2", gpuId: "h100", gpuCount: 2, ramGB: 512, nvme: null };
  const topo = { fabricId: "nvl72-5", shared: { tierId: "s3-express", capacityGB: 1024 }, nodes: [gbNode, gbNode] };

  const peerHbm = theoreticalReadTimeS("peer-nvl", bytes, gbNode, topo, { activeGpus: 2 }).totalS;
  const peerGraceRam = theoreticalReadTimeS("peer", bytes, gbNode, topo, { activeGpus: 2, peerNode: gbNode, peerSourceTier: "ram" }).totalS;
  const peerPcieRam = theoreticalReadTimeS("peer", bytes, h100Node, topo, { activeGpus: 2, peerNode: h100Node, peerSourceTier: "ram" }).totalS;
  const s3OverNvl = theoreticalReadTimeS("shared", bytes, gbNode, topo, { activeGpus: 2 }).totalS;

  assert.ok(peerHbm < peerGraceRam, `NVL72 peer HBM (${peerHbm}) < Grace C2C peer RAM (${peerGraceRam})`);
  assert.ok(peerGraceRam < peerPcieRam, `Grace C2C peer RAM (${peerGraceRam}) < PCIe peer RAM (${peerPcieRam})`);
  assert.ok(s3OverNvl > 0.08, `External S3 (${s3OverNvl}s for 1 GB) stays bounded by 12.5 GB/s, not NVLink`);
});

test("theoretical tier read times strictly follow hardware physics ordering", () => {
  const bytes = 1 * GB; // 1 GB KV prefix payload
  const node = { id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: { tierId: "nvme-gen5", capacityGB: 512 } };
  const topoEth10 = { fabricId: "eth-10g", shared: { tierId: "s3-express", capacityGB: 512 }, nodes: [node, node] };
  const topoEth = { fabricId: "eth-100g", shared: { tierId: "s3-standard", capacityGB: 512 }, nodes: [node, node] };
  const topoIb = { fabricId: "ib-xdr-800g", shared: { tierId: "s3-express", capacityGB: 512 }, nodes: [node, node] };
  const topoNvl = { fabricId: "nvl72-5", shared: null, nodes: [node, node] };

  const tGpu = theoreticalReadTimeS("gpu", bytes, node, topoEth).totalS;
  const tNvl = theoreticalReadTimeS("peer-nvl", bytes, node, topoNvl).totalS;
  const tIbPeer = theoreticalReadTimeS("peer", bytes, node, topoIb).totalS;
  const tRam = theoreticalReadTimeS("ram", bytes, node, topoEth).totalS;
  const tNvme = theoreticalReadTimeS("nvme", bytes, node, topoEth).totalS;
  const tEthPeer = theoreticalReadTimeS("peer", bytes, node, topoEth).totalS;
  const tEth10Peer = theoreticalReadTimeS("peer", bytes, node, topoEth10).totalS;
  const tS3Exp = theoreticalReadTimeS("shared", bytes, node, topoIb).totalS;
  const tS3Std = theoreticalReadTimeS("shared", bytes, node, topoEth).totalS;
  const tS3Over10g = theoreticalReadTimeS("shared", bytes, node, topoEth10).totalS;

  assert.ok(tGpu < tNvl, `GPU (${tGpu}) < NVLink 72 (${tNvl})`);
  assert.ok(tNvl < tIbPeer, `NVLink 72 (${tNvl}) < IB XDR (${tIbPeer})`);
  assert.ok(tIbPeer < tRam, `2-rail IB XDR 200 GB/s (${tIbPeer}) < 2-GPU PCIe5 128 GB/s RAM (${tRam})`);
  assert.ok(tRam < tNvme, `RAM (${tRam}) < Gen5 NVMe (${tNvme})`);
  assert.ok(tNvme < tEthPeer, `Gen5 NVMe 14 GB/s (${tNvme}) < Ethernet 100G 12.5 GB/s (${tEthPeer})`);
  assert.ok(tEthPeer < tEth10Peer, `Ethernet 100G (${tEthPeer}) < Ethernet 10G (${tEth10Peer})`);
  assert.ok(tS3Exp < tS3Std, `S3 Express (${tS3Exp}) < S3 Standard (${tS3Std})`);
  assert.ok(tS3Over10g > 0.8, `S3 Express over 10GbE (${tS3Over10g}s for 1 GB) is NIC-bottlenecked at 1.25 GB/s`);

  // NVLink 72 and RDMA IB bypass host staging; regular Ethernet stages via host PCIe
  assert.equal(theoreticalReadTimeS("peer-nvl", bytes, node, topoNvl).stageS, 0);
  assert.equal(theoreticalReadTimeS("peer", bytes, node, topoIb).stageS, 0);
  assert.ok(theoreticalReadTimeS("peer", bytes, node, topoEth).stageS > 0);
});

test("theoreticalRecomputeS scales superlinearly with prompt length and formula cards build cleanly", () => {
  const node = { id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 128, nvme: null };
  const t4k = theoreticalRecomputeS(4096, 4096, MODELS["qwen3-32b"], "bf16", node);
  const t16k = theoreticalRecomputeS(16384, 16384, MODELS["qwen3-32b"], "bf16", node);
  assert.ok(t4k > 0);
  assert.ok(t16k > 4 * t4k, "quadratic attention term makes 16k cost more than 4x 4k");

  const cards = buildFormulaCards(
    { fabricId: "eth-100g", shared: null, nodes: [node] },
    "qwen3-32b",
    "bf16",
    { requestRatePerMin: 180, avgTurns: 6, thinkTimeS: 45, tokensPerTurn: 2048 },
  );
  assert.equal(cards.length, 4);
  assert.match(cards[0].plugged, /256\.0 KiB\/tok/);
});

test("heterogeneous PP grouping packs highest-HBM nodes first, avoids negative standby counts, and isolates PP hops from cache read", () => {
  // [1x H100 (72 GB), 1x H100 (72 GB), 4x H200 (507.6 GB), 4x H200 (507.6 GB)] on DeepSeek-V3 (671 GB)
  const heteroTopo = {
    fabricId: "ib-xdr-800g",
    shared: null,
    nodes: [
      { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
      { id: "n2", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
      { id: "n3", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
      { id: "n4", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
    ],
  };
  const cap = computeClusterCapacity(heteroTopo, "deepseek-v3", "fp8");
  assert.equal(cap.fits, true);
  assert.equal(cap.placement, "pipeline");
  assert.equal(cap.pp, 2, "Picks PP=2 on the two 4x H200 nodes instead of PP=3 or PP=4");
  assert.deepEqual(cap.pipelineGroups, [[2, 3]]);
  assert.deepEqual(cap.standbyNodeIndices, [0, 1]);
  assert.match(cap.standbyShortLabel, /needs \+.*HBM/i);
  assert.doesNotMatch(cap.standbyShortLabel, /add [0-]/i);
  assert.doesNotMatch(cap.sizingWarning, /add [0-]/i);

  // PP > 1 parallelizes per-stage NVMe reads in theoreticalReadTimeS and accounts for inter-stage hops in theoreticalTurnComputeS
  const node = { id: "n1", gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: { tierId: "nvme-gen5", capacityGB: 512 } };
  const topo = { fabricId: "eth-100g", shared: null, nodes: [node, node] };
  const nvmePp1 = theoreticalReadTimeS("nvme", 1 * GB, node, topo, { activeGpus: 2, pp: 1 }).totalS;
  const nvmePp2 = theoreticalReadTimeS("nvme", 1 * GB, node, topo, { activeGpus: 4, pp: 2 }).totalS;
  assert.ok(nvmePp2 < nvmePp1 * 0.65, `PP=2 parallelizes NVMe reads across 2 nodes (${nvmePp2} < ${nvmePp1})`);

  const compPp1 = theoreticalTurnComputeS(2048, 2048, MODELS["qwen3-32b"], "bf16", node, 4, { pp: 1, fabric: { bwGBs: 12.5, perGpu: false, latencyUs: 100 } });
  const compPp2 = theoreticalTurnComputeS(2048, 2048, MODELS["qwen3-32b"], "bf16", node, 4, { pp: 2, fabric: { bwGBs: 12.5, perGpu: false, latencyUs: 100 } });
  assert.ok(compPp2 > compPp1, `PP=2 inter-stage hidden-state hops add to turn compute time (${compPp2} > ${compPp1})`);

  // Non-NVL72 GPU under NVLink 72 fabric triggers compatibility note
  const nonNativeTopo = { fabricId: "nvl72-5", shared: null, nodes: [{ id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null }, { id: "n2", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null }] };
  const nCap = computeClusterCapacity(nonNativeTopo, "qwen3-32b", "bf16");
  assert.equal(nCap.nvlinkNonNativeGpus, true);
  const cards = buildFormulaCards(nonNativeTopo, "qwen3-32b", "bf16", { requestRatePerMin: 180, avgTurns: 6, thinkTimeS: 45, tokensPerTurn: 2048 });
  assert.match(cards[2].plugged, /GB200\/VR200/i);
});

test("edge cases: 0-node empty cluster, >72-GPU NVLink 72 scale-out fallback, and mixed solo-fit clusters", () => {
  // 1. 0-node empty cluster never crashes computeClusterCapacity or buildFormulaCards
  const emptyTopo = { fabricId: "eth-100g", shared: null, nodes: [] };
  const emptyCap = computeClusterCapacity(emptyTopo, "qwen3-32b", "bf16");
  assert.equal(emptyCap.fits, false);
  assert.equal(emptyCap.placement, "empty");
  assert.equal(emptyCap.tokens.total, 0);
  const emptyCards = buildFormulaCards(emptyTopo, "qwen3-32b", "bf16", { requestRatePerMin: 0, avgTurns: 0, thinkTimeS: 0, tokensPerTurn: 0 });
  assert.equal(emptyCards.length, 4);
  for (const c of emptyCards) {
    assert.ok(!c.plugged.includes("NaN") && !c.plugged.includes("undefined"));
  }

  // 2. Exceeding NVLink 72 domain (10 nodes x 8 GB200 = 80 GPUs > 72) falls back to scale-out IB (100 GB/s/GPU)
  const nodes80 = Array.from({ length: 10 }, (_, i) => ({ id: `n${i + 1}`, gpuId: "gb200", gpuCount: 8, ramGB: 512, nvme: null }));
  const topo80 = { fabricId: "nvl72-5", shared: null, nodes: nodes80 };
  const cap80 = computeClusterCapacity(topo80, "qwen3-32b", "bf16");
  assert.equal(cap80.nvlinkActive, false);
  assert.equal(cap80.nvlinkExceeded, true);
  assert.match(cap80.sizingWarning, /80 GPUs exceeds.*72-GPU/i);
  const peer80 = theoreticalReadTimeS("peer", 1 * GB, nodes80[0], topo80, { activeGpus: 1 });
  assert.ok(peer80.effectiveBwGBs <= 105, `>72-GPU NVLink fallback uses scale-out 100 GB/s/GPU (got ${peer80.effectiveBwGBs.toFixed(1)} GB/s)`);

  // Exact 72 GPUs (9 x 8) stays inside NVLink 72 domain
  const cap72 = computeClusterCapacity({ fabricId: "nvl72-5", shared: null, nodes: nodes80.slice(0, 9) }, "qwen3-32b", "bf16");
  assert.equal(cap72.nvlinkActive, true);
  assert.equal(cap72.nvlinkExceeded, false);

  // 3. Mixed cluster [1x H100, 4x H200, 4x H200] on Llama-3.1-70B runs 4 solo replicas on active nodes + 1 standby
  const mixedCap = computeClusterCapacity(
    {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [
        { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
        { id: "n2", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
        { id: "n3", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
      ],
    },
    "llama-3.1-70b",
    "bf16",
  );
  assert.equal(mixedCap.placement, "replicated");
  assert.equal(mixedCap.totalReplicas, 4);
  assert.deepEqual(mixedCap.standbyNodeIndices, [0]);
  assert.equal(mixedCap.nodes[0].role, "standby");
  assert.match(mixedCap.sizingWarning, /standby/i);

  // 4. Hybrid NVMe cluster (Node 1 without NVMe, Nodes 2-6 with NVMe): exact unique capacity + Card 3 still detects NVMe
  const hybridNvmeTopo = {
    fabricId: "nvl72-5",
    shared: null,
    nodes: Array.from({ length: 6 }, (_, i) => ({
      id: `n${i + 1}`,
      gpuId: "h100",
      gpuCount: 2,
      ramGB: 256,
      nvme: i === 0 ? null : { tierId: "nvme-gen5", capacityGB: 512 },
    })),
  };
  const hCap = computeClusterCapacity(hybridNvmeTopo, "qwen3-8b", "bf16");
  assert.equal(hCap.tokens.total, 5 * hCap.nodes[1].tokens.nvme + hCap.nodes[0].tokens.ram);
  const hCards = buildFormulaCards(hybridNvmeTopo, "qwen3-8b", "bf16", { requestRatePerMin: 220, avgTurns: 7, thinkTimeS: 45, tokensPerTurn: 2048 });
  assert.ok(hCards[1].rows.some((r) => r.labelHtml.includes("5/6 nodes")), "Card 2 labels partial Local NVMe coverage (5/6 nodes)");
  assert.ok(hCards[2].rows.some((r) => r.labelHtml.includes("NVMe Gen5 (5/6 nodes)")), "Card 3 detects NVMe even when Node 1 lacks NVMe");

  // 5. Asymmetric PP=2 NVMe emits a clear sizing warning
  const asymPp = computeClusterCapacity(
    {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [
        { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: { tierId: "nvme-gen5", capacityGB: 512 } },
        { id: "n2", gpuId: "h100", gpuCount: 2, ramGB: 128, nvme: null },
      ],
    },
    "llama-3.1-70b",
    "bf16",
  );
  assert.equal(asymPp.placement, "pipeline");
  assert.match(asymPp.sizingWarning, /Local NVMe is attached to 1\/2 stages/i);
});

test("FP4 compute speedup on Blackwell/Rubin vs Hopper dequantization and formula card integrity across all models", () => {
  const h100Node = { id: "n1", gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null };
  const b200Node = { id: "n1", gpuId: "b200", gpuCount: 2, ramGB: 256, nvme: null };
  const vr200Node = { id: "n1", gpuId: "vr200", gpuCount: 2, ramGB: 512, nvme: null };

  // Hopper lacks native FP4 Tensor Cores -> FP4 prefill matches FP8; Blackwell/Rubin accelerate FP4 natively
  const h100Fp8 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp8", h100Node);
  const h100Fp4 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp4", h100Node);
  assert.equal(h100Fp4, h100Fp8);

  const b200Fp8 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp8", b200Node);
  const b200Fp4 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp4", b200Node);
  assert.ok(b200Fp4 < b200Fp8 * 0.55, `B200 FP4 (${b200Fp4}) should be ~2x faster than FP8 (${b200Fp8})`);

  const vrFp8 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp8", vr200Node);
  const vrFp4 = theoreticalRecomputeS(4096, 4096, MODELS["llama-3.1-70b"], "fp4", vr200Node);
  assert.ok(vrFp4 < vrFp8 * 0.4, `VR200 FP4 (${vrFp4}) should be ~2.86x faster than FP8 (${vrFp8})`);

  // Every model in MODEL_LIST is sorted alphabetically by shortName and builds 4 valid formula cards
  for (let i = 1; i < MODEL_LIST.length; i++) {
    assert.ok(
      MODEL_LIST[i - 1].shortName.localeCompare(MODEL_LIST[i].shortName, "en", { numeric: true, sensitivity: "base" }) <= 0,
      `MODEL_LIST should be sorted alphabetically (${MODEL_LIST[i - 1].shortName} vs ${MODEL_LIST[i].shortName})`,
    );
  }
  const topo = { fabricId: "ib-xdr-800g", shared: null, nodes: [b200Node] };
  const wl = { requestRatePerMin: 180, avgTurns: 6, thinkTimeS: 45, tokensPerTurn: 2048 };
  for (const m of MODEL_LIST) {
    assert.ok(Array.isArray(m.supportedPrecisions) && m.supportedPrecisions.length >= 1, `${m.id} must define supportedPrecisions`);
    assert.ok(m.supportedPrecisions.includes(m.nativePrecision), `${m.id} supportedPrecisions must include nativePrecision`);
    for (const prec of m.supportedPrecisions) {
      const cards = buildFormulaCards(topo, m.id, prec, wl);
      assert.equal(cards.length, 4);
      for (const c of cards) {
        assert.ok(!c.plugged.includes("NaN") && !c.plugged.includes("undefined"), `${m.id} (${prec}) bad plugged: ${c.plugged}`);
        assert.ok(!c.formulaHtml.includes("NaN") && !c.formulaHtml.includes("undefined"), `${m.id} (${prec}) bad formulaHtml`);
      }
    }
  }

  // Gemma 4 K=V card displays 1 x 10 and SWA state; GLM-5.3 displays sparse indexer row
  const gemmaCards = buildFormulaCards(topo, "gemma-4-31b", "bf16", wl);
  assert.match(gemmaCards[0].formula, /^B_tok = 1 ×/);
  assert.ok(gemmaCards[0].rows.some((r) => r.labelHtml.includes("Capped SWA")));
  const glmCards = buildFormulaCards(topo, "glm-5.3", "fp8", wl);
  assert.ok(glmCards[0].rows.some((r) => r.labelHtml.includes("Sparse indexer")));
});
