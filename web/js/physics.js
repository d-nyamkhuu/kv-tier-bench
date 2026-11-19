// Pure theoretical KV-cache sizing, production TP/PP packing, transfer latency, and recompute math.
// DOM-free so `node --test` verifies every equation directly.

import {
  FABRICS,
  GB,
  GPUS,
  HBM_USABLE_FRACTION,
  KIB,
  MODELS,
  NVME_TIERS,
  SCALE_OUT_FALLBACK_BW_GBS,
  SCALE_OUT_FALLBACK_LATENCY_US,
  SHARED_TIERS,
} from "./catalog.js";

const MIN_KV_BLOCK_TOKENS = 512;

/**
 * Clamps a requested precision ("bf16" | "fp8" | "fp4") to a precision the model actually supports.
 * Models released natively in FP8 or MXFP4/NVFP4 cannot be upscaled to BF16.
 */
export function resolveModelPrecision(model, precision = "bf16") {
  const supported = model?.supportedPrecisions;
  if (Array.isArray(supported) && supported.length > 0) {
    return supported.includes(precision) ? precision : (model.nativePrecision ?? supported[0]);
  }
  return precision || model?.nativePrecision || "bf16";
}

/**
 * Human-readable weight precision label (e.g. "BF16", "FP8", "NVFP4", "MXFP4", "FP4/FP8").
 */
export function precisionWeightLabel(model, precision = "bf16") {
  const p = resolveModelPrecision(model, precision);
  if (p === model?.nativePrecision && model?.nativePrecisionLabel) {
    return model.nativePrecisionLabel;
  }
  if (p === "fp4") return "NVFP4";
  return p.toUpperCase();
}

export function kvElemBytes(precision) {
  // Production FP4 weight serving uses FP8 (1 B/elem) KV cache (e.g., --kv-cache-dtype fp8)
  return precision === "bf16" ? 2 : 1;
}

/**
 * Exact theoretical logical KV cache bytes per token (1 deduplicated copy stored in RAM/NVMe/Shared).
 */
export function kvBytesPerToken(model, precision = "bf16") {
  const p = resolveModelPrecision(model, precision);
  if (model.explicitKvBytesPerToken) {
    return model.explicitKvBytesPerToken;
  }
  const b = kvElemBytes(p);
  const extra = model.extraKvBytesPerToken ?? 0;
  if (model.paradigm === "mla" || model.paradigm === "hybrid-mla") {
    return model.fullAttnLayers * (model.kvLatentDim + (model.kvRopeDim ?? 0)) * b + extra;
  }
  const kvFactor = model.kvFactor ?? 2;
  return kvFactor * model.fullAttnLayers * model.kvHeads * model.headDim * b + extra;
}

/**
 * GPU HBM KV bytes per token inside a Tensor-Parallel group of size `tp`.
 * - GQA: if `tp > kvHeads`, each KV head is duplicated ceil(tp / kvHeads) times across TP ranks.
 * - MLA / Hybrid-MLA: production stacks serve MLA with Data-Parallel Attention (DP-Attn), 1x per token.
 */
export function gpuKvReplicationFactor(model, tp = 1) {
  if (tp <= 1) return 1;
  if (model.paradigm === "gqa" || model.paradigm === "hybrid") {
    const kvh = model.kvHeads ?? 1;
    return tp > kvh ? Math.ceil(tp / kvh) : 1;
  }
  return 1;
}

export function gpuKvBytesPerToken(model, precision = "bf16", tp = 1) {
  return kvBytesPerToken(model, precision) * gpuKvReplicationFactor(model, tp);
}

/**
 * Theoretical model weight footprint in bytes.
 * - Native precision returns the exact released checkpoint size.
 * - Quantizing BF16 -> FP8 halves weights (0.50x); BF16 -> NVFP4 uses ~0.28x (~4.5 bpp incl. block scales & BF16 embeddings/norms).
 * - Quantizing native FP8 -> NVFP4 uses ~0.55x (matching real FP8 -> NVFP4 checkpoints such as DeepSeek-V3-NVFP4).
 */
export function modelWeightsBytes(model, precision = "bf16") {
  const p = resolveModelPrecision(model, precision);
  const nativeBytes = model.nativeWeightsGB * GB;
  if (p === model.nativePrecision) {
    return nativeBytes;
  }
  if (model.nativePrecision === "bf16") {
    if (p === "fp8") return nativeBytes * 0.5;
    if (p === "fp4") return nativeBytes * 0.28;
  }
  if (model.nativePrecision === "fp8" && p === "fp4") {
    return nativeBytes * 0.55;
  }
  return nativeBytes;
}

/**
 * Returns whether the cluster currently operates inside a unified NVLink 72 rack domain.
 */
export function isNvlinkDomainActive(topology) {
  const fabric = FABRICS[topology.fabricId];
  if (!fabric || fabric.nvlinkDomainMaxGpus <= 0) return false;
  if (topology.nodes.length < 2) return false;
  const totalGpus = topology.nodes.reduce((sum, n) => sum + n.gpuCount, 0);
  return totalGpus > 0 && totalGpus <= fabric.nvlinkDomainMaxGpus;
}

/**
 * Picks the production Tensor Parallel size (`tp`) inside a single node:
 * smallest valid TP (1, 2, 4, 8 <= gpuCount) leaving healthy KV headroom (>= max(16 GB, 20% HBM)),
 * falling back to the smallest TP that leaves at least one full KV block (+ recurrent state) in HBM.
 */
export function chooseNodeTp(node, weightsBytes, model = null, precision = "bf16") {
  const gpu = GPUS[node.gpuId];
  const perGpuUsable = gpu.hbmGB * GB * HBM_USABLE_FRACTION;
  const candidates = [1, 2, 4, 8].filter((tp) => tp <= node.gpuCount);
  if (!candidates.includes(node.gpuCount)) candidates.push(node.gpuCount);
  candidates.sort((a, b) => a - b);

  const minBlockForTp = (tp) =>
    model ? MIN_KV_BLOCK_TOKENS * gpuKvBytesPerToken(model, precision, tp) + (model.fixedStateBytes ?? 0) : 1;

  for (const tp of candidates) {
    const usable = tp * perGpuUsable;
    const minHeadroom = Math.max(16 * GB, tp * gpu.hbmGB * GB * 0.2, minBlockForTp(tp));
    if (usable - weightsBytes >= minHeadroom) {
      return { fits: true, tp, replicasPerNode: Math.floor(node.gpuCount / tp) };
    }
  }
  for (const tp of candidates) {
    if (tp * perGpuUsable >= weightsBytes + minBlockForTp(tp)) {
      return { fits: true, tp, replicasPerNode: Math.floor(node.gpuCount / tp) };
    }
  }
  return { fits: false, tp: node.gpuCount, replicasPerNode: 0 };
}

/**
 * Computes production TP/PP placement, per-node/per-replica GPU KV budgets,
 * and inclusive write-through unique token capacities across all tiers.
 */
export function computeClusterCapacity(topology, modelId, precision = "bf16") {
  const model = MODELS[modelId];
  const effectivePrecision = resolveModelPrecision(model, precision);
  const logicalKvBpt = kvBytesPerToken(model, effectivePrecision);
  const weightsBytes = modelWeightsBytes(model, effectivePrecision);
  const nodeCount = topology.nodes.length;

  const usableHbmByNode = topology.nodes.map((n) => n.gpuCount * GPUS[n.gpuId].hbmGB * GB * HBM_USABLE_FRACTION);
  const totalUsableHbm = usableHbmByNode.reduce((a, b) => a + b, 0);
  const totalRawHbm = topology.nodes.reduce((sum, n) => sum + n.gpuCount * GPUS[n.gpuId].hbmGB * GB, 0);

  const soloChoices = topology.nodes.map((n) => chooseNodeTp(n, weightsBytes, model, effectivePrecision));
  const everyNodeFitsSolo = nodeCount > 0 && soloChoices.every((c) => c.fits);
  const soloTotalReplicas = soloChoices.reduce((sum, c) => sum + (c.fits ? c.replicasPerNode : 0), 0);

  // Verify every stage node in a candidate PP group has at least 1/pp of a full KV block + recurrent state
  const ppGroupHasBlockHeadroom = (indices, groupSum) => {
    const stages = indices.length;
    if (!(groupSum > weightsBytes)) return false;
    for (const ni of indices) {
      const stageUsable = usableHbmByNode[ni];
      const stageWeights = weightsBytes * (stageUsable / groupSum);
      const stageKv = stageUsable - stageWeights;
      const stageKvBpt = gpuKvBytesPerToken(model, effectivePrecision, topology.nodes[ni].gpuCount);
      const minStageBlock = (MIN_KV_BLOCK_TOKENS * stageKvBpt + (model.fixedStateBytes ?? 0)) / stages;
      if (stageKv < minStageBlock) return false;
    }
    return true;
  };

  // Multi-node Pipeline Parallelism (PP > 1): sort candidate nodes by usable HBM descending
  // so larger nodes form minimal-depth PP instances cleanly even in heterogeneous clusters.
  let pp = 1;
  let pipelineInstances = 0;
  let standbyNodeIndices = [];
  let pipelineGroups = []; // [{ groupIdx, nodeIndices, groupUsableHbm }]
  if (!everyNodeFitsSolo && nodeCount > 0 && totalUsableHbm > weightsBytes) {
    const ranked = Array.from({ length: nodeCount }, (_, i) => i).sort(
      (a, b) => usableHbmByNode[b] - usableHbmByNode[a] || a - b,
    );
    pp = nodeCount;
    for (let cand = 2; cand <= nodeCount; cand++) {
      const topIndices = ranked.slice(0, cand);
      const topSum = topIndices.reduce((a, idx) => a + usableHbmByNode[idx], 0);
      if (
        (topSum > weightsBytes * 1.05 || cand === nodeCount) &&
        ppGroupHasBlockHeadroom(topIndices, topSum)
      ) {
        pp = cand;
        break;
      }
    }
    for (let start = 0; start + pp <= nodeCount; start += pp) {
      const indices = ranked.slice(start, start + pp).sort((a, b) => a - b);
      const groupSum = indices.reduce((a, idx) => a + usableHbmByNode[idx], 0);
      if (ppGroupHasBlockHeadroom(indices, groupSum)) {
        pipelineGroups.push({ groupIdx: pipelineGroups.length, nodeIndices: indices, groupUsableHbm: groupSum });
      }
    }
    // Order groups by lowest node index for tidy visual grouping
    pipelineGroups.sort((a, b) => a.nodeIndices[0] - b.nodeIndices[0]);
    pipelineGroups.forEach((g, idx) => {
      g.groupIdx = idx;
    });
    pipelineInstances = pipelineGroups.length;
    const assigned = new Set(pipelineGroups.flatMap((g) => g.nodeIndices));
    for (let i = 0; i < nodeCount; i++) {
      if (!assigned.has(i)) standbyNodeIndices.push(i);
    }
  }

  // If a mixed heterogeneous cluster yields strictly more solo replicas than PP instances
  // (e.g. [1x H100, 4x H200, 4x H200] on Llama-70B -> 4 solo replicas vs 1 PP=2 instance),
  // run solo replicas on fitting nodes and keep undersized nodes cleanly on standby.
  const usePartialReplicated = !everyNodeFitsSolo && soloTotalReplicas > pipelineInstances;
  if (usePartialReplicated) {
    pp = 1;
    pipelineGroups = [];
    pipelineInstances = 0;
    standbyNodeIndices = [];
    for (let i = 0; i < nodeCount; i++) {
      if (!soloChoices[i].fits) standbyNodeIndices.push(i);
    }
  }

  const fits = everyNodeFitsSolo || usePartialReplicated || pipelineInstances > 0;
  const placement =
    nodeCount === 0
      ? "empty"
      : everyNodeFitsSolo || usePartialReplicated
        ? "replicated"
        : pipelineInstances > 0
          ? "pipeline"
          : "overflow";
  const deficitBytes = fits ? 0 : Math.max(0, weightsBytes - totalUsableHbm);

  let totalGpuKvBytes = 0;
  let totalGpuTokens = 0;
  let totalRamBytes = 0;
  let totalNvmeBytes = 0;
  let sumNodeUniqueTokens = 0;
  let totalReplicas = 0;
  const sizingNotes = [];

  let standbyNeedMore = 0;
  let standbyShortLabel = "";
  if (placement === "pipeline" && standbyNodeIndices.length > 0) {
    const standbyNames = standbyNodeIndices.map((i) => `Node ${i + 1}`).join(", ");
    if (standbyNodeIndices.length < pp) {
      standbyNeedMore = pp - standbyNodeIndices.length;
      standbyShortLabel = `Idle · +${standbyNeedMore} node${standbyNeedMore > 1 ? "s" : ""} for PP${pp}`;
      sizingNotes.push(
        `${model.shortName} requires PP=${pp} nodes per instance (${pipelineInstances} active). ${standbyNames} ${standbyNodeIndices.length > 1 ? "are" : "is"} on standby — add ${standbyNeedMore} more node${standbyNeedMore > 1 ? "s" : ""} to launch another PP=${pp} replica.`,
      );
    } else {
      const standbyHbm = standbyNodeIndices.reduce((a, i) => a + usableHbmByNode[i], 0);
      const shortBytes = Math.max(0, weightsBytes - standbyHbm);
      standbyShortLabel = `Idle · needs +${formatBytes(shortBytes)} HBM`;
      sizingNotes.push(
        `${model.shortName} requires ${formatBytes(weightsBytes)} per PP=${pp} instance (${pipelineInstances} active). ${standbyNames} lack ${formatBytes(shortBytes)} HBM to form another PP=${pp} replica — add GPUs or larger nodes.`,
      );
    }
  } else if (placement === "replicated" && standbyNodeIndices.length > 0) {
    const standbyNames = standbyNodeIndices.map((i) => `Node ${i + 1}`).join(", ");
    const maxStandbyHbm = Math.max(...standbyNodeIndices.map((i) => usableHbmByNode[i]));
    const shortBytes = Math.max(0, weightsBytes - maxStandbyHbm);
    standbyShortLabel = `Idle · needs +${formatBytes(shortBytes)} HBM`;
    sizingNotes.push(
      `${standbyNames} ${standbyNodeIndices.length > 1 ? "lack" : "lacks"} ${formatBytes(shortBytes)} HBM to hold ${model.shortName} (${formatBytes(weightsBytes)}) solo and ${standbyNodeIndices.length > 1 ? "are" : "is"} on standby — add GPUs to activate.`,
    );
  }

  const groupByNode = new Map();
  for (const g of pipelineGroups) {
    g.nodeIndices.forEach((ni, stageIdx) => groupByNode.set(ni, { ...g, stageIdx }));
  }

  const nodes = topology.nodes.map((n, idx) => {
    const gpu = GPUS[n.gpuId];
    const rawHbmBytes = n.gpuCount * gpu.hbmGB * GB;
    const usableHbmBytes = usableHbmByNode[idx];

    let tp = n.gpuCount;
    let replicasPerNode = 0;
    let weightsOnNodeBytes = 0;
    let gpuKvBytes = 0;
    let kvPerReplicaBytes = 0;
    let role = "active";
    let pipelineGroup = null;
    let pipelineStage = null;

    if (placement === "replicated") {
      const ch = soloChoices[idx];
      if (ch.fits) {
        tp = ch.tp;
        replicasPerNode = ch.replicasPerNode;
        totalReplicas += replicasPerNode;
        const activeGpus = tp * replicasPerNode;
        const activeUsable = activeGpus * gpu.hbmGB * GB * HBM_USABLE_FRACTION;
        weightsOnNodeBytes = replicasPerNode * weightsBytes;
        gpuKvBytes = Math.max(0, activeUsable - weightsOnNodeBytes);
        kvPerReplicaBytes = replicasPerNode > 0 ? gpuKvBytes / replicasPerNode : 0;
      } else {
        role = "standby";
        tp = n.gpuCount;
        replicasPerNode = 0;
        weightsOnNodeBytes = 0;
        gpuKvBytes = 0;
        kvPerReplicaBytes = 0;
      }
    } else if (placement === "pipeline") {
      const grp = groupByNode.get(idx);
      if (grp) {
        tp = n.gpuCount;
        replicasPerNode = 1;
        pipelineGroup = grp.groupIdx;
        pipelineStage = grp.stageIdx;
        weightsOnNodeBytes = weightsBytes * (usableHbmBytes / Math.max(1, grp.groupUsableHbm));
        gpuKvBytes = Math.max(0, usableHbmBytes - weightsOnNodeBytes);
        kvPerReplicaBytes = gpuKvBytes;
      } else {
        role = "standby";
        tp = n.gpuCount;
        replicasPerNode = 0;
        weightsOnNodeBytes = 0;
        gpuKvBytes = 0;
        kvPerReplicaBytes = 0;
      }
    } else {
      weightsOnNodeBytes = Math.min(usableHbmBytes, weightsBytes / Math.max(1, nodeCount));
      gpuKvBytes = 0;
    }

    const gpuKvBpt = gpuKvBytesPerToken(model, effectivePrecision, tp);
    const gpuReplication = gpuKvReplicationFactor(model, tp);
    const ramBytes = role === "standby" ? 0 : Math.max(0, (n.ramGB ?? 0) * GB);
    const nvmeBytes = role === "standby" ? 0 : n.nvme ? Math.max(0, n.nvme.capacityGB * GB) : 0;

    const gpuTokens = Math.floor(gpuKvBytes / gpuKvBpt);
    const ramTokens = Math.floor(ramBytes / logicalKvBpt);
    const nvmeTokens = Math.floor(nvmeBytes / logicalKvBpt);

    totalGpuKvBytes += gpuKvBytes;
    totalGpuTokens += gpuTokens;
    totalRamBytes += ramBytes;
    totalNvmeBytes += nvmeBytes;

    const gpuRefBytes = replicasPerNode > 1 ? kvPerReplicaBytes : gpuKvBytes;
    if (fits && role === "active" && ramBytes > 0 && ramBytes <= gpuRefBytes) {
      sizingNotes.push(
        `Node ${idx + 1}: Host RAM (${formatBytes(ramBytes)}) ≤ GPU KV (${formatBytes(gpuRefBytes)}) — under write-through caching, blocks evict from RAM before leaving GPU. Increase RAM to catch GPU evictions.`,
      );
    }
    if (fits && role === "active" && nvmeBytes > 0 && nvmeBytes <= Math.max(ramBytes, gpuRefBytes)) {
      sizingNotes.push(
        `Node ${idx + 1}: Local NVMe (${formatBytes(nvmeBytes)}) ≤ RAM/GPU — increase NVMe capacity past Host RAM to serve disk hits.`,
      );
    }

    return {
      id: n.id,
      gpuId: n.gpuId,
      gpuCount: n.gpuCount,
      role,
      pipelineGroup,
      pipelineStage,
      tp,
      pp: placement === "pipeline" && role === "active" ? pp : 1,
      replicasPerNode,
      gpuKvBpt,
      gpuReplication,
      rawHbmBytes,
      usableHbmBytes,
      weightsOnNodeBytes,
      gpuKvBytes,
      kvPerReplicaBytes,
      ramBytes,
      nvmeBytes,
      tokens: {
        gpu: gpuTokens,
        ram: ramTokens,
        nvme: nvmeTokens,
      },
    };
  });

  // Compute unique token envelope accurately for both replicated and heterogeneous PP groups:
  // In a PP group, all pp stages hold 1/pp of every prefix block, so a block stays cached
  // in local tiers only as long as the tightest stage still retains its 1/pp slice.
  if (placement === "replicated") {
    for (const nc of nodes) {
      if (nc.role === "active") {
        sumNodeUniqueTokens += Math.max(nc.tokens.gpu, nc.tokens.ram, nc.tokens.nvme);
      }
    }
  } else if (placement === "pipeline") {
    totalReplicas = pipelineInstances;
    for (const g of pipelineGroups) {
      // Max unique tokens a stage can hold = max(gpu, ram, nvme) * pp (since each stage holds 1/pp per token)
      const stageEnvelopes = g.nodeIndices.map((ni) => {
        const nc = nodes[ni];
        return Math.max(nc.tokens.gpu, nc.tokens.ram, nc.tokens.nvme) * pp;
      });
      sumNodeUniqueTokens += Math.min(...stageEnvelopes);

      // Warn if a PP group has asymmetric NVMe or RAM (all stages must hold a block to serve local tier hits)
      const nvmeCount = g.nodeIndices.filter((ni) => nodes[ni].nvmeBytes > 0).length;
      if (nvmeCount > 0 && nvmeCount < g.nodeIndices.length) {
        sizingNotes.push(
          `Pipeline Instance ${g.groupIdx + 1} (PP=${pp}): Local NVMe is attached to ${nvmeCount}/${g.nodeIndices.length} stages — all stages need NVMe to serve local disk hits.`,
        );
      }
      const ramCount = g.nodeIndices.filter((ni) => nodes[ni].ramBytes > 0).length;
      if (ramCount > 0 && ramCount < g.nodeIndices.length) {
        sizingNotes.push(
          `Pipeline Instance ${g.groupIdx + 1} (PP=${pp}): Host RAM is enabled on ${ramCount}/${g.nodeIndices.length} stages — all stages need Host RAM to serve local RAM hits.`,
        );
      }
    }
  }

  const sharedBytes = topology.shared ? Math.max(0, topology.shared.capacityGB * GB) : 0;
  const sharedTokens = Math.floor(sharedBytes / logicalKvBpt);

  const uniqueTokensTotal = fits ? Math.max(sumNodeUniqueTokens, sharedTokens) : 0;
  const uniqueBytesTotal = fits ? uniqueTokensTotal * logicalKvBpt : 0;

  if (fits && sharedBytes > 0 && sharedTokens <= sumNodeUniqueTokens) {
    sizingNotes.push(
      `Shared Store (${formatBytes(sharedBytes)}) is smaller than combined local tiers — grow its quota to catch local evictions.`,
    );
  }

  const totalGpus = topology.nodes.reduce((sum, n) => sum + n.gpuCount, 0);
  const fabric = FABRICS[topology.fabricId];
  const nvlinkActive = isNvlinkDomainActive(topology);
  const nvlinkExceeded = Boolean(fabric && fabric.nvlinkDomainMaxGpus > 0 && totalGpus > fabric.nvlinkDomainMaxGpus);
  const nvlinkNonNativeGpus =
    nvlinkActive && topology.nodes.some((n) => !GPUS[n.gpuId]?.nvl72Capable);

  if (nvlinkExceeded) {
    sizingNotes.unshift(
      `${totalGpus} GPUs exceeds ${fabric.shortName}'s ${fabric.nvlinkDomainMaxGpus}-GPU coherent rack domain — cross-node peer reads fall back to scale-out ${SCALE_OUT_FALLBACK_BW_GBS} GB/s/GPU InfiniBand NICs.`,
    );
  }

  return {
    fits,
    precision: effectivePrecision,
    placement,
    pp: placement === "pipeline" ? pp : 1,
    pipelineGroups: pipelineGroups.map((g) => g.nodeIndices),
    standbyNodeIndices,
    standbyNeedMore,
    standbyShortLabel,
    totalReplicas,
    deficitBytes,
    kvBytesPerToken: logicalKvBpt,
    weightsBytes,
    totalRawHbm,
    totalUsableHbm,
    bytes: {
      gpu: totalGpuKvBytes,
      ram: totalRamBytes,
      nvme: totalNvmeBytes,
      shared: sharedBytes,
      total: uniqueBytesTotal,
    },
    tokens: {
      gpu: totalGpuTokens,
      ram: Math.floor(totalRamBytes / logicalKvBpt),
      nvme: Math.floor(totalNvmeBytes / logicalKvBpt),
      shared: sharedTokens,
      total: uniqueTokensTotal,
    },
    nodes,
    sizingWarning: sizingNotes[0] ?? null,
    totalGpus,
    nvlinkActive,
    nvlinkExceeded,
    nvlinkNonNativeGpus,
  };
}

/**
 * Effective theoretical host-to-GPU unidirectional bandwidth (GB/s) for `activeGpus` GPUs on a node.
 */
export function nodeHostBwGBs(node, activeGpus = node.gpuCount) {
  const gpu = GPUS[node.gpuId];
  return Math.min(gpu.nodeDdrBwGBs, Math.max(1, activeGpus) * gpu.hostBwGBs);
}

/**
 * Effective theoretical peer fabric bandwidth (GB/s) for `activeGpus` GPUs on a node given the active fabric.
 * When a cluster exceeds NVLink 72's 72-GPU rack domain (`nvlFallback = true`), cross-rack traffic
 * traverses scale-out InfiniBand NICs (`SCALE_OUT_FALLBACK_BW_GBS` per GPU) instead of intra-rack NVLink.
 */
export function nodeFabricBwGBs(node, fabric, activeGpus = node.gpuCount, { nvlFallback = false } = {}) {
  if (nvlFallback && fabric.nvlinkDomainMaxGpus > 0) {
    return Math.max(1, activeGpus) * SCALE_OUT_FALLBACK_BW_GBS;
  }
  return fabric.perGpu ? Math.max(1, activeGpus) * fabric.bwGBs : fabric.bwGBs;
}

/**
 * Pure theoretical read time (in seconds) to fetch `bytes` from `tierKey` into a requesting replica's GPU HBM.
 * Formula: T = t0 + bytes / BW_primary (+ bytes / BW_host when staged through host CPU RAM).
 */
export function theoreticalReadTimeS(
  tierKey,
  bytes,
  node,
  topology,
  { activeGpus = node.gpuCount, pp = 1, peerNode = null, peerSourceTier = "gpu" } = {},
) {
  if (!(bytes > 0)) return { totalS: 0, latencyS: 0, transferS: 0, stageS: 0, effectiveBwGBs: Infinity };
  const gpu = GPUS[node.gpuId];
  const fabric = FABRICS[topology.fabricId];
  const gpus = Math.max(1, activeGpus);
  const stages = Math.max(1, pp);
  // Under PP > 1, each stage node moves 1/pp of the layers across its own host bus / NVMe / NIC in parallel
  const hostBwBps = nodeHostBwGBs(node, Math.max(1, Math.round(gpus / stages))) * stages * GB;

  if (tierKey === "gpu") {
    const bwBps = gpus * gpu.hbmBwGBs * GB;
    const latencyS = 0.1e-6;
    const transferS = bytes / bwBps;
    return { totalS: latencyS + transferS, latencyS, transferS, stageS: 0, effectiveBwGBs: bwBps / GB };
  }

  if (tierKey === "ram") {
    const latencyS = gpu.hostLatencyUs * 1e-6;
    const transferS = bytes / hostBwBps;
    return { totalS: latencyS + transferS, latencyS, transferS, stageS: 0, effectiveBwGBs: hostBwBps / GB };
  }

  if (tierKey === "peer-nvl") {
    const bwBps = gpus * fabric.bwGBs * GB;
    const latencyS = fabric.latencyUs * 1e-6;
    const transferS = bytes / bwBps;
    return { totalS: latencyS + transferS, latencyS, transferS, stageS: 0, effectiveBwGBs: bwBps / GB };
  }

  if (tierKey === "peer") {
    const nvlExceeded = fabric.nvlinkDomainMaxGpus > 0 && !isNvlinkDomainActive(topology);
    let fabricBwGBs = nodeFabricBwGBs(node, fabric, Math.max(1, Math.round(gpus / stages)), { nvlFallback: nvlExceeded }) * stages;
    if (fabric.nvlinkDomainMaxGpus > 0 && !nvlExceeded && peerSourceTier === "ram" && peerNode) {
      const peerHostGBs = nodeHostBwGBs(peerNode, Math.min(Math.max(1, Math.round(gpus / stages)), peerNode.gpuCount)) * stages;
      fabricBwGBs = Math.min(fabricBwGBs, peerHostGBs);
    }
    const fabricBwBps = fabricBwGBs * GB;
    const latencyS = (nvlExceeded ? SCALE_OUT_FALLBACK_LATENCY_US : fabric.latencyUs) * 1e-6;
    const transferS = bytes / fabricBwBps;
    const stageS = fabric.rdma ? 0 : bytes / hostBwBps;
    const totalS = latencyS + transferS + stageS;
    const effBw = bytes / (transferS + stageS) / GB;
    return { totalS, latencyS, transferS, stageS, effectiveBwGBs: effBw };
  }

  if (tierKey === "nvme") {
    const tier = NVME_TIERS[node.nvme?.tierId ?? "nvme-gen5"];
    // Under PP > 1, each stage node reads its 1/pp slice from its own local NVMe drive in parallel
    const nvmeBwBps = tier.bwGBs * stages * GB;
    const latencyS = tier.latencyUs * 1e-6;
    const transferS = bytes / nvmeBwBps;
    const stageS = tier.gpuDirect ? 0 : bytes / hostBwBps;
    const totalS = latencyS + transferS + stageS;
    const effBw = bytes / (transferS + stageS) / GB;
    return { totalS, latencyS, transferS, stageS, effectiveBwGBs: effBw };
  }

  if (tierKey === "shared") {
    const tier = SHARED_TIERS[topology.shared?.tierId ?? "s3-express"];
    // External shared storage always crosses scale-out NICs, never intra-rack NVLink
    const perNodeNicGBs = fabric.nvlinkDomainMaxGpus > 0 ? 100 : nodeFabricBwGBs(node, fabric, Math.max(1, Math.round(gpus / stages)));
    const linkBwBps = Math.min(tier.bwGBs, perNodeNicGBs) * stages * GB;
    const latencyS = tier.latencyUs * 1e-6;
    const transferS = bytes / linkBwBps;
    const stageS = tier.gpuDirect && fabric.rdma ? 0 : bytes / hostBwBps;
    const totalS = latencyS + transferS + stageS;
    const effBw = bytes / (transferS + stageS) / GB;
    return { totalS, latencyS, transferS, stageS, effectiveBwGBs: effBw };
  }

  return { totalS: 0, latencyS: 0, transferS: 0, stageS: 0, effectiveBwGBs: Infinity };
}

/**
 * Pure theoretical cold prefill recompute time (in seconds) when `recomputeTokens` are not cached
 * ending at sequence position `endTokens`.
 */
export function theoreticalRecomputeS(recomputeTokens, endTokens, model, precision, node, activeGpus = node.gpuCount) {
  if (!(recomputeTokens > 0)) return 0;
  const p = resolveModelPrecision(model, precision);
  const gpu = GPUS[node.gpuId];
  const peakTflops = p === "fp4" ? (gpu.tflopsFp4 ?? gpu.tflopsFp8) : p === "fp8" ? gpu.tflopsFp8 : gpu.tflopsBf16;
  const peakFlops = Math.max(1, activeGpus) * peakTflops * 1e12;

  const h = Math.max(0, endTokens - recomputeTokens);
  const attnWidth = model.attnHeadWidth ?? model.qHeads * model.headDim;
  const linearFlops = 2 * model.activeParams * recomputeTokens;
  const quadFlops = 2 * model.fullAttnLayers * attnWidth * (endTokens * endTokens - h * h);

  return (linearFlops + quadFlops) / peakFlops;
}

/** Share of each turn's tokens that is the model's reply (decoded), the rest being the user's prompt. */
export const REPLY_FRACTION = 0.25;

/**
 * Pure theoretical GPU compute occupancy (seconds) for serving one turn's uncached tokens
 * (prefill FLOPs of `uncachedTokens` + batched decode share of the reply + optional PP activation hops).
 * The reply length (`outputTokens`) is a property of the workload, independent of cache hits or misses.
 * Under PP the instance pipelines different requests across stages, so occupancy uses the aggregate FLOPs
 * of all `activeGpus`.
 */
export function theoreticalTurnComputeS(
  uncachedTokens,
  totalTokens,
  model,
  precision,
  node,
  activeGpus = node.gpuCount,
  { pp = 1, fabric = null, nvlFallback = false, outputTokens: replyTokens = null } = {},
) {
  if (!(uncachedTokens > 0)) return 0;
  const p = resolveModelPrecision(model, precision);
  const gpu = GPUS[node.gpuId];
  const gpus = Math.max(1, activeGpus);
  const prefillS = theoreticalRecomputeS(uncachedTokens, totalTokens, model, p, node, gpus);
  const outputTokens = Math.max(1, Math.round(replyTokens ?? 2048 * REPLY_FRACTION));
  const weightsBytes = modelWeightsBytes(model, p);
  const kvBpt = kvBytesPerToken(model, p);
  const kvReadBytes = totalTokens * kvBpt;
  const hbmBwBps = gpus * gpu.hbmBwGBs * GB;
  const decodeS = (outputTokens * (weightsBytes / 32 + kvReadBytes)) / hbmBwBps;

  // Inter-stage activation passing across PP > 1 belongs to forward compute, not KV cache read latency
  let ppHopS = 0;
  if (pp > 1 && fabric) {
    const hiddenDim = model.hiddenSize ?? 4096;
    const actBytes = uncachedTokens * hiddenDim * 2;
    const hopBwBps = nodeFabricBwGBs(node, fabric, Math.max(1, Math.round(gpus / pp)), { nvlFallback }) * GB;
    const hopLatS = (nvlFallback && fabric.nvlinkDomainMaxGpus > 0 ? SCALE_OUT_FALLBACK_LATENCY_US : fabric.latencyUs) * 1e-6;
    ppHopS = (pp - 1) * (hopLatS + actBytes / hopBwBps);
  }

  return prefillS + decodeS + ppHopS;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1e12) return `${(bytes / 1e12).toFixed(2)} TB`;
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(bytes >= 100e9 ? 0 : 1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

export function formatTokens(n) {
  if (!Number.isFinite(n) || n <= 0) return "0";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 100e3 ? 0 : 1)}K`;
  return `${Math.round(n)}`;
}

export function formatMs(ms) {
  if (ms == null || !Number.isFinite(ms)) return "—";
  if (ms === 0) return "0 ms";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 100) return `${Math.round(ms)} ms`;
  if (ms >= 10) return `${ms.toFixed(1)} ms`;
  if (ms >= 1) return `${ms.toFixed(2)} ms`;
  return `${(ms * 1000).toFixed(0)} µs`;
}

function formatParams(p) {
  if (!Number.isFinite(p) || p <= 0) return "—";
  if (p >= 1e12) return `${(p / 1e12).toFixed(2)}T`;
  if (p >= 1e9) return `${(p / 1e9).toFixed(p >= 100e9 ? 0 : 1)}B`;
  return `${(p / 1e6).toFixed(0)}M`;
}

function formatBw(gbps) {
  if (!Number.isFinite(gbps) || gbps <= 0) return "—";
  if (gbps >= 1000) return `${(gbps / 1000).toFixed(1)} TB/s`;
  if (gbps >= 100) return `${Math.round(gbps)} GB/s`;
  if (gbps >= 10) return `${gbps.toFixed(1)} GB/s`;
  return `${gbps.toFixed(2)} GB/s`;
}

/**
 * Generates live, human-readable theoretical study cards for the Study Drawer.
 * Keeps `title`, `formula`, and `plugged` for text/test consumers alongside structured fields for rich UI rendering.
 */
export function buildFormulaCards(topology, modelId, precision, workload) {
  const model = MODELS[modelId];
  const p = resolveModelPrecision(model, precision);
  const weightPrecLabel = precisionWeightLabel(model, p);
  const cap = computeClusterCapacity(topology, modelId, p);
  const bLabel = p === "bf16" ? "2 B (BF16)" : p === "fp8" ? "1 B (FP8)" : "1 B (FP8 KV)";
  const kvKiB = cap.kvBytesPerToken / KIB;
  const kvBadge = kvKiB >= 1 ? `${kvKiB.toFixed(1)} KiB/tok` : `${cap.kvBytesPerToken} B/tok`;
  const activeNodeIdx = cap.nodes.findIndex((nc) => nc.role === "active");
  const refIdx = activeNodeIdx >= 0 ? activeNodeIdx : 0;
  const nc0 = cap.nodes[refIdx];

  let kvFormula = "";
  let kvFormulaHtml = "";
  let kvSummary = "";
  let kvPlugged = "";
  const kvRows = [];
  const extraKv = model.extraKvBytesPerToken ?? 0;

  if (model.paradigm === "gqa" || model.paradigm === "hybrid") {
    const kvFactor = model.kvFactor ?? 2;
    const idxSuffix = extraKv > 0 ? " + B_idx" : "";
    const idxHtml = extraKv > 0 ? " + B<sub>idx</sub>" : "";
    kvFormula = `B_tok = ${kvFactor} × L_attn × h_kv × d_h × b_elem${idxSuffix}`;
    kvFormulaHtml = `B<sub>tok</sub> = ${kvFactor} × L<sub>attn</sub> × h<sub>kv</sub> × d<sub>h</sub> × b<sub>elem</sub>${idxHtml}`;
    kvSummary =
      model.paradigm === "hybrid"
        ? "Only full-attention layers grow per token; linear-attention layers use one fixed checkpoint per chat."
        : kvFactor === 1
          ? "Global attention shares K=V (1× instead of 2×); sliding-window layers stay capped at fixed memory per chat."
          : model.fixedStateBytes > 0
            ? "Only global attention layers grow per token; sliding-window layers stay capped at fixed memory per chat."
            : "Memory required to store one token's Key and Value tensors across all attention layers.";
    kvPlugged = `${kvFactor} × ${model.fullAttnLayers} × ${model.kvHeads} × ${model.headDim} × ${bLabel}${extraKv > 0 ? ` + ${extraKv} B` : ""} = ${kvKiB.toFixed(1)} KiB/tok`;
    kvRows.push(
      {
        labelHtml:
          kvFactor === 1
            ? "Shared K=V × global layers (1 × L<sub>attn</sub>)"
            : "K &amp; V × attention layers (2 × L<sub>attn</sub>)",
        value: `${kvFactor} × ${model.fullAttnLayers}`,
      },
      { labelHtml: "KV heads × head dim (h<sub>kv</sub> × d<sub>h</sub>)", value: `${model.kvHeads} × ${model.headDim}` },
      { labelHtml: "Element size (b<sub>elem</sub>)", value: bLabel },
    );
    if (extraKv > 0) {
      kvRows.push({ labelHtml: "Sparse indexer keys (B<sub>idx</sub>)", value: `+${extraKv.toLocaleString("en-US")} B/tok` });
    }
    if (nc0?.gpuReplication > 1) {
      kvPlugged += ` (${nc0.gpuReplication}× in GPU HBM at TP=${nc0.tp} > ${model.kvHeads} KV heads)`;
    }
    if (model.fixedStateBytes > 0) {
      const stateKind = model.paradigm === "hybrid" ? "Fixed linear-attn state" : "Capped SWA window state";
      kvPlugged += ` + ${formatBytes(model.fixedStateBytes)} ${model.paradigm === "hybrid" ? "recurrent checkpoint" : "SWA state"}`;
      kvRows.push({ labelHtml: stateKind, value: `+${formatBytes(model.fixedStateBytes)} / chat` });
    }
  } else if (model.paradigm === "mla" || model.paradigm === "hybrid-mla") {
    const idxSuffix = extraKv > 0 ? " + B_idx" : "";
    const idxHtml = extraKv > 0 ? " + B<sub>idx</sub>" : "";
    kvFormula = `B_tok = L_mla × (d_latent + d_rope) × b_elem${idxSuffix} (DP-Attn: 1×)`;
    kvFormulaHtml = `B<sub>tok</sub> = L<sub>mla</sub> × (d<sub>latent</sub> + d<sub>rope</sub>) × b<sub>elem</sub>${idxHtml}`;
    kvSummary =
      "Multi-Head Latent Attention compresses K/V into one compact latent vector per token (1× copy in HBM via DP-Attention).";
    kvPlugged = `${model.fullAttnLayers} × (${model.kvLatentDim} + ${model.kvRopeDim ?? 0}) × ${bLabel}${extraKv > 0 ? ` + ${extraKv} B` : ""} = ${kvKiB.toFixed(1)} KiB/tok`;
    kvRows.push(
      { labelHtml: "MLA layers (L<sub>mla</sub>)", value: `${model.fullAttnLayers}` },
      { labelHtml: "Latent + RoPE dim (d<sub>latent</sub> + d<sub>rope</sub>)", value: `${model.kvLatentDim} + ${model.kvRopeDim ?? 0}` },
      { labelHtml: "Element size (b<sub>elem</sub>)", value: bLabel },
    );
    if (extraKv > 0) {
      kvRows.push({ labelHtml: "Sparse indexer keys (B<sub>idx</sub>)", value: `+${extraKv.toLocaleString("en-US")} B/tok` });
    }
    if (model.fixedStateBytes > 0) {
      kvPlugged += ` + ${formatBytes(model.fixedStateBytes)} recurrent checkpoint`;
      kvRows.push({ labelHtml: "Fixed linear-attn state", value: `+${formatBytes(model.fixedStateBytes)} / chat` });
    }
  } else {
    kvFormula = "B_tok = CSA2 cross-layer packed FP4/FP8 record";
    kvFormulaHtml = "B<sub>tok</sub> = CSA2 packed record";
    kvSummary = "Cross-layer Sparse Attention (CSA2) stores a single compressed KV record per token shared across layers.";
    kvPlugged = `${cap.kvBytesPerToken} B/tok (${kvKiB.toFixed(2)} KiB/tok)`;
    kvRows.push(
      { labelHtml: "Packed record size", value: `${cap.kvBytesPerToken} B/tok` },
      { labelHtml: "Attention paradigm", value: "Cross-layer CSA2" },
    );
  }
  kvRows.push({ labelHtml: "Model weights", value: `${formatBytes(cap.weightsBytes)} (${weightPrecLabel})` });

  const safeTokensPerTurn = Number.isFinite(workload?.tokensPerTurn) && workload.tokensPerTurn > 0 ? workload.tokensPerTurn : 2048;
  const safeAvgTurns = Number.isFinite(workload?.avgTurns) && workload.avgTurns >= 1 ? workload.avgTurns : 1;
  // Turns per chat are geometric with mean `avgTurns`, and turn k carries (k - 1) turns of history,
  // so the mean cached prefix of a follow-up request is avgTurns × tokensPerTurn.
  const sampleTokens = Math.max(
    512,
    Math.min(model.maxContext ?? Infinity, Math.round(safeTokensPerTurn * Math.max(1, safeAvgTurns))),
  );
  const sampleBytes = sampleTokens * cap.kvBytesPerToken + (model.fixedStateBytes ?? 0);

  const refNode = topology.nodes[refIdx];
  if (!refNode) {
    kvRows.push({ labelHtml: "Active placement", value: "No compute nodes" });
    return [
      {
        num: "1",
        title: "KV Cache Size per Token",
        badge: kvBadge,
        summary: kvSummary,
        formula: kvFormula,
        formulaHtml: kvFormulaHtml,
        rows: kvRows,
        plugged: `${kvPlugged} · Layout: No compute nodes`,
      },
      {
        num: "2",
        title: "Unique Cluster Token Capacity",
        badge: `${formatTokens(cap.tokens.total)} tok`,
        summary: "Under write-through caching, slower tiers mirror hotter tiers—unique tokens equal the largest tier, not their sum.",
        formula: "Unique_Tokens = max(Σ_active_groups envelope, Shared) / B_tok",
        formulaHtml: "Unique = max(∑<sub>groups</sub> Tier<sub>max</sub>, Shared) ÷ B<sub>tok</sub>",
        rows: [{ labelHtml: "Cluster status", value: "0 compute nodes" }],
        note: "Add a Compute Node from the left palette to calculate tier capacities.",
        noteKind: "info",
        plugged: `GPU HBM: 0 tok · Cluster unique envelope: ${formatTokens(cap.tokens.total)} tok (add a Compute Node to start)`,
      },
      {
        num: "3",
        title: "Cache Read Time",
        badge: `${formatTokens(sampleTokens)} tok · ${formatBytes(sampleBytes)}`,
        summary: "Time to pull a cached prefix into GPU HBM: fixed latency plus transfer time (and PCIe staging if non-RDMA).",
        formula: "T_read = t_0 + Bytes / BW_tier (+ Bytes / BW_host if staged)",
        formulaHtml: "T<sub>read</sub> = t<sub>0</sub> + Bytes ÷ BW<sub>tier</sub> (+ Bytes ÷ BW<sub>host</sub>)",
        rows: [],
        note: "Add at least one Compute Node to compare RAM, NVMe, and peer fabric read times.",
        noteKind: "info",
        plugged: "Add at least one Compute Node to calculate host RAM and peer fabric read latencies.",
      },
      {
        num: "4",
        title: "Eviction Recompute Penalty",
        badge: "—",
        summary: "One evicted block breaks causal prefix reuse, forcing the GPU to re-run prefill from that point onward.",
        formula: "T_recompute = (2·P_active·N + 2·L_attn·W·N²) / Peak_FLOPS",
        formulaHtml: "T<sub>recompute</sub> = (2·P<sub>active</sub>·N + 2·L<sub>attn</sub>·W·N<sup>2</sup>) ÷ FLOPS<sub>peak</sub>",
        rows: [],
        note: "Add at least one Compute Node to calculate evicted prefix recompute time.",
        noteKind: "info",
        plugged: "Add at least one Compute Node to calculate evicted prefix recompute time.",
      },
    ];
  }

  const refTp = nc0?.tp ?? refNode.gpuCount;
  const refPp = cap.pp;
  const refTotalGpus =
    cap.placement === "pipeline" && cap.pipelineGroups[0]
      ? cap.pipelineGroups[0].reduce((sum, ni) => sum + cap.nodes[ni].tp, 0)
      : refTp;
  const gpu = GPUS[refNode.gpuId];
  const fabric = FABRICS[topology.fabricId];

  const activeIndices = cap.nodes.map((nc, i) => (nc.role === "active" ? i : -1)).filter((i) => i >= 0);
  const activeCount = activeIndices.length;
  const ramActiveIndices = activeIndices.filter((i) => cap.nodes[i].ramBytes > 0);
  const nvmeActiveIndices = activeIndices.filter((i) => cap.nodes[i].nvmeBytes > 0);
  const nvmeRefIdx = nvmeActiveIndices.length > 0 ? nvmeActiveIndices[0] : -1;
  const nvmeRefNode = nvmeRefIdx >= 0 ? topology.nodes[nvmeRefIdx] : null;
  const nvmeRefGpus =
    nvmeRefIdx >= 0
      ? cap.placement === "pipeline"
        ? refTotalGpus
        : cap.nodes[nvmeRefIdx].tp
      : refTotalGpus;

  const ramT = theoreticalReadTimeS("ram", sampleBytes, refNode, topology, { activeGpus: refTotalGpus, pp: refPp });
  const peerKey = cap.nvlinkActive ? "peer-nvl" : "peer";
  const peerT = theoreticalReadTimeS(peerKey, sampleBytes, refNode, topology, {
    activeGpus: refTotalGpus,
    pp: refPp,
    peerNode: refNode,
    peerSourceTier: "gpu",
  });
  const nvmeT = nvmeRefNode?.nvme
    ? theoreticalReadTimeS("nvme", sampleBytes, nvmeRefNode, topology, { activeGpus: nvmeRefGpus, pp: refPp })
    : null;
  const sharedT = topology.shared
    ? theoreticalReadTimeS("shared", sampleBytes, refNode, topology, { activeGpus: refTotalGpus, pp: refPp })
    : null;
  // One request's prefill passes through the PP stages one after another, so its latency is bounded by
  // the FLOPs of a single stage (refTotalGpus / pp), not by the aggregate FLOPs of every stage.
  const refStageGpus = Math.max(1, Math.round(refTotalGpus / Math.max(1, refPp)));
  const recomputeS = theoreticalRecomputeS(sampleTokens, sampleTokens, model, p, refNode, refStageGpus);

  const layoutLabel =
    cap.placement === "pipeline"
      ? `${cap.totalReplicas}× PP=${cap.pp} (${refTotalGpus} GPUs/inst)`
      : cap.placement === "replicated"
        ? `${cap.totalReplicas}× replica${cap.totalReplicas > 1 ? "s" : ""} (TP=${refTp})`
        : "Weights overflow";
  kvRows.push({ labelHtml: "Active placement", value: layoutLabel, emphasis: true });

  const kvNote =
    nc0?.gpuReplication > 1
      ? `At TP=${nc0.tp} (> ${model.kvHeads} KV heads), KV heads replicate ${nc0.gpuReplication}× in GPU HBM, while RAM/NVMe/Shared stay deduplicated (1×).`
      : null;

  const partialSuffix = (subsetCount) =>
    activeCount > 1 && subsetCount > 0 && subsetCount < activeCount ? ` (${subsetCount}/${activeCount} nodes)` : "";

  // Card 2 rows: per-tier write-through capacity breakdown
  const capRows = [
    { labelHtml: "GPU HBM (after weights)", dot: "#2563eb", value: `${formatBytes(cap.bytes.gpu)} · ${formatTokens(cap.tokens.gpu)}` },
    {
      labelHtml: `Host RAM${partialSuffix(ramActiveIndices.length)}`,
      dot: "#0d9488",
      value: cap.bytes.ram > 0 ? `${formatBytes(cap.bytes.ram)} · ${formatTokens(cap.tokens.ram)}` : "Off",
      muted: cap.bytes.ram <= 0,
    },
  ];
  if (cap.bytes.nvme > 0) {
    capRows.push({
      labelHtml: `Local NVMe${partialSuffix(nvmeActiveIndices.length)}`,
      dot: "#d97706",
      value: `${formatBytes(cap.bytes.nvme)} · ${formatTokens(cap.tokens.nvme)}`,
    });
  }
  if (cap.bytes.shared > 0) {
    capRows.push({ labelHtml: "Shared Store", dot: "#4f46e5", value: `${formatBytes(cap.bytes.shared)} · ${formatTokens(cap.tokens.shared)}` });
  }
  capRows.push({
    labelHtml: "Unique cluster envelope",
    value: `${formatBytes(cap.bytes.total)} · ${formatTokens(cap.tokens.total)} tok`,
    emphasis: true,
  });

  // Card 3 rows: tier-by-tier read latency comparison for `sampleTokens`
  const peerLabel = cap.nvlinkActive
    ? "NVL72 Peer HBM"
    : cap.nvlinkExceeded
      ? `Scale-Out IB (>${fabric.nvlinkDomainMaxGpus} GPUs)`
      : `${fabric.shortName} Peer`;
  const peerSub = cap.nvlinkActive
    ? `${formatBw(peerT.effectiveBwGBs)} · direct`
    : `${formatBw(peerT.effectiveBwGBs)}${peerT.stageS > 0 ? " + PCIe" : " · RDMA"}`;

  const readRows = [
    // A local GPU hit is already resident in the replica's HBM: attention reads it in place, nothing is copied
    { labelHtml: "GPU HBM", sub: "already resident · no copy", dot: "#2563eb", value: "0 ms" },
    {
      labelHtml: `Host RAM${partialSuffix(ramActiveIndices.length)}`,
      sub: `${gpu.hostBusLabel} · ${formatBw(ramT.effectiveBwGBs)}`,
      dot: "#0d9488",
      value: formatMs(ramT.totalS * 1000),
    },
    { labelHtml: peerLabel, sub: peerSub, dot: cap.nvlinkActive ? "#059669" : "#7c3aed", value: formatMs(peerT.totalS * 1000) },
  ];
  if (nvmeT && nvmeRefNode?.nvme) {
    const nt = NVME_TIERS[nvmeRefNode.nvme.tierId];
    readRows.push({
      labelHtml: `${nt.shortName}${partialSuffix(nvmeActiveIndices.length)}`,
      sub: `${formatBw(nvmeT.effectiveBwGBs)}${nvmeT.stageS > 0 ? " + PCIe" : " · GDS"}`,
      dot: "#d97706",
      value: formatMs(nvmeT.totalS * 1000),
    });
  }
  if (sharedT) {
    const st = SHARED_TIERS[topology.shared.tierId];
    readRows.push({
      labelHtml: st.shortName,
      sub: `${formatBw(sharedT.effectiveBwGBs)}${sharedT.stageS > 0 ? " + PCIe" : " · RDMA"}`,
      dot: "#4f46e5",
      value: formatMs(sharedT.totalS * 1000),
    });
  }

  const nvlNote = cap.nvlinkNonNativeGpus
    ? " (Note: real NVL72 requires GB200/VR200 trays; shown theoretically on current GPUs)"
    : "";
  const readNote = cap.nvlinkNonNativeGpus
    ? "Real NVLink 72 requires GB200/VR200 trays; shown theoretically on current GPUs."
    : cap.nvlinkExceeded
      ? `Cluster exceeds ${fabric.nvlinkDomainMaxGpus}-GPU NVLink domain — peer reads fall back to scale-out 100 GB/s/GPU InfiniBand.`
      : null;

  // Card 4 rows + direct speedup insight vs fastest offload tier
  const perGpuTflops = p === "fp4" ? (gpu.tflopsFp4 ?? gpu.tflopsFp8) : p === "fp8" ? gpu.tflopsFp8 : gpu.tflopsBf16;
  const peakTflops = refStageGpus * perGpuTflops;
  const peakLabel = refPp > 1 ? `${refStageGpus}× ${gpu.shortName} per PP stage` : `${refStageGpus}× ${gpu.shortName}`;
  const computePrecLabel = p === "fp4" ? (gpu.tflopsFp4 > gpu.tflopsFp8 ? "FP4" : "FP4→FP8") : p.toUpperCase();
  const recomputeMs = recomputeS * 1000;
  const compareTier = cap.bytes.ram > 0 ? { name: "Host RAM", ms: ramT.totalS * 1000 } : null;
  const ratio = compareTier && compareTier.ms > 0 ? recomputeMs / compareTier.ms : null;
  const speedupStr =
    ratio != null && ratio >= 1.5
      ? `${ratio >= 10 ? Math.round(ratio) : ratio.toFixed(1)}× slower than reading ${compareTier.name} (${formatMs(compareTier.ms)}). `
      : "";

  return [
    {
      num: "1",
      title: "KV Cache Size per Token",
      badge: kvBadge,
      summary: kvSummary,
      formula: kvFormula,
      formulaHtml: kvFormulaHtml,
      rows: kvRows,
      note: kvNote,
      noteKind: "info",
      plugged: `${kvPlugged} · Layout: ${layoutLabel}`,
    },
    {
      num: "2",
      title: "Unique Cluster Token Capacity",
      badge: `${formatTokens(cap.tokens.total)} tok`,
      summary: "Slower tiers keep write-through copies of hotter tiers, so unique tokens equal the largest tier—not the sum of all tiers.",
      formula: "Unique_Tokens = max(Σ_active_groups envelope, Shared) / B_tok",
      formulaHtml: "Unique = max(∑<sub>groups</sub> Tier<sub>max</sub>, Shared) ÷ B<sub>tok</sub>",
      rows: capRows,
      note: "Hit rate, read latency, and eviction rate roll over a 30-minute simulated window.",
      noteKind: "info",
      plugged: `GPU HBM: ${formatTokens(cap.tokens.gpu)} tok · Cluster unique envelope: ${formatTokens(cap.tokens.total)} tok (30m rolling metrics)`,
    },
    {
      num: "3",
      title: "Cache Read Time",
      badge: `${formatTokens(sampleTokens)} tok · ${formatBytes(sampleBytes)}`,
      summary: "Time to load a typical cached prefix into GPU HBM: fixed latency plus transfer time (and PCIe staging when non-RDMA).",
      formula: "T_read = t_0 + Bytes / BW_tier (+ Bytes / BW_host if staged)",
      formulaHtml: "T<sub>read</sub> = t<sub>0</sub> + Bytes ÷ BW<sub>tier</sub> (+ Bytes ÷ BW<sub>host</sub>)",
      rows: readRows,
      note: readNote,
      noteKind: readNote ? "warn" : null,
      plugged: `Host RAM (${gpu.hostBusLabel}): ${formatMs(ramT.totalS * 1000)} · ${peerLabel}: ${formatMs(peerT.totalS * 1000)}${nvlNote}`,
    },
    {
      num: "4",
      title: "Eviction Recompute Penalty",
      badge: formatMs(recomputeMs),
      summary: "Any evicted prefix block breaks causal attention, forcing the GPU to re-run prefill (linear + quadratic attention FLOPs) from that block.",
      formula: "T_recompute = (2·P_active·N + 2·L_attn·W·N²) / Peak_FLOPS",
      formulaHtml: "T<sub>recompute</sub> = (2·P<sub>active</sub>·N + 2·L<sub>attn</sub>·W·N<sup>2</sup>) ÷ FLOPS<sub>peak</sub>",
      rows: [
        { labelHtml: "Evicted prefix (N)", value: `${formatTokens(sampleTokens)} tokens` },
        { labelHtml: "Active parameters (P<sub>active</sub>)", value: formatParams(model.activeParams) },
        { labelHtml: `Peak compute (${peakLabel} ${computePrecLabel})`, value: `${Math.round(peakTflops).toLocaleString("en-US")} TFLOP/s` },
        { labelHtml: "Theoretical recompute time", value: formatMs(recomputeMs), emphasis: true },
      ],
      note: `${speedupStr}Real serving stacks reach ~50–80% of datasheet peak FLOPS, and a busy GPU must first finish its queued work, making cache misses even costlier.`,
      noteKind: "tip",
      plugged: `Recomputing ${formatTokens(sampleTokens)} evicted tokens on ${peakLabel}: ${formatMs(recomputeMs)} (real stacks hit ~50–80% of peak)`,
    },
  ];
}
