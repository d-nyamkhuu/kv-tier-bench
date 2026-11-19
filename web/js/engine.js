// Pure real-time discrete-event production KV cache simulator (DOM-free, deterministic with seed).
// Models real production LLM serving behavior with theoretical datasheet hardware physics:
//   - Production async write-through (inclusive) tier hierarchy: GPU HBM -> Host RAM -> Local NVMe -> Shared Store
//   - Strict contiguous causal prefix lookup (stops at first miss) & reverse-order LRU (root stays MRU on every turn)
//   - Exact unique block tracking (cluster eviction triggers only when the final copy leaves all tiers)
//   - Multi-replica intra-node TP packing (shared node RAM/NVMe) & multi-node Pipeline Parallelism (PP, all-stage check)
//   - Bidirectional peer TX/RX fabric contention + isolated external NIC lane for S3/Shared + NVLink 72 MNNVL
//   - Hybrid linear-attention fixed recurrent checkpoint per sequence (strips stale prior-turn checkpoints)
//   - Shared cross-user system prompt prefix pool (512-tok app prompts for 50% of chats when turn >= 1024 tok)
//   - Active-sequence GPU HBM pinning (safely released on topology changes) & Cache-Aware load-balanced routing
//   - Rolling 30-minute metrics (hitRate, tokenShare, avgCacheReadMs, avgEffectivePrefixMs, GPU queue & load) across all requests
//   - Unbounded per-instance GPU queue: recompute waits for queued work, so overload shows up in miss time

import { cloneTopology, DEFAULT_WORKLOAD, FABRICS, GB, MODELS } from "./catalog.js";
import {
  computeClusterCapacity,
  nodeFabricBwGBs,
  resolveModelPrecision,
  theoreticalReadTimeS,
  REPLY_FRACTION,
  theoreticalRecomputeS,
  theoreticalTurnComputeS,
} from "./physics.js";

export const BLOCK_TOKENS = 512;
export const ROLLING_WINDOW_S = 1800; // 30 simulated minutes
const GPU_LOAD_WINDOW_S = 300; // GPU load reacts over the last 5 simulated minutes
const SYSTEM_PROMPT_BLOCKS = 1; // 512-token shared system prompt for 50% of chats (leaves user input cold)
const SHARED_SYSTEM_APPS = 3;
const MAX_LOG_ENTRIES = 10;
const MAX_VISUAL_EVENTS = 64;
const TIER_KEYS = ["gpu", "peer-nvl", "ram", "peer", "nvme", "shared", "miss", "cold"];

/** Hybrid models whose linear-attention / Mamba layers carry a recurrent state that must be checkpointed. */
function isRecurrentModel(model) {
  return (model.paradigm === "hybrid" || model.paradigm === "hybrid-mla") && (model.fixedStateBytes ?? 0) > 0;
}

function createEmptyRollingBucket(sec = 0) {
  return {
    sec,
    totalPromptTokens: 0,
    hitTokens: 0,
    missTokens: 0,
    evictedTokens: 0,
    requestCount: 0,
    gpuQueueMsSum: 0,
    gpuBusyS: 0,
    hitCount: 0,
    cacheReadMsSum: 0,
    effCount: 0,
    effPrefixMsSum: 0,
    tierTokens: Object.fromEntries(TIER_KEYS.map((k) => [k, 0])),
    tierMsCount: Object.fromEntries(TIER_KEYS.map((k) => [k, 0])),
    tierMsSum: Object.fromEntries(TIER_KEYS.map((k) => [k, 0])),
  };
}

/**
 * O(1) byte-bounded LRU store with optional active-sequence pinning and add/evict hooks.
 */
export class LRUStore {
  constructor(capacityBytes = 0, { onAdd = null, onEvict = null } = {}) {
    this.cap = Math.max(0, capacityBytes);
    this.onAdd = onAdd;
    this.onEvict = onEvict;
    this.map = new Map();
    this.pinCounts = new Map();
    this.head = null; // least recently used
    this.tail = null; // most recently used
    this.usedBytes = 0;
    this.usedTokens = 0;
    this.pinnedBytes = 0;
  }

  has(id) {
    return this.map.has(id);
  }

  get(id) {
    return this.map.get(id)?.entry ?? null;
  }

  get size() {
    return this.map.size;
  }

  pin(id) {
    const prev = this.pinCounts.get(id) ?? 0;
    this.pinCounts.set(id, prev + 1);
    if (prev === 0) {
      const node = this.map.get(id);
      if (node) this.pinnedBytes += node.entry.bytes;
    }
  }

  unpin(id) {
    const prev = this.pinCounts.get(id) ?? 0;
    if (prev <= 1) {
      if (prev === 1) {
        const node = this.map.get(id);
        if (node) this.pinnedBytes = Math.max(0, this.pinnedBytes - node.entry.bytes);
      }
      this.pinCounts.delete(id);
    } else {
      this.pinCounts.set(id, prev - 1);
    }
  }

  clearPins() {
    this.pinCounts.clear();
    this.pinnedBytes = 0;
  }

  /**
   * Adjusts an existing entry's stored byte size in place without reordering (used to strip
   * superseded recurrent-state checkpoints from prior turns on hybrid linear models).
   */
  shrinkEntry(id, newBytes) {
    const node = this.map.get(id);
    if (!node || newBytes >= node.entry.bytes) return;
    const delta = node.entry.bytes - newBytes;
    node.entry = { ...node.entry, bytes: newBytes };
    this.usedBytes = Math.max(0, this.usedBytes - delta);
    if (this.pinCounts.has(id)) {
      this.pinnedBytes = Math.max(0, this.pinnedBytes - delta);
    }
  }

  touch(id) {
    const node = this.map.get(id);
    if (!node || node === this.tail) return;
    this.#unlink(node);
    this.#append(node);
  }

  delete(id) {
    const node = this.map.get(id);
    if (!node) return null;
    this.#unlink(node);
    this.map.delete(id);
    if (this.pinCounts.has(id)) {
      this.pinnedBytes = Math.max(0, this.pinnedBytes - node.entry.bytes);
      this.pinCounts.delete(id);
    }
    this.usedBytes -= node.entry.bytes;
    this.usedTokens -= node.entry.tokens;
    this.onEvict?.(node.entry);
    return node.entry;
  }

  put(entry) {
    const evicted = [];
    if (this.cap <= 0 || entry.bytes > this.cap) {
      evicted.push(entry);
      return evicted;
    }
    const existing = this.map.get(entry.id);
    if (existing) {
      this.#unlink(existing);
      const delta = entry.bytes - existing.entry.bytes;
      this.usedBytes += delta;
      this.usedTokens += entry.tokens - existing.entry.tokens;
      if (this.pinCounts.has(entry.id)) this.pinnedBytes = Math.max(0, this.pinnedBytes + delta);
      existing.entry = entry;
      this.#append(existing);
    } else {
      const node = { id: entry.id, entry, prev: null, next: null };
      this.map.set(entry.id, node);
      this.usedBytes += entry.bytes;
      this.usedTokens += entry.tokens;
      if (this.pinCounts.has(entry.id)) this.pinnedBytes += entry.bytes;
      this.#append(node);
      this.onAdd?.(entry);
    }
    this.#evictToCap(evicted);
    return evicted;
  }

  resize(newCapBytes) {
    this.cap = Math.max(0, newCapBytes);
    const evicted = [];
    this.#evictToCap(evicted);
    return evicted;
  }

  clear() {
    for (let n = this.head; n; n = n.next) {
      this.onEvict?.(n.entry);
    }
    this.map.clear();
    this.pinCounts.clear();
    this.head = null;
    this.tail = null;
    this.usedBytes = 0;
    this.usedTokens = 0;
    this.pinnedBytes = 0;
  }

  keysOldestFirst() {
    const out = [];
    for (let n = this.head; n; n = n.next) out.push(n.id);
    return out;
  }

  #evictToCap(evicted) {
    let cursor = this.head;
    while (this.usedBytes > this.cap && cursor) {
      const next = cursor.next;
      if (!this.pinCounts.has(cursor.id)) {
        evicted.push(this.#removeNode(cursor));
      }
      cursor = next;
    }
    while (this.usedBytes > this.cap && this.head) {
      evicted.push(this.#removeNode(this.head));
    }
  }

  #removeNode(node) {
    this.#unlink(node);
    this.map.delete(node.id);
    if (this.pinCounts.has(node.id)) {
      this.pinnedBytes = Math.max(0, this.pinnedBytes - node.entry.bytes);
      this.pinCounts.delete(node.id);
    }
    this.usedBytes -= node.entry.bytes;
    this.usedTokens -= node.entry.tokens;
    this.onEvict?.(node.entry);
    return node.entry;
  }

  #unlink(n) {
    if (n.prev) n.prev.next = n.next;
    else this.head = n.next;
    if (n.next) n.next.prev = n.prev;
    else this.tail = n.prev;
    n.prev = null;
    n.next = null;
  }

  #append(n) {
    n.prev = this.tail;
    if (this.tail) this.tail.next = n;
    else this.head = n;
    this.tail = n;
  }
}

class MinHeap {
  constructor() {
    this.a = [];
  }
  get size() {
    return this.a.length;
  }
  peek() {
    return this.a[0] ?? null;
  }
  clear() {
    this.a.length = 0;
  }
  push(item) {
    const a = this.a;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].t <= a[i].t) break;
      [a[p], a[i]] = [a[i], a[p]];
      i = p;
    }
  }
  pop() {
    const a = this.a;
    if (!a.length) return null;
    const top = a[0];
    const last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      const n = a.length;
      for (;;) {
        let m = i;
        const l = 2 * i + 1;
        const r = l + 1;
        if (l < n && a[l].t < a[m].t) m = l;
        if (r < n && a[r].t < a[m].t) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]];
        i = m;
      }
    }
    return top;
  }
}

function mulberry32(seed = 42) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sanitizeWorkload(raw) {
  const w = { ...DEFAULT_WORKLOAD, ...(raw ?? {}) };
  const num = (v, fallback, min, max) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  return {
    requestRatePerMin: num(w.requestRatePerMin, DEFAULT_WORKLOAD.requestRatePerMin, 1, 10000),
    avgTurns: num(w.avgTurns, DEFAULT_WORKLOAD.avgTurns, 1, 100),
    thinkTimeS: num(w.thinkTimeS, DEFAULT_WORKLOAD.thinkTimeS, 1, 3600),
    tokensPerTurn: Math.max(BLOCK_TOKENS, Math.round(num(w.tokensPerTurn, DEFAULT_WORKLOAD.tokensPerTurn, BLOCK_TOKENS, 131072) / BLOCK_TOKENS) * BLOCK_TOKENS),
    routing: w.routing === "cache-aware" ? "cache-aware" : "round-robin",
    sharedSystemPrompt: Boolean(w.sharedSystemPrompt),
  };
}

export class KVClusterSim {
  constructor({ topology, modelId = "qwen3-32b", precision = "bf16", workload = DEFAULT_WORKLOAD, seed = 42 } = {}) {
    this.seed = seed;
    this.topology = cloneTopology(topology);
    this.modelId = modelId;
    this.precision = resolveModelPrecision(MODELS[modelId], precision);
    this.workload = sanitizeWorkload(workload);
    this.reset();
  }

  reset() {
    this.precision = resolveModelPrecision(MODELS[this.modelId], this.precision);
    this.rand = mulberry32(this.seed);
    this.now = 0;
    this.nextConvId = 1;
    this.routingCounter = 0;
    this.newConvEpoch = 0;
    this.nextNewConvAt = Infinity;
    this.queue = new MinHeap();
    this.visualEvents = [];
    this.recentLog = [];
    this.rollingBuckets = [];
    this.rollingHead = 0;
    this.rollingTotals = createEmptyRollingBucket(0);
    this.metricsStartS = 0;
    this.fabricTrafficWindow = [];

    this.blockCopyCount = new Map();
    this.uniqueResidentTokens = 0;

    this.capacity = computeClusterCapacity(this.topology, this.modelId, this.precision);
    this.#initStores();
    this.#initStats();

    if (this.capacity.fits) {
      this.#scheduleNextNewConversation(0, { initial: true });
    }
  }

  #storeHooks(tierName, nodeIdx) {
    return {
      onAdd: (entry) => {
        const prev = this.blockCopyCount.get(entry.id) ?? 0;
        this.blockCopyCount.set(entry.id, prev + 1);
        if (prev === 0) this.uniqueResidentTokens += entry.logicalTokens ?? entry.tokens;
      },
      onEvict: (entry) => {
        const prev = this.blockCopyCount.get(entry.id) ?? 1;
        const remaining = prev - 1;
        if (remaining <= 0) {
          this.blockCopyCount.delete(entry.id);
          this.uniqueResidentTokens = Math.max(0, this.uniqueResidentTokens - (entry.logicalTokens ?? entry.tokens));
          if (!this._suppressEvictionStats) {
            const evTok = entry.logicalTokens ?? entry.tokens;
            this.stats.evictedBlocks++;
            this.stats.evictedTokens += evTok;
            this.#recordRollingEviction(evTok);
            if (!this._muteVisual) {
              this.#pushVisualEvent({
                kind: "evict",
                fromTier: tierName,
                nodeIdx,
                tokens: evTok,
              });
            }
          }
        } else {
          this.blockCopyCount.set(entry.id, remaining);
        }
      },
    };
  }

  #initStores() {
    const cap = this.capacity;
    this.nodeStores = cap.nodes.map((nc, ni) => {
      const repCount = Math.max(1, nc.replicasPerNode);
      return {
        id: nc.id,
        gpuReplicas: Array.from({ length: repCount }, () => new LRUStore(nc.kvPerReplicaBytes, this.#storeHooks("gpu", ni))),
        ram: new LRUStore(nc.ramBytes, this.#storeHooks("ram", ni)),
        nvme: new LRUStore(nc.nvmeBytes, this.#storeHooks("nvme", ni)),
        hostLaneFree: 0,
        nvmeLaneFree: 0,
        fabricTxFree: 0,
        fabricRxFree: 0,
        extNicRxFree: 0,
      };
    });
    this.sharedStore = new LRUStore(cap.bytes.shared, this.#storeHooks("shared", -1));
    this.instances = [];
    this.#rebuildInstances();
  }

  #rebuildInstances() {
    const cap = this.capacity;
    const prevInstances = this.instances ?? [];
    const prevByKey = new Map(prevInstances.map((inst) => [inst.key, inst]));
    const nextKeys = new Set();
    const instances = [];

    if (cap.placement === "pipeline") {
      const pp = cap.pp;
      for (const nodeIndices of cap.pipelineGroups) {
        const key = `pp:${nodeIndices.map((i) => this.nodeStores[i].id).join("+")}`;
        nextKeys.add(key);
        const prev = prevByKey.get(key);
        const totalGpus = nodeIndices.reduce((sum, i) => sum + cap.nodes[i].tp, 0);
        instances.push({
          key,
          primaryNode: nodeIndices[0],
          nodeIndices,
          replicaIdx: 0,
          tp: cap.nodes[nodeIndices[0]].tp,
          pp,
          totalGpus,
          computeLaneFree: prev?.computeLaneFree ?? this.now,
          pinnedReleases: prev?.pinnedReleases ?? [],
        });
      }
    } else if (cap.placement === "replicated") {
      const maxReps = Math.max(0, ...this.nodeStores.map((s, ni) => (cap.nodes[ni].role === "active" ? s.gpuReplicas.length : 0)));
      for (let r = 0; r < maxReps; r++) {
        for (let ni = 0; ni < this.nodeStores.length; ni++) {
          const nc = cap.nodes[ni];
          if (nc.role !== "active" || r >= this.nodeStores[ni].gpuReplicas.length) continue;
          const key = `rep:${this.nodeStores[ni].id}:${r}`;
          nextKeys.add(key);
          const prev = prevByKey.get(key);
          instances.push({
            key,
            primaryNode: ni,
            nodeIndices: [ni],
            replicaIdx: r,
            tp: nc.tp,
            pp: 1,
            totalGpus: nc.tp,
            computeLaneFree: prev?.computeLaneFree ?? this.now,
            pinnedReleases: prev?.pinnedReleases ?? [],
          });
        }
      }
    }

    // Release pins belonging to any instance that disappeared or changed placement/PP depth (prevents pin leaks)
    const droppedAny = prevInstances.some((inst) => !nextKeys.has(inst.key));
    if (droppedAny) {
      for (const store of this.nodeStores) {
        for (const rep of store.gpuReplicas) rep.clearPins();
      }
      for (const inst of instances) {
        inst.pinnedReleases = [];
      }
    }

    this.instances = instances;
  }

  #initStats() {
    this.stats = {
      requestsTotal: 0,
      followUpRequests: 0,
      hitRequests: 0,
      evictedMissRequests: 0,
      promptTokensTotal: 0,
      hitTokensTotal: 0,
      evictedMissTokens: 0,
      evictedBlocks: 0,
      evictedTokens: 0,
      overloadSpills: 0,
      spills: { gpuToRam: 0, ramToNvme: 0, toShared: 0 },
      tokensByTier: Object.fromEntries(TIER_KEYS.map((k) => [k, 0])),
      tierReadSamples: Object.fromEntries(TIER_KEYS.map((k) => [k, { count: 0, totalMs: 0 }])),
      cumCacheReadMs: 0,
      effectiveRequests: 0,
      cumEffectivePrefixMs: 0,
    };
  }

  /**
   * Hot-update hardware topology without losing resident cached blocks or leaking active pins.
   */
  updateTopology(nextTopology) {
    const prevById = new Map(this.nodeStores.map((s) => [s.id, s]));
    const hadFit = this.capacity.fits;
    this.topology = cloneTopology(nextTopology);
    this.capacity = computeClusterCapacity(this.topology, this.modelId, this.precision);

    const nextIds = new Set(this.capacity.nodes.map((n) => n.id));
    this._suppressEvictionStats = true;
    for (const oldStore of this.nodeStores) {
      if (!nextIds.has(oldStore.id)) {
        for (const rep of oldStore.gpuReplicas) rep.clear();
        oldStore.ram.clear();
        oldStore.nvme.clear();
      }
    }
    this._suppressEvictionStats = false;

    const newStores = [];
    for (let ni = 0; ni < this.capacity.nodes.length; ni++) {
      const nc = this.capacity.nodes[ni];
      const existing = prevById.get(nc.id);
      const desiredReps = Math.max(1, nc.replicasPerNode);
      if (existing) {
        existing.ram.onEvict = this.#storeHooks("ram", ni).onEvict;
        existing.nvme.onEvict = this.#storeHooks("nvme", ni).onEvict;
        while (existing.gpuReplicas.length < desiredReps) {
          existing.gpuReplicas.push(new LRUStore(nc.kvPerReplicaBytes, this.#storeHooks("gpu", ni)));
        }
        this._suppressEvictionStats = true;
        while (existing.gpuReplicas.length > desiredReps) {
          existing.gpuReplicas.pop().clear();
        }
        this._suppressEvictionStats = false;
        for (const rep of existing.gpuReplicas) {
          rep.onEvict = this.#storeHooks("gpu", ni).onEvict;
        }
        newStores.push(existing);
      } else {
        newStores.push({
          id: nc.id,
          gpuReplicas: Array.from({ length: desiredReps }, () => new LRUStore(nc.kvPerReplicaBytes, this.#storeHooks("gpu", ni))),
          ram: new LRUStore(nc.ramBytes, this.#storeHooks("ram", ni)),
          nvme: new LRUStore(nc.nvmeBytes, this.#storeHooks("nvme", ni)),
          hostLaneFree: this.now,
          nvmeLaneFree: this.now,
          fabricTxFree: this.now,
          fabricRxFree: this.now,
          extNicRxFree: this.now,
        });
      }
    }
    this.nodeStores = newStores;
    this.#rebuildInstances();

    // Resize bottom-up (shared -> nvme -> ram -> gpu)
    this.sharedStore.resize(this.capacity.bytes.shared);
    for (let i = 0; i < this.nodeStores.length; i++) {
      const nc = this.capacity.nodes[i];
      const store = this.nodeStores[i];
      store.nvme.resize(nc.nvmeBytes);
      store.ram.resize(nc.ramBytes);
      for (const rep of store.gpuReplicas) {
        rep.resize(nc.kvPerReplicaBytes);
      }
    }

    if (!hadFit && this.capacity.fits && (this.queue.size === 0 || !Number.isFinite(this.nextNewConvAt))) {
      this.#scheduleNextNewConversation(this.now);
    }
  }

  updateWorkload(patch) {
    this.workload = sanitizeWorkload({ ...this.workload, ...patch });
    if (!this.capacity.fits) return;
    const ratePerS = Math.max(0.05, this.workload.requestRatePerMin / 60);
    const newConvRatePerS = ratePerS / Math.max(1, this.workload.avgTurns);
    const expectedGap = 1 / newConvRatePerS;
    // If a pending arrival was scheduled far in the future under an older slow rate, reschedule promptly
    if (this.queue.size === 0 || this.nextNewConvAt - this.now > expectedGap * 1.5) {
      this.newConvEpoch++;
      this.#scheduleNextNewConversation(this.now);
    }
  }

  /**
   * Starts a fresh measurement window (rolling + cumulative metrics) without touching cached blocks,
   * so KPIs after an experiment reflect only the new configuration.
   */
  resetMetrics() {
    this.rollingBuckets = [];
    this.rollingHead = 0;
    this.rollingTotals = createEmptyRollingBucket(0);
    this.metricsStartS = this.now;
    this.fabricTrafficWindow = [];
    this.recentLog = [];
    this.#initStats();
  }

  updateModel(modelId, precision = this.precision) {
    this.modelId = modelId;
    this.precision = resolveModelPrecision(MODELS[modelId], precision);
    this.reset();
  }

  advanceBy(dtSeconds, { maxEvents = 4000 } = {}) {
    if (!(dtSeconds > 0)) return 0;
    if (!this.capacity.fits || !this.instances.length) return 0;
    const target = this.now + dtSeconds;
    let processed = 0;
    while (this.queue.size > 0 && this.queue.peek().t <= target && processed < maxEvents) {
      const ev = this.queue.pop();
      if (ev.kind === "new-conv" && ev.epoch !== this.newConvEpoch) continue;
      this.now = ev.t;
      this.#releaseExpiredPins(this.now);
      this.#processEvent(ev);
      processed++;
    }
    // Only jump clock to target if we were not capped by maxEvents (keeps virtual clock monotonic)
    if (processed < maxEvents) this.now = target;
    this.#releaseExpiredPins(this.now);
    this.#pruneRollingWindow();
    this.#pruneFabricWindow();
    return processed;
  }

  fastForward(seconds, { hardCap = null } = {}) {
    if (!this.capacity.fits || !this.instances.length || !(seconds > 0)) return 0;
    const prevMute = this._muteVisual;
    this._muteVisual = true;
    const target = this.now + seconds;
    let processed = 0;
    const cap = hardCap ?? Math.max(25000, Math.ceil(seconds * 40));
    while (this.queue.size > 0 && this.queue.peek().t <= target && processed < cap) {
      const ev = this.queue.pop();
      if (ev.kind === "new-conv" && ev.epoch !== this.newConvEpoch) continue;
      this.now = ev.t;
      this.#releaseExpiredPins(this.now);
      this.#processEvent(ev);
      processed++;
    }
    if (processed < cap) this.now = target;
    this.#releaseExpiredPins(this.now);
    this._muteVisual = prevMute;
    this.#pruneRollingWindow();
    this.#pruneFabricWindow();
    return processed;
  }

  stepNextRequest() {
    if (!this.capacity.fits || !this.instances.length) return false;
    while (this.queue.size > 0) {
      const peek = this.queue.peek();
      if (peek.kind === "new-conv" && peek.epoch !== this.newConvEpoch) {
        this.queue.pop();
        continue;
      }
      break;
    }
    if (this.queue.size === 0) {
      this.#scheduleNextNewConversation(this.now);
    }
    const ev = this.queue.pop();
    if (!ev) return false;
    this.now = ev.t;
    this.#releaseExpiredPins(this.now);
    this.#processEvent(ev);
    this.#pruneRollingWindow();
    this.#pruneFabricWindow();
    return true;
  }

  drainVisualEvents() {
    if (!this.visualEvents.length) return [];
    const out = this.visualEvents;
    this.visualEvents = [];
    return out;
  }

  #releaseExpiredPins(now) {
    for (const inst of this.instances) {
      const list = inst.pinnedReleases;
      let i = 0;
      while (i < list.length && list[i].releaseAt <= now) {
        const rel = list[i];
        for (const ni of inst.nodeIndices) {
          const gpu = this.nodeStores[ni].gpuReplicas[inst.replicaIdx];
          for (const id of rel.blockIds) gpu.unpin(id);
        }
        i++;
      }
      if (i > 0) list.splice(0, i);
    }
  }

  #exp(mean) {
    const u = Math.max(1e-12, 1 - this.rand());
    return -Math.log(u) * mean;
  }

  #scheduleNextNewConversation(fromTime, { initial = false } = {}) {
    const ratePerS = Math.max(0.05, this.workload.requestRatePerMin / 60);
    const avgTurns = Math.max(1, this.workload.avgTurns);
    const newConvRatePerS = ratePerS / avgTurns;
    let dt = this.#exp(1 / newConvRatePerS);
    if (initial) dt = Math.min(dt, 1.0);
    const t = fromTime + dt;
    this.nextNewConvAt = t;
    this.queue.push({ kind: "new-conv", t, epoch: this.newConvEpoch });
  }

  #pickSharedSysId() {
    if (!this.workload.sharedSystemPrompt) return null;
    if (this.rand() >= 0.5) return null;
    const u = this.rand();
    if (u < 0.54) return "sys0";
    if (u < 0.81) return "sys1";
    return `sys${SHARED_SYSTEM_APPS - 1}`;
  }

  #blockIdsFor(convId, sysId, count) {
    const ids = new Array(count);
    const sharedCount = sysId && count >= 2 ? Math.min(SYSTEM_PROMPT_BLOCKS, count - 1) : 0;
    for (let j = 0; j < count; j++) {
      ids[j] = j < sharedCount ? `${sysId}:b${j}` : `c${convId}:b${j}`;
    }
    return ids;
  }

  #processEvent(ev) {
    if (ev.kind === "new-conv") {
      this.#scheduleNextNewConversation(this.now);
      const convId = this.nextConvId++;
      const sysId = this.#pickSharedSysId();
      this.#handleTurn({ convId, sysId, turn: 1, historyBlocks: 0 });
    } else if (ev.kind === "follow-up") {
      this.#handleTurn(ev);
    }
  }

  /**
   * Checks the deepest local tier across all stages of `inst` that holds `blockId`:
   * returns "gpu" | "ram" | "nvme" | null (null if any stage lacks the block locally).
   */
  #localTierForInstance(inst, blockId) {
    let worst = 0; // 0 = gpu, 1 = ram, 2 = nvme
    for (const ni of inst.nodeIndices) {
      const ns = this.nodeStores[ni];
      if (ns.gpuReplicas[inst.replicaIdx].has(blockId)) continue;
      if (ns.ram.has(blockId)) {
        if (worst < 1) worst = 1;
        continue;
      }
      if (ns.nvme.has(blockId)) {
        worst = 2;
        continue;
      }
      return null;
    }
    return worst === 0 ? "gpu" : worst === 1 ? "ram" : "nvme";
  }

  #pickInstanceIndex(blockIds, prefixBlocksCount, blockBytes, turn = 1) {
    const count = this.instances.length;
    if (count <= 1) return 0;

    if (this.workload.routing !== "cache-aware") {
      return this.routingCounter++ % count;
    }

    const queueWait = (idx) => Math.max(0, this.instances[idx].computeLaneFree - this.now);
    const gpuFill = (idx) => {
      const inst = this.instances[idx];
      let used = 0;
      let cap = 0;
      for (const ni of inst.nodeIndices) {
        const g = this.nodeStores[ni].gpuReplicas[inst.replicaIdx];
        used += g.usedBytes;
        cap += g.cap;
      }
      return cap > 0 ? used / cap : 0;
    };
    const loadScore = (idx) => queueWait(idx) + gpuFill(idx) * 0.15;

    const startOffset = this.routingCounter++ % count;
    let freestIdx = startOffset;
    let freestScore = loadScore(startOffset);
    for (let step = 1; step < count; step++) {
      const idx = (startOffset + step) % count;
      const sc = loadScore(idx);
      if (sc + 1e-6 < freestScore) {
        freestScore = sc;
        freestIdx = idx;
      }
    }

    // Turn 1 new conversations balance onto the least-loaded / least-filled replica
    if (turn === 1 || prefixBlocksCount <= 0) return freestIdx;

    // 2. Locate the best home replica holding the longest local prefix (GPU > RAM > NVMe,
    // falling back to earlier blocks if the tail spilled, so local NVMe / partial hits stay on home).
    const probeIndices = [prefixBlocksCount - 1];
    if (prefixBlocksCount > 2) probeIndices.push(Math.floor(prefixBlocksCount / 2));
    if (prefixBlocksCount > 1) probeIndices.push(0);

    let homeIdx = -1;
    let homeTier = null;
    let bestHomeScore = Infinity;

    for (const pIdx of probeIndices) {
      const targetId = blockIds[pIdx];
      for (const wantTier of ["gpu", "ram", "nvme"]) {
        for (let step = 0; step < count; step++) {
          const i = (startOffset + step) % count;
          const loc = this.#localTierForInstance(this.instances[i], targetId);
          if (loc === wantTier) {
            const sc = loadScore(i);
            if (sc < bestHomeScore) {
              bestHomeScore = sc;
              homeIdx = i;
              homeTier = wantTier;
            }
          }
        }
        if (homeIdx >= 0) break;
      }
      if (homeIdx >= 0) break;
    }

    if (homeIdx < 0 || homeIdx === freestIdx) return homeIdx >= 0 ? homeIdx : freestIdx;

    // 3. Stay on home replica while idle; if overloaded, spill to freest peer when peerWait + transfer < homeWait.
    // Note: peer nodes cannot read home's local NVMe directly, so only spill GPU/RAM prefixes across the fabric
    // unless a shared store exists or home is heavily queued.
    const homeWait = queueWait(homeIdx);
    const freestWait = queueWait(freestIdx);
    if (homeWait <= 0.001) return homeIdx;

    const homeInst = this.instances[homeIdx];
    const freeInst = this.instances[freestIdx];
    const sameNode = homeInst.primaryNode === freeInst.primaryNode;
    const prefixBytes = prefixBlocksCount * blockBytes + (MODELS[this.modelId].fixedStateBytes ?? 0);

    let migrateS = 0;
    if (homeTier === "nvme" && !sameNode) {
      if (this.sharedStore.cap > 0) {
        migrateS = theoreticalReadTimeS("shared", prefixBytes, this.topology.nodes[freeInst.primaryNode], this.topology, {
          activeGpus: freeInst.totalGpus,
          pp: freeInst.pp,
        }).totalS;
      } else {
        // Migrating away from local NVMe without shared store forces recompute
        migrateS = theoreticalRecomputeS(
          prefixBlocksCount * BLOCK_TOKENS,
          prefixBlocksCount * BLOCK_TOKENS,
          MODELS[this.modelId],
          this.precision,
          this.topology.nodes[freeInst.primaryNode],
          Math.max(1, Math.round(freeInst.totalGpus / Math.max(1, freeInst.pp))),
        );
      }
    } else if (sameNode) {
      migrateS = theoreticalReadTimeS("ram", prefixBytes, this.topology.nodes[freeInst.primaryNode], this.topology, {
        activeGpus: freeInst.totalGpus,
        pp: freeInst.pp,
      }).totalS;
    } else {
      const homeInGpu = homeTier === "gpu";
      const peerTier = this.capacity.nvlinkActive && homeInGpu ? "peer-nvl" : "peer";
      migrateS = theoreticalReadTimeS(peerTier, prefixBytes, this.topology.nodes[freeInst.primaryNode], this.topology, {
        activeGpus: freeInst.totalGpus,
        pp: freeInst.pp,
        peerNode: this.topology.nodes[homeInst.primaryNode],
        peerSourceTier: homeInGpu ? "gpu" : "ram",
      }).totalS;
    }

    if (freestWait + migrateS < homeWait) {
      this.stats.overloadSpills++;
      return freestIdx;
    }
    return homeIdx;
  }

  #findPeerHolder(selfInst, blockId, gpuOnly = false) {
    const selfNodes = new Set(selfInst.nodeIndices);
    // Prefer peer instances holding the complete block in GPU HBM across all stages
    for (const peerInst of this.instances) {
      if (peerInst === selfInst || peerInst.nodeIndices.some((ni) => selfNodes.has(ni))) continue;
      const allGpu = peerInst.nodeIndices.every((ni) => this.nodeStores[ni].gpuReplicas[peerInst.replicaIdx].has(blockId));
      if (allGpu) {
        return { peerInst, peerNodeIdx: peerInst.primaryNode, sourceTier: "gpu" };
      }
    }
    if (gpuOnly) return null;
    for (const peerInst of this.instances) {
      if (peerInst === selfInst || peerInst.nodeIndices.some((ni) => selfNodes.has(ni))) continue;
      const allGpuOrRam = peerInst.nodeIndices.every(
        (ni) => this.nodeStores[ni].gpuReplicas[peerInst.replicaIdx].has(blockId) || this.nodeStores[ni].ram.has(blockId),
      );
      if (allGpuOrRam) {
        return { peerInst, peerNodeIdx: peerInst.primaryNode, sourceTier: "ram" };
      }
    }
    return null;
  }

  #handleTurn({ convId, sysId, turn, historyBlocks }) {
    if (!this.instances.length) return;
    const model = MODELS[this.modelId];
    const logicalKvBpt = this.capacity.kvBytesPerToken;
    const newBlocksCount = Math.max(1, Math.round(this.workload.tokensPerTurn / BLOCK_TOKENS));
    const maxBlocks = Math.max(newBlocksCount, Math.floor(model.maxContext / BLOCK_TOKENS));

    // Turn 1 with a shared system prompt has at most 1 shared block (512 tok), leaving user input cold
    const sharedSysPrefix = turn === 1 && sysId && newBlocksCount >= 2 ? Math.min(SYSTEM_PROMPT_BLOCKS, newBlocksCount - 1) : 0;
    const prefixBlocksCount = turn === 1 ? sharedSysPrefix : Math.min(historyBlocks, Math.max(0, maxBlocks - newBlocksCount));
    const totalBlocks = turn === 1 ? newBlocksCount : prefixBlocksCount + newBlocksCount;
    const blockIds = this.#blockIdsFor(convId, sysId, totalBlocks);
    const logicalBlockBytes = BLOCK_TOKENS * logicalKvBpt;

    const instIdx = this.#pickInstanceIndex(blockIds, prefixBlocksCount, logicalBlockBytes, turn);
    const inst = this.instances[instIdx];
    const nodeIdx = inst.primaryNode;
    const nodeCfg = this.topology.nodes[nodeIdx];
    const store = this.nodeStores[nodeIdx];
    const pp = inst.pp;
    const fabric = FABRICS[this.topology.fabricId];

    this.stats.requestsTotal++;

    const tierBlocks = Object.fromEntries(TIER_KEYS.map((k) => [k, 0]));
    const hitRecords = []; // [{ id, tier, peerInst?, peerNodeIdx?, peerSourceTier? }]
    const peerTransfers = new Map();

    const isFollowUp = turn > 1;
    if (isFollowUp) this.stats.followUpRequests++;

    const nvlinkActive = this.capacity.nvlinkActive;

    // STRICT CONTIGUOUS PREFIX LOOKUP (all PP stages must hold a block locally to hit local tiers)
    for (let b = 0; b < prefixBlocksCount; b++) {
      const blockId = blockIds[b];
      const localTier = this.#localTierForInstance(inst, blockId);

      // 1. Local GPU HBM (all PP stages in GPU)
      if (localTier === "gpu") {
        hitRecords.push({ id: blockId, tier: "gpu" });
        continue;
      }

      // 2. Peer GPU HBM across NVLink 72 MNNVL domain
      if (nvlinkActive && this.instances.length > 1) {
        const peer = this.#findPeerHolder(inst, blockId, true);
        if (peer) {
          hitRecords.push({ id: blockId, tier: "peer-nvl", peerInst: peer.peerInst, peerNodeIdx: peer.peerNodeIdx, peerSourceTier: "gpu" });
          continue;
        }
      }

      // 3. Local Host CPU RAM (all PP stages in GPU ∪ RAM)
      if (localTier === "ram") {
        hitRecords.push({ id: blockId, tier: "ram" });
        continue;
      }

      // 4. Peer Instance GPU or Host RAM over active Network Fabric
      if (this.instances.length > 1) {
        const peer = this.#findPeerHolder(inst, blockId, false);
        if (peer) {
          hitRecords.push({ id: blockId, tier: "peer", peerInst: peer.peerInst, peerNodeIdx: peer.peerNodeIdx, peerSourceTier: peer.sourceTier });
          continue;
        }
      }

      // 5. Local NVMe SSD / BlueField-4 ICMS (all PP stages in GPU ∪ RAM ∪ NVMe)
      if (localTier === "nvme") {
        hitRecords.push({ id: blockId, tier: "nvme" });
        continue;
      }

      // 6. Cluster Shared Storage (S3 / Parallel FS)
      if (this.sharedStore.has(blockId)) {
        hitRecords.push({ id: blockId, tier: "shared" });
        continue;
      }

      // First missing block -> causal attention breaks prefix contiguity here!
      break;
    }

    // Recurrent (linear-attention / Mamba) layers can only resume from a stored state checkpoint. Checkpoints
    // exist at the end of the previous turn (the tail block) and at the shared system prompt boundary, so a
    // partial prefix hit falls back to the last checkpoint it covers and recomputes everything after it.
    if (isRecurrentModel(model) && hitRecords.length < prefixBlocksCount) {
      const sysCheckpoint = sysId && blockIds[0]?.startsWith(`${sysId}:`) ? SYSTEM_PROMPT_BLOCKS : 0;
      hitRecords.length = sysCheckpoint > 0 && hitRecords.length >= sysCheckpoint ? sysCheckpoint : 0;
    }

    for (const hr of hitRecords) {
      tierBlocks[hr.tier]++;
      if (hr.peerInst) {
        const key = `${hr.peerNodeIdx}:${hr.peerSourceTier}:${hr.tier}`;
        const rec = peerTransfers.get(key) ?? {
          peerNodeIdx: hr.peerNodeIdx,
          sourceTier: hr.peerSourceTier,
          tierKey: hr.tier,
          blocks: 0,
        };
        rec.blocks++;
        peerTransfers.set(key, rec);
      }
    }

    const hitBlocks = hitRecords.length;
    const evictedMissBlocks = isFollowUp ? prefixBlocksCount - hitBlocks : 0;
    const coldNewBlocks = totalBlocks - hitBlocks - evictedMissBlocks;
    tierBlocks.miss = evictedMissBlocks;
    tierBlocks.cold = coldNewBlocks;

    // Touch peer copies in reverse order (local & shared copies are touched in reverse inside #admitAndWriteThrough)
    for (let j = hitBlocks - 1; j >= 0; j--) {
      const hr = hitRecords[j];
      if (hr.peerInst) {
        for (const ni of hr.peerInst.nodeIndices) {
          const ps = this.nodeStores[ni];
          if (ps.gpuReplicas[hr.peerInst.replicaIdx].has(hr.id)) ps.gpuReplicas[hr.peerInst.replicaIdx].touch(hr.id);
          if (ps.ram.has(hr.id)) ps.ram.touch(hr.id);
        }
      }
    }

    // Charge theoretical read latency + bidirectional lane contention across hit tiers
    const deepestHitTier = hitBlocks > 0 ? hitRecords[hitBlocks - 1].tier : null;
    const fixedStateBytes = model.fixedStateBytes ?? 0;
    let cacheReadS = 0;
    const tierTimesMs = {};
    let fabricBytesMoved = 0;

    const chargeLocalTier = (tierKey, count) => {
      if (!(count > 0)) return;
      if (tierKey === "gpu") {
        // Already resident in this replica's HBM: attention reads it in place, nothing is copied
        tierTimesMs.gpu = 0;
        this.stats.tierReadSamples.gpu.count++;
        return;
      }
      const extraState = deepestHitTier === tierKey && tierKey !== "gpu" ? fixedStateBytes : 0;
      const bytes = count * logicalBlockBytes + extraState;
      // Under heterogeneous PP > 1, local tier reads are bounded by the slowest stage node's bus/drive
      let modelTime = theoreticalReadTimeS(tierKey, bytes, nodeCfg, this.topology, { activeGpus: inst.totalGpus, pp });
      if (pp > 1 && (tierKey === "ram" || tierKey === "nvme")) {
        for (const ni of inst.nodeIndices) {
          const stTime = theoreticalReadTimeS(tierKey, bytes, this.topology.nodes[ni], this.topology, { activeGpus: inst.totalGpus, pp });
          if (stTime.totalS > modelTime.totalS) modelTime = stTime;
        }
      }
      let queueWaitS = 0;

      if (tierKey === "ram") {
        for (const ni of inst.nodeIndices) {
          queueWaitS = Math.max(queueWaitS, this.#reserveLane(this.nodeStores[ni], "hostLaneFree", modelTime.transferS));
        }
      } else if (tierKey === "nvme") {
        for (const ni of inst.nodeIndices) {
          const ns = this.nodeStores[ni];
          const nvmeW = this.#reserveLane(ns, "nvmeLaneFree", modelTime.transferS);
          const hostW = modelTime.stageS > 0 ? this.#reserveLane(ns, "hostLaneFree", modelTime.stageS) : 0;
          queueWaitS = Math.max(queueWaitS, nvmeW, hostW);
        }
      } else if (tierKey === "shared") {
        // Shared storage crosses external scale-out NICs (isolated from intra-rack NVLink 72 peer fabric!)
        if (!nvlinkActive) fabricBytesMoved += bytes;
        for (const ni of inst.nodeIndices) {
          const ns = this.nodeStores[ni];
          const laneKey = nvlinkActive ? "extNicRxFree" : "fabricRxFree";
          const rxW = this.#reserveLane(ns, laneKey, modelTime.transferS);
          const hostW = modelTime.stageS > 0 ? this.#reserveLane(ns, "hostLaneFree", modelTime.stageS) : 0;
          queueWaitS = Math.max(queueWaitS, rxW, hostW);
        }
      }

      const totalTierS = modelTime.totalS + queueWaitS;
      cacheReadS += totalTierS;
      tierTimesMs[tierKey] = (tierTimesMs[tierKey] ?? 0) + totalTierS * 1000;
      this.stats.tierReadSamples[tierKey].count++;
      this.stats.tierReadSamples[tierKey].totalMs += totalTierS * 1000;
    };

    chargeLocalTier("gpu", tierBlocks.gpu);
    chargeLocalTier("ram", tierBlocks.ram);
    chargeLocalTier("nvme", tierBlocks.nvme);
    chargeLocalTier("shared", tierBlocks.shared);

    // Charge peer transfers with BIDIRECTIONAL sender TX + receiver RX fabric contention
    let primaryPeerIdx = -1;
    let primaryPeerBlocks = 0;
    let stateChargedPeer = false;
    for (const rec of peerTransfers.values()) {
      if (rec.blocks > primaryPeerBlocks) {
        primaryPeerBlocks = rec.blocks;
        primaryPeerIdx = rec.peerNodeIdx;
      }
      const addState = !stateChargedPeer && deepestHitTier === rec.tierKey ? fixedStateBytes : 0;
      if (addState > 0) stateChargedPeer = true;
      const bytes = rec.blocks * logicalBlockBytes + addState;
      fabricBytesMoved += bytes;

      const peerCfg = this.topology.nodes[rec.peerNodeIdx];
      const peerStore = this.nodeStores[rec.peerNodeIdx];
      const modelTime = theoreticalReadTimeS(rec.tierKey, bytes, nodeCfg, this.topology, {
        activeGpus: inst.totalGpus,
        pp,
        peerNode: peerCfg,
        peerSourceTier: rec.sourceTier,
      });

      const txWait = this.#reserveLane(peerStore, "fabricTxFree", modelTime.transferS);
      const rxWait = this.#reserveLane(store, "fabricRxFree", modelTime.transferS);
      const hostWait = modelTime.stageS > 0 ? this.#reserveLane(store, "hostLaneFree", modelTime.stageS) : 0;
      const queueWaitS = Math.max(txWait, rxWait, hostWait);
      const totalTierS = modelTime.totalS + queueWaitS;

      cacheReadS += totalTierS;
      tierTimesMs[rec.tierKey] = (tierTimesMs[rec.tierKey] ?? 0) + totalTierS * 1000;
      this.stats.tierReadSamples[rec.tierKey].count++;
      this.stats.tierReadSamples[rec.tierKey].totalMs += totalTierS * 1000;
    }

    if (fabricBytesMoved > 0) {
      this.fabricTrafficWindow.push({ t: this.now, bytes: fabricBytesMoved });
    }

    const totalPromptTokens = totalBlocks * BLOCK_TOKENS;
    const hitTokens = hitBlocks * BLOCK_TOKENS;
    const missTokens = evictedMissBlocks * BLOCK_TOKENS;
    const prefixTokens = prefixBlocksCount * BLOCK_TOKENS;

    // Exact recompute penalty for evicted prefix blocks ONLY (ending at prefixBlocksCount, not future turn tokens).
    // One request's prefill passes through PP stages one after another, so it runs at a single stage's FLOPs.
    const stageGpus = Math.max(1, Math.round(inst.totalGpus / Math.max(1, pp)));
    const recomputeS =
      missTokens > 0
        ? theoreticalRecomputeS(missTokens, prefixBlocksCount * BLOCK_TOKENS, model, this.precision, nodeCfg, stageGpus)
        : 0;

    // GPU work already queued on this instance when the request arrives. Cache reads use PCIe / NVMe / NIC lanes
    // and load while the request waits, but a recompute needs the GPU, so it cannot start before the queue drains.
    const gpuQueueS = Math.max(0, inst.computeLaneFree - this.now);
    const missPenaltyS = missTokens > 0 ? Math.max(0, gpuQueueS - cacheReadS) + recomputeS : 0;

    // Forward compute occupancy for all uncached tokens (evicted miss + new message; NO double-counting!)
    const uncachedTokens = (totalBlocks - hitBlocks) * BLOCK_TOKENS;
    const turnComputeS = theoreticalTurnComputeS(
      uncachedTokens,
      totalPromptTokens,
      model,
      this.precision,
      nodeCfg,
      inst.totalGpus,
      {
        pp,
        fabric,
        nvlFallback: this.capacity.nvlinkExceeded,
        outputTokens: this.workload.tokensPerTurn * REPLY_FRACTION,
      },
    );
    // No cap: when offered GPU work exceeds capacity the queue grows, and the snapshot reports it as GPU load > 100%
    inst.computeLaneFree = Math.max(this.now, inst.computeLaneFree) + turnComputeS;

    const cacheReadMs = cacheReadS * 1000;
    const effectivePrefixMs = (cacheReadS + missPenaltyS) * 1000;

    // Update cumulative counters + rolling 30-minute window across ALL requests (Turn 1 AND follow-ups!)
    this.stats.promptTokensTotal += totalPromptTokens;
    this.stats.hitTokensTotal += hitTokens;
    this.stats.evictedMissTokens += missTokens;

    const tierTokens = Object.fromEntries(TIER_KEYS.map((k) => [k, tierBlocks[k] * BLOCK_TOKENS]));
    for (const k of TIER_KEYS) {
      this.stats.tokensByTier[k] += tierTokens[k];
    }

    if (hitBlocks > 0) {
      this.stats.hitRequests++;
      this.stats.cumCacheReadMs += cacheReadMs;
    }
    if (evictedMissBlocks > 0) {
      this.stats.evictedMissRequests++;
      this.stats.tierReadSamples.miss.count++;
      this.stats.tierReadSamples.miss.totalMs += missPenaltyS * 1000;
      tierTimesMs.miss = missPenaltyS * 1000;
    }
    if (isFollowUp || hitBlocks > 0) {
      this.stats.effectiveRequests++;
      this.stats.cumEffectivePrefixMs += effectivePrefixMs;
    }

    const dominantTier = hitBlocks === 0 && evictedMissBlocks === 0 ? "cold" : this.#dominantTier(tierBlocks);

    this.#recordRollingSample({
      totalPromptTokens,
      hitTokens,
      missTokens,
      tierTokens,
      hadHit: hitBlocks > 0,
      cacheReadMs: hitBlocks > 0 ? cacheReadMs : null,
      effectivePrefixMs: isFollowUp || hitBlocks > 0 ? effectivePrefixMs : null,
      tierTimesMs,
      gpuQueueMs: gpuQueueS * 1000,
      gpuBusyS: turnComputeS,
    });

    this.recentLog.unshift({
      convId,
      turn,
      nodeIdx,
      sysPromptHit: turn === 1 && hitBlocks > 0,
      prefixTokens,
      totalTokens: totalPromptTokens,
      hitTokens,
      missTokens,
      dominantTier,
      cacheReadMs: hitBlocks > 0 ? cacheReadMs : null,
      effectivePrefixMs: isFollowUp || hitBlocks > 0 ? effectivePrefixMs : null,
      tierBlocks: { ...tierBlocks },
    });
    if (this.recentLog.length > MAX_LOG_ENTRIES) this.recentLog.pop();

    if (isFollowUp) {
      if (!this._muteVisual) {
        this.#pushVisualEvent({
          kind: evictedMissBlocks === prefixBlocksCount ? "miss" : "hit",
          tier: dominantTier,
          nodeIdx,
          peerIdx: primaryPeerIdx,
          ms: evictedMissBlocks > 0 ? effectivePrefixMs : cacheReadMs,
          tokens: prefixTokens,
        });
      }
    } else if (!this._muteVisual) {
      this.#pushVisualEvent({
        kind: hitBlocks > 0 ? "hit" : "arrive",
        tier: hitBlocks > 0 ? dominantTier : "gpu",
        nodeIdx,
        peerIdx: primaryPeerIdx,
        ms: hitBlocks > 0 ? cacheReadMs : 0,
        tokens: totalPromptTokens,
      });
    }

    // Strip superseded recurrent-state checkpoint from prior turn's tail block on hybrid models
    if (fixedStateBytes > 0 && isFollowUp && prefixBlocksCount > 0) {
      const prevTailId = blockIds[prefixBlocksCount - 1];
      const localPlain = logicalBlockBytes / pp;
      for (const ni of inst.nodeIndices) {
        const ns = this.nodeStores[ni];
        const gpuPlain = (BLOCK_TOKENS * this.capacity.nodes[ni].gpuKvBpt) / pp;
        ns.gpuReplicas[inst.replicaIdx].shrinkEntry(prevTailId, gpuPlain);
        ns.ram.shrinkEntry(prevTailId, localPlain);
        ns.nvme.shrinkEntry(prevTailId, localPlain);
      }
      this.sharedStore.shrinkEntry(prevTailId, logicalBlockBytes);
    }

    // Reverse-order admit/promote/touch & async write-through (tail -> root so b0 ALWAYS ends up MRU!)
    this.#admitAndWriteThrough(inst, blockIds, hitBlocks, totalBlocks, logicalBlockBytes, convId, fixedStateBytes);
    this.#pinActiveSequence(inst, blockIds, Math.min(inst.computeLaneFree, this.now + turnComputeS));

    // Schedule next turn of this conversation?
    const avgTurns = Math.max(1, this.workload.avgTurns);
    const continueProb = 1 - 1 / avgTurns;
    if (totalBlocks < maxBlocks && this.rand() < continueProb) {
      const pause = this.#exp(Math.max(1, this.workload.thinkTimeS));
      this.queue.push({
        kind: "follow-up",
        t: this.now + pause,
        convId,
        sysId,
        turn: turn + 1,
        historyBlocks: totalBlocks,
      });
    }
  }

  /**
   * Production async write-through admission in strict REVERSE order (tail -> root)
   * so prefix root `b0` ALWAYS finishes as Most Recently Used on Turn 1, Turn 2, ..., Turn N.
   */
  #admitAndWriteThrough(inst, blockIds, hitBlocks, totalBlocks, logicalBlockBytes, convId, fixedStateBytes) {
    const pp = inst.pp;
    const localBackingBytes = logicalBlockBytes / pp;
    const stateShareLocal = fixedStateBytes / pp;

    for (let b = totalBlocks - 1; b >= 0; b--) {
      const id = blockIds[b];
      const isTail = b === totalBlocks - 1;
      const isNew = b >= hitBlocks;
      const lBytes = localBackingBytes + (isTail ? stateShareLocal : 0);
      const sBytes = logicalBlockBytes + (isTail ? fixedStateBytes : 0);

      for (const ni of inst.nodeIndices) {
        const nodeStore = this.nodeStores[ni];
        const gpu = nodeStore.gpuReplicas[inst.replicaIdx];
        const stageGpuBytes = (BLOCK_TOKENS * this.capacity.nodes[ni].gpuKvBpt) / pp + (isTail ? stateShareLocal : 0);

        // 1. Write / promote / refresh in GPU HBM
        if (isNew || !gpu.has(id)) {
          const gpuEvicted = gpu.put({
            id,
            bytes: stageGpuBytes,
            tokens: BLOCK_TOKENS / pp,
            logicalTokens: BLOCK_TOKENS,
            convId,
          });
          if (gpuEvicted.length) {
            this.#recordLocalSpill(ni, "gpu", gpuEvicted);
          }
        } else {
          gpu.touch(id);
        }

        // 2. Async write-through / refresh in Local Host RAM
        if (nodeStore.ram.cap > 0) {
          if (isNew || !nodeStore.ram.has(id)) {
            const ramEvicted = nodeStore.ram.put({
              id,
              bytes: lBytes,
              tokens: BLOCK_TOKENS / pp,
              logicalTokens: BLOCK_TOKENS,
              convId,
            });
            if (ramEvicted.length) {
              this.#recordLocalSpill(ni, "ram", ramEvicted);
            }
          } else {
            nodeStore.ram.touch(id);
          }
        }

        // 3. Async write-through / refresh in Local NVMe SSD
        if (nodeStore.nvme.cap > 0) {
          if (isNew || !nodeStore.nvme.has(id)) {
            const nvmeEvicted = nodeStore.nvme.put({
              id,
              bytes: lBytes,
              tokens: BLOCK_TOKENS / pp,
              logicalTokens: BLOCK_TOKENS,
              convId,
            });
            if (nvmeEvicted.length) {
              this.#recordLocalSpill(ni, "nvme", nvmeEvicted);
            }
          } else {
            nodeStore.nvme.touch(id);
          }
        }
      }

      // 4. Async write-through / refresh in Cluster Shared Store
      if (this.sharedStore.cap > 0) {
        if (isNew || !this.sharedStore.has(id)) {
          this.sharedStore.put({
            id,
            bytes: sBytes,
            tokens: BLOCK_TOKENS,
            logicalTokens: BLOCK_TOKENS,
            convId,
          });
        } else {
          this.sharedStore.touch(id);
        }
      }
    }
  }

  /**
   * Detects when blocks evicted from `fromTier` are still preserved in the next configured backing tier
   * (including skipping disabled middle tiers, e.g. GPU -> Shared or RAM -> Shared when NVMe is Off).
   */
  #recordLocalSpill(nodeIdx, fromTier, evictedEntries) {
    const ns = this.nodeStores[nodeIdx];
    let targetTier = null;
    let targetStore = null;

    if (fromTier === "gpu") {
      if (ns.ram.cap > 0) {
        targetTier = "ram";
        targetStore = ns.ram;
      } else if (ns.nvme.cap > 0) {
        targetTier = "nvme";
        targetStore = ns.nvme;
      } else if (this.sharedStore.cap > 0) {
        targetTier = "shared";
        targetStore = this.sharedStore;
      }
    } else if (fromTier === "ram") {
      if (ns.nvme.cap > 0) {
        targetTier = "nvme";
        targetStore = ns.nvme;
      } else if (this.sharedStore.cap > 0) {
        targetTier = "shared";
        targetStore = this.sharedStore;
      }
    } else if (fromTier === "nvme" && this.sharedStore.cap > 0) {
      targetTier = "shared";
      targetStore = this.sharedStore;
    }

    if (!targetStore) return;
    let kept = 0;
    for (const ev of evictedEntries) {
      if (targetStore.has(ev.id)) kept++;
    }
    if (kept <= 0) return;

    if (targetTier === "ram") this.stats.spills.gpuToRam += kept;
    else if (targetTier === "nvme") this.stats.spills.ramToNvme += kept;
    else if (targetTier === "shared") this.stats.spills.toShared += kept;

    if (!this._muteVisual) {
      this.#pushVisualEvent({ kind: "spill", fromTier, toTier: targetTier, nodeIdx, blocks: kept });
    }
  }

  #pinActiveSequence(inst, blockIds, releaseAt) {
    if (releaseAt <= this.now) return;
    const gpu0 = this.nodeStores[inst.primaryNode].gpuReplicas[inst.replicaIdx];
    if (gpu0.cap <= 0 || gpu0.pinnedBytes > gpu0.cap * 0.6) return;
    const pinned = [];
    for (const id of blockIds) {
      if (gpu0.has(id)) pinned.push(id);
    }
    if (!pinned.length) return;
    for (const ni of inst.nodeIndices) {
      const gpu = this.nodeStores[ni].gpuReplicas[inst.replicaIdx];
      for (const id of pinned) gpu.pin(id);
    }
    const list = inst.pinnedReleases;
    const entry = { releaseAt, blockIds: pinned };
    let idx = list.length;
    while (idx > 0 && list[idx - 1].releaseAt > releaseAt) idx--;
    list.splice(idx, 0, entry);
  }

  #reserveLane(store, laneKey, durationS) {
    if (!(durationS > 0)) return 0;
    const start = Math.max(this.now, store[laneKey]);
    const wait = start - this.now;
    store[laneKey] = start + durationS;
    return wait;
  }

  #dominantTier(tierBlocks) {
    const priority = ["miss", "shared", "nvme", "peer", "ram", "peer-nvl", "gpu"];
    for (const k of priority) {
      if (tierBlocks[k] > 0) return k;
    }
    return "cold";
  }

  #pushVisualEvent(ev) {
    if (ev.kind === "spill" || ev.kind === "evict") {
      const existing = this.visualEvents.find(
        (e) =>
          e.kind === ev.kind &&
          e.nodeIdx === ev.nodeIdx &&
          e.fromTier === ev.fromTier &&
          e.toTier === ev.toTier,
      );
      if (existing) {
        if (ev.blocks) existing.blocks = (existing.blocks ?? 0) + ev.blocks;
        if (ev.tokens) existing.tokens = (existing.tokens ?? 0) + ev.tokens;
        return;
      }
    }
    if (this.visualEvents.length >= MAX_VISUAL_EVENTS) {
      this.visualEvents.shift();
    }
    this.visualEvents.push(ev);
  }

  #currentRollingBucket() {
    const sec = Math.floor(this.now);
    const len = this.rollingBuckets.length;
    if (len > this.rollingHead && this.rollingBuckets[len - 1].sec === sec) {
      return this.rollingBuckets[len - 1];
    }
    const b = createEmptyRollingBucket(sec);
    this.rollingBuckets.push(b);
    return b;
  }

  #recordRollingSample(s) {
    const b = this.#currentRollingBucket();
    const tot = this.rollingTotals;
    b.totalPromptTokens += s.totalPromptTokens;
    tot.totalPromptTokens += s.totalPromptTokens;
    b.hitTokens += s.hitTokens;
    tot.hitTokens += s.hitTokens;
    b.missTokens += s.missTokens;
    tot.missTokens += s.missTokens;
    b.requestCount++;
    tot.requestCount++;
    b.gpuQueueMsSum += s.gpuQueueMs ?? 0;
    tot.gpuQueueMsSum += s.gpuQueueMs ?? 0;
    b.gpuBusyS += s.gpuBusyS ?? 0;
    tot.gpuBusyS += s.gpuBusyS ?? 0;
    if (s.hadHit && s.cacheReadMs != null) {
      b.hitCount++;
      tot.hitCount++;
      b.cacheReadMsSum += s.cacheReadMs;
      tot.cacheReadMsSum += s.cacheReadMs;
    }
    if (s.effectivePrefixMs != null) {
      b.effCount++;
      tot.effCount++;
      b.effPrefixMsSum += s.effectivePrefixMs;
      tot.effPrefixMsSum += s.effectivePrefixMs;
    }
    for (const k of TIER_KEYS) {
      const tk = s.tierTokens[k] ?? 0;
      if (tk > 0) {
        b.tierTokens[k] += tk;
        tot.tierTokens[k] += tk;
      }
      const tm = s.tierTimesMs[k];
      if (tm != null && Number.isFinite(tm)) {
        b.tierMsCount[k]++;
        tot.tierMsCount[k]++;
        b.tierMsSum[k] += tm;
        tot.tierMsSum[k] += tm;
      }
    }
  }

  #recordRollingEviction(tokens) {
    if (!(tokens > 0)) return;
    const b = this.#currentRollingBucket();
    b.evictedTokens += tokens;
    this.rollingTotals.evictedTokens += tokens;
  }

  #pruneRollingWindow() {
    const cutoffSec = Math.floor(this.now) - ROLLING_WINDOW_S;
    const tot = this.rollingTotals;
    while (this.rollingHead < this.rollingBuckets.length && this.rollingBuckets[this.rollingHead].sec <= cutoffSec) {
      const old = this.rollingBuckets[this.rollingHead++];
      tot.totalPromptTokens -= old.totalPromptTokens;
      tot.hitTokens -= old.hitTokens;
      tot.missTokens -= old.missTokens;
      tot.evictedTokens -= old.evictedTokens;
      tot.requestCount -= old.requestCount;
      tot.gpuQueueMsSum -= old.gpuQueueMsSum;
      tot.gpuBusyS -= old.gpuBusyS;
      tot.hitCount -= old.hitCount;
      tot.cacheReadMsSum -= old.cacheReadMsSum;
      tot.effCount -= old.effCount;
      tot.effPrefixMsSum -= old.effPrefixMsSum;
      for (const k of TIER_KEYS) {
        tot.tierTokens[k] -= old.tierTokens[k];
        tot.tierMsCount[k] -= old.tierMsCount[k];
        tot.tierMsSum[k] -= old.tierMsSum[k];
      }
    }
    // Periodically compact deque and resync exact totals to prevent any floating-point drift
    if (this.rollingHead >= 256) {
      this.rollingBuckets = this.rollingBuckets.slice(this.rollingHead);
      this.rollingHead = 0;
      const fresh = createEmptyRollingBucket(0);
      for (const b of this.rollingBuckets) {
        fresh.totalPromptTokens += b.totalPromptTokens;
        fresh.hitTokens += b.hitTokens;
        fresh.missTokens += b.missTokens;
        fresh.evictedTokens += b.evictedTokens;
        fresh.requestCount += b.requestCount;
        fresh.gpuQueueMsSum += b.gpuQueueMsSum;
        fresh.gpuBusyS += b.gpuBusyS;
        fresh.hitCount += b.hitCount;
        fresh.cacheReadMsSum += b.cacheReadMsSum;
        fresh.effCount += b.effCount;
        fresh.effPrefixMsSum += b.effPrefixMsSum;
        for (const k of TIER_KEYS) {
          fresh.tierTokens[k] += b.tierTokens[k];
          fresh.tierMsCount[k] += b.tierMsCount[k];
          fresh.tierMsSum[k] += b.tierMsSum[k];
        }
      }
      this.rollingTotals = fresh;
    }
  }

  #pruneFabricWindow() {
    const cutoff = this.now - 10;
    while (this.fabricTrafficWindow.length && this.fabricTrafficWindow[0].t < cutoff) {
      this.fabricTrafficWindow.shift();
    }
  }

  getSnapshot() {
    this.#pruneRollingWindow();
    const cap = this.capacity;
    const nodes = this.nodeStores.map((s, idx) => {
      const nc = cap.nodes[idx];
      const gpuUsedBytes = s.gpuReplicas.reduce((a, r) => a + r.usedBytes, 0);
      const gpuCapBytes = s.gpuReplicas.reduce((a, r) => a + r.cap, 0);
      const gpuUsedTokens = Math.round(s.gpuReplicas.reduce((a, r) => a + r.usedTokens, 0));
      return {
        id: s.id,
        gpuId: nc.gpuId,
        gpuCount: nc.gpuCount,
        role: nc.role,
        tp: nc.tp,
        replicasPerNode: nc.replicasPerNode,
        gpu: {
          usedBytes: gpuUsedBytes,
          capBytes: gpuCapBytes,
          usedTokens: gpuUsedTokens,
          capTokens: nc.tokens.gpu,
          fill: gpuCapBytes > 0 ? Math.min(1, gpuUsedBytes / gpuCapBytes) : 0,
        },
        ram: {
          usedBytes: s.ram.usedBytes,
          capBytes: s.ram.cap,
          usedTokens: Math.round(s.ram.usedTokens),
          capTokens: nc.tokens.ram,
          fill: s.ram.cap > 0 ? Math.min(1, s.ram.usedBytes / s.ram.cap) : 0,
        },
        nvme: {
          usedBytes: s.nvme.usedBytes,
          capBytes: s.nvme.cap,
          usedTokens: Math.round(s.nvme.usedTokens),
          capTokens: nc.tokens.nvme,
          fill: s.nvme.cap > 0 ? Math.min(1, s.nvme.usedBytes / s.nvme.cap) : 0,
        },
      };
    });

    const sumUsed = (key) => nodes.reduce((a, n) => a + n[key].usedBytes, 0);
    const sumUsedTok = (key) => nodes.reduce((a, n) => a + n[key].usedTokens, 0);

    const uniqueTokens = Math.min(cap.tokens.total, Math.round(this.uniqueResidentTokens));
    const usedBytes = {
      gpu: sumUsed("gpu"),
      ram: sumUsed("ram"),
      nvme: sumUsed("nvme"),
      shared: this.sharedStore.usedBytes,
      total: uniqueTokens * cap.kvBytesPerToken,
    };

    const usedTokens = {
      gpu: sumUsedTok("gpu"),
      ram: sumUsedTok("ram"),
      nvme: sumUsedTok("nvme"),
      shared: Math.round(this.sharedStore.usedTokens),
      total: uniqueTokens,
    };

    const fill = {
      gpu: cap.bytes.gpu > 0 ? Math.min(1, usedBytes.gpu / cap.bytes.gpu) : 0,
      ram: cap.bytes.ram > 0 ? Math.min(1, usedBytes.ram / cap.bytes.ram) : 0,
      nvme: cap.bytes.nvme > 0 ? Math.min(1, usedBytes.nvme / cap.bytes.nvme) : 0,
      shared: cap.bytes.shared > 0 ? Math.min(1, usedBytes.shared / cap.bytes.shared) : 0,
      total: cap.tokens.total > 0 ? Math.min(1, uniqueTokens / cap.tokens.total) : 0,
    };

    // O(1) 30-minute simulated rolling window metrics
    const rt = this.rollingTotals;
    const rollingAvgCacheReadMs = rt.hitCount > 0 ? Math.max(0, rt.cacheReadMsSum) / rt.hitCount : null;
    const rollingAvgEffectiveMs = rt.effCount > 0 ? Math.max(0, rt.effPrefixMsSum) / rt.effCount : null;

    const rollingPromptTokens = Math.max(0, rt.totalPromptTokens);
    const rollingHitTokens = Math.max(0, rt.hitTokens);
    const hitRate = rollingPromptTokens > 0 ? Math.min(1, rollingHitTokens / rollingPromptTokens) : null;

    const tokenShare = {};
    for (const k of TIER_KEYS) {
      const tok = Math.max(0, rt.tierTokens[k] ?? 0);
      tokenShare[k] = rollingPromptTokens > 0 ? tok / rollingPromptTokens : 0;
    }

    const tierAvgMs = {};
    for (const k of TIER_KEYS) {
      tierAvgMs[k] = rt.tierMsCount[k] > 0 ? Math.max(0, rt.tierMsSum[k]) / rt.tierMsCount[k] : null;
    }

    const rollingWindowSpanS = Math.min(ROLLING_WINDOW_S, this.now - this.metricsStartS);
    const evictionRateTokPerS = rollingWindowSpanS > 0 ? Math.max(0, rt.evictedTokens) / rollingWindowSpanS : 0;

    const cumAvgCacheReadMs =
      this.stats.hitRequests > 0 ? this.stats.cumCacheReadMs / this.stats.hitRequests : null;
    const cumAvgEffectiveMs =
      this.stats.effectiveRequests > 0 ? this.stats.cumEffectivePrefixMs / this.stats.effectiveRequests : null;

    // GPU queue: average wait for the GPU at arrival, and offered GPU work per instance-second (> 1 = overloaded)
    const avgGpuQueueMs = rt.requestCount > 0 ? Math.max(0, rt.gpuQueueMsSum) / rt.requestCount : null;
    // GPU load over the last 5 simulated minutes so it reacts quickly to traffic changes. Needs at least a
    // minute of samples: one long request in a few seconds of window would read as > 100%.
    const loadSpanS = Math.min(GPU_LOAD_WINDOW_S, this.now - this.metricsStartS);
    let recentBusyS = 0;
    const loadCutoffSec = Math.floor(this.now) - GPU_LOAD_WINDOW_S;
    for (let i = this.rollingBuckets.length - 1; i >= this.rollingHead && this.rollingBuckets[i].sec > loadCutoffSec; i--) {
      recentBusyS += this.rollingBuckets[i].gpuBusyS;
    }
    const gpuLoad = loadSpanS >= 60 && this.instances.length > 0 ? recentBusyS / (loadSpanS * this.instances.length) : null;
    const gpuBacklogS = this.instances.reduce((m, inst) => Math.max(m, inst.computeLaneFree - this.now), 0);

    // Exclude standby nodes from active fabric bandwidth denominator; apply scale-out fallback if NVL72 exceeded
    const fabric = FABRICS[this.topology.fabricId];
    const windowBytes = this.fabricTrafficWindow.reduce((a, x) => a + x.bytes, 0);
    const windowSpan = Math.min(10, Math.max(1, this.now));
    const totalFabricBwBps =
      this.topology.nodes.reduce(
        (sum, n, i) =>
          cap.nodes[i]?.role === "standby"
            ? sum
            : sum + nodeFabricBwGBs(n, fabric, n.gpuCount, { nvlFallback: cap.nvlinkExceeded }),
        0,
      ) * GB;
    const fabricUtil = totalFabricBwBps > 0 ? Math.min(1, windowBytes / windowSpan / totalFabricBwBps) : 0;

    return {
      now: this.now,
      fits: cap.fits,
      placement: cap.placement,
      pp: cap.pp,
      totalReplicas: cap.totalReplicas,
      deficitBytes: cap.deficitBytes,
      kvBytesPerToken: cap.kvBytesPerToken,
      weightsBytes: cap.weightsBytes,
      nvlinkActive: cap.nvlinkActive,
      nvlinkExceeded: cap.nvlinkExceeded,
      capacity: cap,
      nodes,
      usedBytes,
      usedTokens,
      fill,
      requestsTotal: this.stats.requestsTotal,
      followUpRequests: this.stats.followUpRequests,
      hitRate,
      avgCacheReadMs: rollingAvgCacheReadMs,
      cumAvgCacheReadMs,
      avgEffectivePrefixMs: rollingAvgEffectiveMs,
      cumAvgEffectiveMs,
      tierAvgMs,
      tokenShare,
      avgGpuQueueMs,
      gpuLoad,
      gpuBacklogS,
      evictedTokens: Math.round(this.stats.evictedTokens),
      evictedBlocks: this.stats.evictedBlocks,
      overloadSpills: this.stats.overloadSpills,
      evictionRateTokPerS,
      rollingWindowS: rollingWindowSpanS,
      rollingWindowMaxS: ROLLING_WINDOW_S,
      spills: { ...this.stats.spills },
      fabricUtil,
      fabricBwGBs: totalFabricBwBps / GB,
      recentLog: this.recentLog.slice(),
    };
  }
}
