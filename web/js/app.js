// Main studio controller wiring KVClusterSim, IsoRenderer, DragDropController,
// minimal 4-slider workload controls, contextual inspector, and live formula drawer.

import {
  cloneTopology,
  DEFAULT_WORKLOAD,
  FABRIC_LIST,
  FABRICS,
  GPU_LIST,
  GPUS,
  KIB,
  MAX_STUDIO_NODES,
  MODEL_LIST,
  MODELS,
  NVME_LIST,
  NVME_TIERS,
  SCENARIOS,
  SHARED_LIST,
  SHARED_TIERS,
  TIER_META,
} from "./catalog.js";
import { DragDropController } from "./drag-drop.js";
import { KVClusterSim } from "./engine.js";
import { isoIconSvg, IsoRenderer } from "./iso-renderer.js";
import {
  buildFormulaCards,
  formatBytes,
  formatMs,
  formatTokens,
  kvBytesPerToken,
  modelWeightsBytes,
  precisionWeightLabel,
  resolveModelPrecision,
} from "./physics.js";

const $ = (id) => document.getElementById(id);

const MAX_NODES = MAX_STUDIO_NODES;
const RAM_STOPS = [0, 32, 64, 128, 256, 512, 1024, 2048];
const NVME_STOPS = [64, 96, 128, 256, 512, 1024, 2048];
const SHARED_STOPS = [64, 128, 256, 512, 1024, 2048, 4096];

// Application state
const initialScenario = SCENARIOS[0];
const state = {
  scenarioId: initialScenario.id,
  experimentApplied: false,
  studyPrompt: initialScenario.studyPrompt,
  transientNotice: null,
  modelId: initialScenario.modelId,
  precision: initialScenario.precision,
  topology: cloneTopology(initialScenario.topology),
  workload: { ...DEFAULT_WORKLOAD, ...initialScenario.workload },
  playing: true,
  speed: initialScenario.speed,
  selected: null, // { kind: "node", nodeIdx } | { kind: "fabric" } | { kind: "shared" }
  snapTarget: null,
  draggingKind: null,
  nextNodeNum: initialScenario.topology.nodes.length + 1,
};

let transientTimer = null;
function showTransientNotice(msg, ms = 3200) {
  state.transientNotice = msg;
  clearTimeout(transientTimer);
  transientTimer = setTimeout(() => {
    state.transientNotice = null;
    updateBanner();
  }, ms);
  updateBanner();
}

function clearTransientNotice() {
  if (!state.transientNotice) return;
  state.transientNotice = null;
  clearTimeout(transientTimer);
  transientTimer = null;
}

const sim = new KVClusterSim({
  topology: state.topology,
  modelId: state.modelId,
  precision: state.precision,
  workload: state.workload,
  seed: 42,
});

const renderer = new IsoRenderer($("iso-canvas"), {
  onSelect: (sel) => {
    if (sel?.kind === "empty-bay") {
      addComputeNode();
      return;
    }
    state.selected = sel;
    renderScene();
    renderInspector();
  },
});

// ---- Top Bar Setup ----
function initTopBar() {
  const modelSel = $("model-select");
  for (const m of MODEL_LIST) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.shortName} · ${m.paradigmLabel}`;
    modelSel.append(opt);
  }
  modelSel.value = state.modelId;
  modelSel.addEventListener("change", () => {
    state.modelId = modelSel.value;
    state.scenarioId = null;
    state.experimentApplied = false;
    clearTransientNotice();
    const model = MODELS[state.modelId];
    const prevPrec = state.precision;
    state.precision = resolveModelPrecision(model, state.precision);
    state.studyPrompt =
      state.precision !== prevPrec
        ? `Auto-switched ${prevPrec.toUpperCase()} → ${precisionWeightLabel(model, state.precision)}. ${model.note}`
        : model.note;
    sim.updateModel(state.modelId, state.precision);
    sim.drainVisualEvents();
    renderer.clearAnimations();
    syncAllUI();
  });

  for (const btn of [$("prec-bf16"), $("prec-fp8"), $("prec-fp4")]) {
    btn.addEventListener("click", () => {
      const model = MODELS[state.modelId];
      const requested = btn.dataset.prec;
      if (btn.disabled || !model.supportedPrecisions.includes(requested)) return;
      if (state.precision === requested) return;
      state.precision = requested;
      state.scenarioId = null;
      state.experimentApplied = false;
      clearTransientNotice();
      const wLabel = precisionWeightLabel(model, requested);
      const kvLabel = requested === "bf16" ? "BF16" : "FP8";
      state.studyPrompt = `Switched ${model.shortName} to ${wLabel} weights (${formatBytes(modelWeightsBytes(model, requested))}) with ${kvLabel} KV cache.`;
      sim.updateModel(state.modelId, state.precision);
      sim.drainVisualEvents();
      renderer.clearAnimations();
      syncAllUI();
    });
  }

  // Scenario pills
  const bar = $("scenario-bar");
  for (const sc of SCENARIOS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scenario-pill";
    btn.dataset.scenarioId = sc.id;
    if (sc.tagline) btn.title = sc.tagline;
    btn.innerHTML = `<span class="num">${sc.badge}</span><span>${sc.title}</span>`;
    btn.addEventListener("click", () => loadScenario(sc.id));
    bar.append(btn);
  }

  // One-click guided experiment toggle in Study Banner
  $("study-banner-action").addEventListener("click", () => toggleScenarioExperiment());

  // Transport controls
  $("btn-play").addEventListener("click", () => {
    state.playing = !state.playing;
    syncTransport();
    updateMetricsUI();
  });

  $("btn-step").addEventListener("click", () => {
    state.playing = false;
    sim.stepNextRequest();
    renderer.spawnEvents(sim.drainVisualEvents());
    syncTransport();
    updateMetricsUI();
  });

  $("speed-select").addEventListener("change", (e) => {
    state.speed = Number(e.target.value);
  });

  $("btn-ff").addEventListener("click", () => {
    sim.fastForward(300); // +5 simulated minutes
    renderer.clearAnimations();
    updateMetricsUI();
  });

  $("btn-reset").addEventListener("click", () => {
    sim.reset();
    renderer.clearAnimations();
    updateMetricsUI();
  });

  // Canvas zoom controls
  $("btn-zoom-in").addEventListener("click", () => renderer.zoomBy(1.18));
  $("btn-zoom-out").addEventListener("click", () => renderer.zoomBy(0.84));
  $("btn-zoom-fit").addEventListener("click", () => renderer.fitToView());
}

function loadScenario(id) {
  const sc = SCENARIOS.find((x) => x.id === id);
  if (!sc) return;
  state.scenarioId = sc.id;
  state.experimentApplied = false;
  clearTransientNotice();
  state.studyPrompt = sc.studyPrompt;
  state.modelId = sc.modelId;
  state.precision = resolveModelPrecision(MODELS[sc.modelId], sc.precision);
  state.topology = cloneTopology(sc.topology);
  state.workload = { ...DEFAULT_WORKLOAD, ...sc.workload };
  state.speed = sc.speed;
  state.playing = true;
  state.selected = null;
  state.nextNodeNum = state.topology.nodes.length + 1;

  sim.topology = cloneTopology(state.topology);
  sim.modelId = state.modelId;
  sim.precision = state.precision;
  sim.workload = { ...state.workload };
  sim.reset();
  sim.drainVisualEvents();

  renderer.userMovedCamera = false;
  renderer.clearAnimations();
  syncAllUI();
  renderer.fitToView();
}

function toggleScenarioExperiment() {
  const sc = SCENARIOS.find((x) => x.id === state.scenarioId);
  if (!sc?.experiment) return;
  if (state.experimentApplied) {
    loadScenario(sc.id);
    return;
  }
  const patch = sc.experiment.patch ?? {};
  clearTransientNotice();

  let modelChanged = false;
  if (patch.modelId && MODELS[patch.modelId]) {
    state.modelId = patch.modelId;
    modelChanged = true;
  }
  if (patch.precision) {
    state.precision = resolveModelPrecision(MODELS[state.modelId], patch.precision);
    modelChanged = true;
  }

  let topoChanged = false;
  if (patch.fabricId && FABRICS[patch.fabricId]) {
    state.topology.fabricId = patch.fabricId;
    topoChanged = true;
  }
  if (patch.ramGB != null) {
    for (const n of state.topology.nodes) n.ramGB = patch.ramGB;
    topoChanged = true;
  }
  if (patch.nvmeTierId && NVME_TIERS[patch.nvmeTierId]) {
    for (const n of state.topology.nodes) {
      if (n.nvme) n.nvme.tierId = patch.nvmeTierId;
    }
    topoChanged = true;
  }

  let workloadChanged = false;
  if (patch.routing) {
    state.workload.routing = patch.routing;
    workloadChanged = true;
  }
  if (patch.sharedSystemPrompt != null) {
    state.workload.sharedSystemPrompt = Boolean(patch.sharedSystemPrompt);
    workloadChanged = true;
  }

  if (modelChanged) {
    sim.topology = cloneTopology(state.topology);
    sim.updateModel(state.modelId, state.precision);
    sim.drainVisualEvents();
    renderer.clearAnimations();
  } else if (topoChanged) {
    sim.updateTopology(state.topology);
  }
  if (workloadChanged) {
    sim.updateWorkload(state.workload);
  }
  // Measure the experiment on its own: drop the pre-change samples from the 30-minute rolling window
  sim.resetMetrics();

  state.experimentApplied = true;
  state.studyPrompt = sc.experiment.resultPrompt;
  syncAllUI();
}

// ---- Left Draggable Isometric Palette ----
function buildPalette() {
  const groups = [
    {
      title: "Nodes & GPUs",
      items: [
        { kind: "node", label: "Compute Node", spec: "Add server to cluster", accent: "#3b82f6" },
        ...GPU_LIST.filter((g) => ["h100", "h200", "b200", "b300", "gb200", "vr200"].includes(g.id)).map((g) => ({
          kind: "gpu",
          gpuId: g.id,
          label: g.shortName,
          spec: `${g.hbmGB} GB · ${(g.hbmBwGBs / 1000).toFixed(1)} TB/s`,
          accent: g.accent,
        })),
      ],
    },
    {
      title: "Memory & Storage Tiers",
      items: [
        { kind: "ram", ramGB: 128, label: "+128 GB RAM", spec: "Host DRAM / C2C", accent: "#0d9488" },
        { kind: "ram", ramGB: 256, label: "+256 GB RAM", spec: "Host DRAM / C2C", accent: "#0d9488" },
        ...NVME_LIST.filter((t) => ["nvme-gen5", "nvme-raid-gds", "bf4-icms"].includes(t.id)).map((t) => ({
          kind: "nvme",
          tierId: t.id,
          label: t.shortName,
          spec: `${t.bwGBs} GB/s · ${t.latencyUs} µs`,
          accent: "#d97706",
        })),
        ...SHARED_LIST.map((s) => ({
          kind: "shared",
          tierId: s.id,
          label: s.shortName,
          spec: `${s.bwGBs} GB/s · ${s.latencyUs >= 1000 ? s.latencyUs / 1000 + " ms" : s.latencyUs + " µs"}`,
          accent: "#4f46e5",
        })),
      ],
    },
    {
      title: "Network Fabric",
      items: FABRIC_LIST.map((f) => ({
        kind: "fabric",
        fabricId: f.id,
        label: f.shortName,
        spec: `${f.bwGBs} GB/s${f.perGpu ? "/GPU" : "/node"} · ${f.latencyUs} µs`,
        accent: f.color,
      })),
    },
  ];

  const root = $("palette-list");
  root.replaceChildren();
  for (const grp of groups) {
    const sec = document.createElement("div");
    sec.className = "palette-group";
    const h3 = document.createElement("h3");
    h3.textContent = grp.title;
    const grid = document.createElement("div");
    grid.className = "palette-grid";

    for (const item of grp.items) {
      const card = document.createElement("div");
      card.className = "palette-card";
      card.setAttribute("role", "button");
      card.setAttribute("tabindex", "0");
      card.dataset.dragItem = JSON.stringify(item);
      if (item.kind === "fabric") card.dataset.fabricId = item.fabricId;
      card.innerHTML = `
        <span class="palette-icon">${isoIconSvg(item.kind, item.accent)}</span>
        <span class="palette-info">
          <span class="palette-name">${item.label}</span>
          <span class="palette-spec">${item.spec}</span>
        </span>
      `;
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          applyQuickAdd(item);
        }
      });
      grid.append(card);
    }

    sec.append(h3, grid);
    root.append(sec);
  }
}

function syncPaletteActiveFabric() {
  for (const el of document.querySelectorAll("[data-fabric-id]")) {
    el.classList.toggle("is-active-fabric", el.dataset.fabricId === state.topology.fabricId);
  }
}

// ---- Topology Mutations (from Drag-Drop, Quick-Add, or Inspector) ----
function commitTopology(hint = null) {
  state.scenarioId = null;
  state.experimentApplied = false;
  clearTransientNotice();
  if (hint) state.studyPrompt = hint;
  sim.updateTopology(state.topology);
  syncPaletteActiveFabric();
  syncScenarioPills();
  renderScene();
  renderInspector();
  updateMetricsUI();
}

function addComputeNode() {
  if (state.topology.nodes.length >= MAX_NODES) {
    showTransientNotice(`Maximum of ${MAX_NODES} compute nodes reached in the studio canvas.`);
    return;
  }
  const tpl = state.topology.nodes[state.topology.nodes.length - 1] ?? {
    gpuId: "h100",
    gpuCount: 2,
    ramGB: 128,
    nvme: null,
  };
  state.topology.nodes.push({
    id: `node-${state.nextNodeNum++}`,
    gpuId: tpl.gpuId,
    gpuCount: tpl.gpuCount,
    ramGB: tpl.ramGB,
    nvme: tpl.nvme ? { ...tpl.nvme } : null,
  });
  sim.drainVisualEvents();
  renderer.clearAnimations();
  const fab = FABRICS[state.topology.fabricId];
  const hint =
    state.topology.nodes.length === 1
      ? `Added Node 1 (${tpl.gpuCount}× ${GPUS[tpl.gpuId].shortName}). Drag GPUs, RAM, or a 2nd node to expand.`
      : `Added Node ${state.topology.nodes.length}. Follow-ups routed across nodes now traverse ${fab.name}.`;
  commitTopology(hint);
}

function applyDropToNode(item, nodeIdx) {
  const node = state.topology.nodes[nodeIdx];
  if (!node) return;
  if (item.kind === "gpu") {
    if (node.gpuId === item.gpuId) {
      node.gpuCount = Math.min(8, node.gpuCount + 1);
      commitTopology(`Upgraded Node ${nodeIdx + 1} to ${node.gpuCount}× ${GPUS[node.gpuId].shortName}.`);
    } else {
      node.gpuId = item.gpuId;
      commitTopology(`Switched Node ${nodeIdx + 1} GPUs to ${node.gpuCount}× ${GPUS[node.gpuId].name}.`);
    }
  } else if (item.kind === "ram") {
    node.ramGB = Math.min(4096, (node.ramGB ?? 0) + item.ramGB);
    commitTopology(`Expanded Node ${nodeIdx + 1} Host RAM to ${node.ramGB} GB.`);
  } else if (item.kind === "nvme") {
    const tier = NVME_TIERS[item.tierId];
    if (node.nvme && node.nvme.tierId === item.tierId) {
      node.nvme.capacityGB = Math.min(4096, node.nvme.capacityGB + tier.defaultGB);
      commitTopology(`Expanded Node ${nodeIdx + 1} ${tier.shortName} to ${node.nvme.capacityGB} GB.`);
    } else {
      node.nvme = { tierId: item.tierId, capacityGB: node.nvme?.capacityGB ?? tier.defaultGB };
      commitTopology(`Attached ${tier.name} (${node.nvme.capacityGB} GB) to Node ${nodeIdx + 1}.`);
    }
  }
}

function applyDrop(item, target) {
  if (!target) return;
  if (target.kind === "add-node") {
    addComputeNode();
  } else if (target.kind === "fabric") {
    state.topology.fabricId = item.fabricId;
    const fab = FABRICS[item.fabricId];
    const totalGpus = state.topology.nodes.reduce((sum, n) => sum + n.gpuCount, 0);
    const hint =
      state.topology.nodes.length < 2
        ? `Switched fabric to ${fab.name}. Add a 2nd Compute Node to see cross-node peer cache reads!`
        : fab.nvlinkDomainMaxGpus > 0 && totalGpus > fab.nvlinkDomainMaxGpus
          ? `${totalGpus} GPUs exceeds ${fab.name}'s ${fab.nvlinkDomainMaxGpus}-GPU rack domain — falling back to scale-out InfiniBand.`
          : fab.nvlinkDomainMaxGpus > 0
            ? `Switched to ${fab.name} — nodes now share a unified NVLink 72 HBM domain (${fab.bwGBs} GB/s/GPU)!`
            : `Switched fabric to ${fab.name} (${fab.bwGBs} GB/s${fab.perGpu ? " per GPU rail" : " per node"}).`;
    commitTopology(hint);
  } else if (target.kind === "shared") {
    const st = SHARED_TIERS[item.tierId];
    state.topology.shared = {
      tierId: item.tierId,
      capacityGB: state.topology.shared?.capacityGB ?? st.defaultGB,
    };
    commitTopology(`Attached ${st.name} (${state.topology.shared.capacityGB} GB limit) as Tier 3 shared store.`);
  } else if (target.kind === "node") {
    applyDropToNode(item, target.nodeIdx);
  }
}

function applyQuickAdd(item) {
  if (item.kind === "node") {
    addComputeNode();
  } else if (item.kind === "fabric") {
    applyDrop(item, { kind: "fabric" });
  } else if (item.kind === "shared") {
    applyDrop(item, { kind: "shared" });
  } else {
    if (state.topology.nodes.length === 0) {
      state.topology.nodes.push({
        id: `node-${state.nextNodeNum++}`,
        gpuId: item.kind === "gpu" ? item.gpuId : "h100",
        gpuCount: 1,
        ramGB: item.kind === "ram" ? item.ramGB : 128,
        nvme: item.kind === "nvme" ? { tierId: item.tierId, capacityGB: NVME_TIERS[item.tierId].defaultGB } : null,
      });
      sim.drainVisualEvents();
      renderer.clearAnimations();
      commitTopology(`Created Node 1 with ${item.label}.`);
      return;
    }
    const targetIdx = state.selected?.kind === "node" ? state.selected.nodeIdx : 0;
    applyDropToNode(item, Math.min(targetIdx, state.topology.nodes.length - 1));
  }
}

// Wire Drag & Drop
new DragDropController({
  paletteRoot: $("palette-list"),
  canvasSvg: $("iso-canvas"),
  renderer,
  onDrop: applyDrop,
  onQuickAdd: applyQuickAdd,
  onSnapChange: (snapTarget, draggingKind) => {
    state.snapTarget = snapTarget;
    state.draggingKind = draggingKind;
    renderScene();
  },
});

// ---- Contextual Inspector Popover ----
function renderInspector() {
  const box = $("inspector");
  const sel = state.selected;
  if (!sel) {
    box.hidden = true;
    return;
  }

  // Preserve keyboard focus across inspector rebuilds when a stepper/select inside it triggered the update
  const prevFocusKey =
    document.activeElement && box.contains(document.activeElement)
      ? document.activeElement.dataset.focusKey ?? null
      : null;

  box.hidden = false;
  box.replaceChildren();

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "inspector-close";
  closeBtn.dataset.focusKey = "close";
  closeBtn.textContent = "×";
  closeBtn.setAttribute("aria-label", "Close inspector");
  closeBtn.addEventListener("click", () => {
    state.selected = null;
    renderScene();
    renderInspector();
  });

  const restoreFocus = () => {
    if (!prevFocusKey) return;
    let target = box.querySelector(`[data-focus-key="${CSS.escape(prevFocusKey)}"]`);
    if (target?.disabled) {
      const altKey = prevFocusKey.endsWith("-minus")
        ? prevFocusKey.replace(/-minus$/, "-plus")
        : prevFocusKey.endsWith("-plus")
          ? prevFocusKey.replace(/-plus$/, "-minus")
          : "close";
      target = box.querySelector(`[data-focus-key="${CSS.escape(altKey)}"]`) ?? closeBtn;
    }
    if (target && !target.disabled) target.focus({ preventScroll: true });
  };

  if (sel.kind === "node") {
    const idx = sel.nodeIdx;
    const node = state.topology.nodes[idx];
    if (!node) {
      box.hidden = true;
      return;
    }
    const head = document.createElement("div");
    head.className = "inspector-head";
    const h3 = document.createElement("h3");
    h3.textContent = `Compute Node ${idx + 1}`;
    head.append(h3, closeBtn);
    box.append(head);

    // GPU Chip selector
    const gpuField = document.createElement("div");
    gpuField.className = "insp-field";
    gpuField.innerHTML = `<label for="insp-gpu-sel">GPU Model <span>${GPUS[node.gpuId].hostBusLabel}</span></label>`;
    const gpuSel = document.createElement("select");
    gpuSel.id = "insp-gpu-sel";
    gpuSel.dataset.focusKey = "node-gpu";
    for (const g of GPU_LIST) {
      const opt = document.createElement("option");
      opt.value = g.id;
      opt.textContent = `${g.name} (${g.hbmGB} GB)`;
      gpuSel.append(opt);
    }
    gpuSel.value = node.gpuId;
    gpuSel.addEventListener("change", () => {
      node.gpuId = gpuSel.value;
      commitTopology(`Node ${idx + 1} switched to ${GPUS[node.gpuId].name}.`);
    });
    gpuField.append(gpuSel);
    box.append(gpuField);

    // GPU Count stepper
    box.append(
      makeStepperField(
        "GPUs in Node",
        `${node.gpuCount} × ${GPUS[node.gpuId].hbmGB} GB`,
        node.gpuCount <= 1,
        node.gpuCount >= 8,
        () => {
          node.gpuCount = Math.max(1, node.gpuCount - 1);
          commitTopology();
        },
        () => {
          node.gpuCount = Math.min(8, node.gpuCount + 1);
          commitTopology();
        },
        "node-gpu-count",
      ),
    );

    // Host RAM stepper
    const ramIdx = nearestStopIndex(RAM_STOPS, node.ramGB);
    box.append(
      makeStepperField(
        "Host CPU RAM (Tier 1)",
        node.ramGB > 0 ? `${node.ramGB} GB` : "Off (0 GB)",
        ramIdx <= 0,
        ramIdx >= RAM_STOPS.length - 1,
        () => {
          node.ramGB = RAM_STOPS[Math.max(0, ramIdx - 1)];
          commitTopology();
        },
        () => {
          node.ramGB = RAM_STOPS[Math.min(RAM_STOPS.length - 1, ramIdx + 1)];
          commitTopology();
        },
        "node-ram",
      ),
    );

    // Local NVMe selector
    const nvField = document.createElement("div");
    nvField.className = "insp-field";
    nvField.innerHTML = `<label for="insp-nvme-sel">Local NVMe Tier (Tier 2)</label>`;
    const nvSel = document.createElement("select");
    nvSel.id = "insp-nvme-sel";
    nvSel.dataset.focusKey = "node-nvme";
    nvSel.innerHTML = `<option value="">None (Off)</option>`;
    for (const t of NVME_LIST) {
      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = `${t.shortName} (${t.bwGBs} GB/s)`;
      nvSel.append(opt);
    }
    nvSel.value = node.nvme?.tierId ?? "";
    nvSel.addEventListener("change", () => {
      if (!nvSel.value) node.nvme = null;
      else node.nvme = { tierId: nvSel.value, capacityGB: node.nvme?.capacityGB ?? NVME_TIERS[nvSel.value].defaultGB };
      commitTopology();
    });
    nvField.append(nvSel);
    box.append(nvField);

    if (node.nvme) {
      const nvIdx = nearestStopIndex(NVME_STOPS, node.nvme.capacityGB);
      box.append(
        makeStepperField(
          "NVMe Cache Limit",
          `${node.nvme.capacityGB} GB`,
          nvIdx <= 0,
          nvIdx >= NVME_STOPS.length - 1,
          () => {
            node.nvme.capacityGB = NVME_STOPS[Math.max(0, nvIdx - 1)];
            commitTopology();
          },
          () => {
            node.nvme.capacityGB = NVME_STOPS[Math.min(NVME_STOPS.length - 1, nvIdx + 1)];
            commitTopology();
          },
          "node-nvme-cap",
        ),
      );
    }

    // Actions row
    const actions = document.createElement("div");
    actions.className = "insp-actions";
    const cloneBtn = document.createElement("button");
    cloneBtn.type = "button";
    cloneBtn.className = "btn-ghost";
    cloneBtn.dataset.focusKey = "node-dup";
    cloneBtn.textContent = "Duplicate Node";
    cloneBtn.disabled = state.topology.nodes.length >= MAX_NODES;
    cloneBtn.addEventListener("click", () => {
      state.topology.nodes.push({
        id: `node-${state.nextNodeNum++}`,
        gpuId: node.gpuId,
        gpuCount: node.gpuCount,
        ramGB: node.ramGB,
        nvme: node.nvme ? { ...node.nvme } : null,
      });
      sim.drainVisualEvents();
      renderer.clearAnimations();
      commitTopology(`Cloned Node ${idx + 1} → Node ${state.topology.nodes.length}.`);
    });
    actions.append(cloneBtn);

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn-danger-soft";
    rmBtn.dataset.focusKey = "node-remove";
    rmBtn.textContent = "Remove";
    rmBtn.addEventListener("click", () => {
      state.topology.nodes.splice(idx, 1);
      state.selected = null;
      sim.drainVisualEvents();
      renderer.clearAnimations();
      commitTopology(
        state.topology.nodes.length === 0
          ? "Removed last compute node. Click the empty bay or drag Compute Node to add one."
          : `Removed Node ${idx + 1}.`,
      );
    });
    actions.append(rmBtn);
    box.append(actions);
    restoreFocus();
    return;
  }

  if (sel.kind === "fabric") {
    const head = document.createElement("div");
    head.className = "inspector-head";
    const h3 = document.createElement("h3");
    h3.textContent = "Network Fabric Switch";
    head.append(h3, closeBtn);
    box.append(head);

    for (const f of FABRIC_LIST) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `fabric-option ${f.id === state.topology.fabricId ? "is-active" : ""}`;
      btn.dataset.focusKey = `fabric-${f.id}`;
      btn.innerHTML = `<span>${f.name}</span><small>${f.bwGBs} GB/s${f.perGpu ? "/GPU" : ""} · ${f.latencyUs}µs</small>`;
      btn.addEventListener("click", () => {
        applyDrop({ kind: "fabric", fabricId: f.id }, { kind: "fabric" });
      });
      box.append(btn);
    }
    restoreFocus();
    return;
  }

  if (sel.kind === "shared") {
    const head = document.createElement("div");
    head.className = "inspector-head";
    const h3 = document.createElement("h3");
    h3.textContent = "Shared Cluster Store (Tier 3)";
    head.append(h3, closeBtn);
    box.append(head);

    const field = document.createElement("div");
    field.className = "insp-field";
    field.innerHTML = `<label for="insp-shared-sel">Storage Class</label>`;
    const selEl = document.createElement("select");
    selEl.id = "insp-shared-sel";
    selEl.dataset.focusKey = "shared-tier";
    selEl.innerHTML = `<option value="">None (Off)</option>`;
    for (const s of SHARED_LIST) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = `${s.name} (${s.bwGBs} GB/s)`;
      selEl.append(opt);
    }
    selEl.value = state.topology.shared?.tierId ?? "";
    selEl.addEventListener("change", () => {
      if (!selEl.value) state.topology.shared = null;
      else state.topology.shared = { tierId: selEl.value, capacityGB: state.topology.shared?.capacityGB ?? SHARED_TIERS[selEl.value].defaultGB };
      commitTopology();
    });
    field.append(selEl);
    box.append(field);

    if (state.topology.shared) {
      const shIdx = nearestStopIndex(SHARED_STOPS, state.topology.shared.capacityGB);
      box.append(
        makeStepperField(
          "Storage Quota (Eviction Limit)",
          `${state.topology.shared.capacityGB} GB`,
          shIdx <= 0,
          shIdx >= SHARED_STOPS.length - 1,
          () => {
            state.topology.shared.capacityGB = SHARED_STOPS[Math.max(0, shIdx - 1)];
            commitTopology();
          },
          () => {
            state.topology.shared.capacityGB = SHARED_STOPS[Math.min(SHARED_STOPS.length - 1, shIdx + 1)];
            commitTopology();
          },
          "shared-cap",
        ),
      );
    }
    restoreFocus();
  }
}

function makeStepperField(labelText, valText, disableMinus, disablePlus, onMinus, onPlus, focusKey = "step") {
  const wrap = document.createElement("div");
  wrap.className = "insp-field";
  const lbl = document.createElement("label");
  lbl.textContent = labelText;
  const row = document.createElement("div");
  row.className = "stepper";
  const bMinus = document.createElement("button");
  bMinus.type = "button";
  bMinus.textContent = "−";
  bMinus.dataset.focusKey = `${focusKey}-minus`;
  bMinus.setAttribute("aria-label", `Decrease ${labelText}`);
  bMinus.disabled = disableMinus;
  bMinus.addEventListener("click", onMinus);
  const val = document.createElement("span");
  val.className = "stepper-val";
  val.textContent = valText;
  const bPlus = document.createElement("button");
  bPlus.type = "button";
  bPlus.textContent = "+";
  bPlus.dataset.focusKey = `${focusKey}-plus`;
  bPlus.setAttribute("aria-label", `Increase ${labelText}`);
  bPlus.disabled = disablePlus;
  bPlus.addEventListener("click", onPlus);
  row.append(bMinus, val, bPlus);
  wrap.append(lbl, row);
  return wrap;
}

function nearestStopIndex(stops, val) {
  let best = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < stops.length; i++) {
    const d = Math.abs(stops[i] - val);
    if (d < bestDiff) {
      bestDiff = d;
      best = i;
    }
  }
  return best;
}

function formatTurnsLabel(v) {
  if (v !== 1) return `${v} turns`;
  return state.workload.sharedSystemPrompt ? "1 turn (sys prompt)" : "1 turn (no reuse)";
}

function renderSysPromptHint() {
  const el = $("sys-prompt-hint");
  if (!state.workload.sharedSystemPrompt) {
    el.textContent = "Off — every new chat starts 100% cold";
    return;
  }
  const tok = state.workload.tokensPerTurn;
  if (tok < 1024) {
    el.innerHTML = `Needs ≥ 1,024 tok/turn <span class="hint-pill">0% Turn-1 hit</span>`;
    return;
  }
  const expectedPct = ((0.5 * 512) / tok) * 100;
  el.innerHTML = `50% of chats share 512 tok <span class="hint-pill">~${expectedPct.toFixed(1)}% Turn-1 hit</span>`;
}

function updateSysPromptExplainStrip() {
  const strip = $("sys-explain-strip");
  if (!state.workload.sharedSystemPrompt) {
    strip.hidden = true;
    return;
  }
  strip.hidden = false;
  const tok = state.workload.tokensPerTurn;
  const tokStr = tok.toLocaleString("en-US");
  if (tok < 1024) {
    strip.innerHTML = `<span class="info-title">Shared System Prompt: inactive at ${tokStr} tok/turn</span>Needs at least <span class="info-math">1,024 tok/turn</span> so a 512-tok shared prompt leaves room for user input.`;
    return;
  }
  const perSharedPct = (512 / tok) * 100;
  const avgTurn1Pct = 0.5 * perSharedPct;
  if (state.workload.avgTurns === 1) {
    strip.innerHTML =
      `<span class="info-title">Why ~${avgTurn1Pct.toFixed(1)}% hits at 1 turn?</span>` +
      `Half of chats (<strong>50%</strong>) reuse a cached <strong>512-tok</strong> system prompt ` +
      `(<span class="info-math">512 / ${tokStr} = ${perSharedPct.toFixed(0)}%</span> of Turn 1); ` +
      `the other half start cold (<span class="info-math">0%</span>) → <strong>~${avgTurn1Pct.toFixed(1)}% avg</strong>.`;
  } else {
    strip.innerHTML =
      `<span class="info-title">Shared System Prompt active</span>` +
      `Half of new chats (<strong>50%</strong>) reuse a cached <strong>512-tok</strong> prefix on Turn 1 ` +
      `(<span class="info-math">~${avgTurn1Pct.toFixed(1)}%</span> Turn-1 hit before multi-turn reuse).`;
  }
}

// ---- Workload Controls (4 Minimal Sliders + Routing & Shared Prompt Toggles) ----
function initWorkloadControls() {
  const bindSlider = (id, outId, key, fmt) => {
    const el = $(id);
    el.addEventListener("input", () => {
      const val = Number(el.value);
      state.workload[key] = val;
      $(outId).textContent = fmt(val);
      if (key === "tokensPerTurn" || key === "avgTurns") {
        renderSysPromptHint();
        updateSysPromptExplainStrip();
      }
      sim.updateWorkload({ [key]: val });
      updateMetricsUI();
    });
  };
  bindSlider("sl-rate", "out-rate", "requestRatePerMin", (v) => `${v} req/min`);
  bindSlider("sl-turns", "out-turns", "avgTurns", formatTurnsLabel);
  bindSlider("sl-think", "out-think", "thinkTimeS", (v) => (v >= 60 ? `${(v / 60).toFixed(v % 60 ? 1 : 0)} min` : `${v} s`));
  bindSlider("sl-tokens", "out-tokens", "tokensPerTurn", (v) => `${v.toLocaleString("en-US")} tok`);

  for (const btn of [$("route-rr"), $("route-cache")]) {
    btn.addEventListener("click", () => {
      if (state.workload.routing === btn.dataset.route) return;
      state.workload.routing = btn.dataset.route;
      state.scenarioId = null;
      state.experimentApplied = false;
      sim.updateWorkload({ routing: state.workload.routing });
      syncScenarioPills();
      syncWorkloadControls();
      updateMetricsUI();
    });
  }

  for (const btn of [$("sys-prompt-off"), $("sys-prompt-on")]) {
    btn.addEventListener("click", () => {
      state.workload.sharedSystemPrompt = btn.dataset.sys === "on";
      state.scenarioId = null;
      state.experimentApplied = false;
      clearTransientNotice();
      const tok = state.workload.tokensPerTurn;
      const avgPct = tok >= 1024 ? (((0.5 * 512) / tok) * 100).toFixed(1) : "0.0";
      state.studyPrompt = state.workload.sharedSystemPrompt
        ? `Shared system prompt enabled: half of new chats reuse a cached 512-token app prompt on Turn 1 (~${avgPct}% Turn-1 hit at ${tok.toLocaleString("en-US")} tok/turn, blending over the 30m window).`
        : "Shared system prompt disabled: every new chat starts 100% cold on Turn 1 (0% hit rate at 1 turn once older 30m history expires or after Reset).";
      sim.updateWorkload({ sharedSystemPrompt: state.workload.sharedSystemPrompt });
      syncScenarioPills();
      syncWorkloadControls();
      updateMetricsUI();
    });
  }

  // Study Drawer Tabs
  const drawer = $("study-drawer");
  const tabMath = $("tab-math");
  const tabLog = $("tab-log");
  drawer.addEventListener("toggle", () => {
    if (drawer.open) updateStudyDrawer(sim.getSnapshot(), true);
  });
  tabMath.addEventListener("click", () => {
    tabMath.setAttribute("aria-selected", "true");
    tabLog.setAttribute("aria-selected", "false");
    $("pane-math").hidden = false;
    $("pane-log").hidden = true;
    updateStudyDrawer(sim.getSnapshot(), true);
  });
  tabLog.addEventListener("click", () => {
    tabMath.setAttribute("aria-selected", "false");
    tabLog.setAttribute("aria-selected", "true");
    $("pane-math").hidden = true;
    $("pane-log").hidden = false;
    updateStudyDrawer(sim.getSnapshot(), true);
  });
}

function syncWorkloadControls() {
  const w = state.workload;
  $("sl-rate").value = w.requestRatePerMin;
  $("out-rate").textContent = `${w.requestRatePerMin} req/min`;
  $("sl-turns").value = w.avgTurns;
  $("out-turns").textContent = formatTurnsLabel(w.avgTurns);
  $("sl-think").value = w.thinkTimeS;
  $("out-think").textContent = w.thinkTimeS >= 60 ? `${(w.thinkTimeS / 60).toFixed(w.thinkTimeS % 60 ? 1 : 0)} min` : `${w.thinkTimeS} s`;
  $("sl-tokens").value = w.tokensPerTurn;
  $("out-tokens").textContent = `${w.tokensPerTurn.toLocaleString("en-US")} tok`;
  $("route-rr").setAttribute("aria-pressed", String(w.routing === "round-robin"));
  $("route-cache").setAttribute("aria-pressed", String(w.routing === "cache-aware"));
  $("sys-prompt-off").setAttribute("aria-pressed", String(!w.sharedSystemPrompt));
  $("sys-prompt-on").setAttribute("aria-pressed", String(Boolean(w.sharedSystemPrompt)));
  renderSysPromptHint();
  updateSysPromptExplainStrip();
}

function syncTransport() {
  $("btn-play").textContent = state.playing ? "Pause" : "Play";
  $("speed-select").value = String(state.speed);
}

function syncScenarioPills() {
  for (const btn of $("scenario-bar").children) {
    btn.setAttribute("aria-pressed", String(btn.dataset.scenarioId === state.scenarioId));
  }
}

function syncModelHeader() {
  const model = MODELS[state.modelId];
  state.precision = resolveModelPrecision(model, state.precision);
  $("model-select").value = state.modelId;
  const nativeLabel = precisionWeightLabel(model, model.nativePrecision);
  for (const [id, prec] of [
    ["prec-bf16", "bf16"],
    ["prec-fp8", "fp8"],
    ["prec-fp4", "fp4"],
  ]) {
    const btn = $(id);
    const supported = model.supportedPrecisions.includes(prec);
    btn.disabled = !supported;
    btn.setAttribute("aria-pressed", String(state.precision === prec));
    if (!supported) {
      btn.title = `Not available — ${model.shortName} is released natively in ${nativeLabel} (no ${prec.toUpperCase()} checkpoint)`;
    } else if (prec === model.nativePrecision) {
      const kvLabel = prec === "bf16" ? "BF16" : "FP8";
      btn.title = `Native release precision (${nativeLabel} weights · ${kvLabel} KV cache)`;
    } else {
      const wLabel = precisionWeightLabel(model, prec);
      btn.title = `Quantized from ${nativeLabel} to ${wLabel} weights · FP8 KV cache`;
    }
  }
  const bpt = kvBytesPerToken(model, state.precision);
  const kib = bpt / KIB;
  const kvStr = kib >= 1 ? `${kib.toFixed(1)} KiB/tok` : `${bpt} B/tok`;
  const wLabel = precisionWeightLabel(model, state.precision);
  const wBytes = modelWeightsBytes(model, state.precision);
  $("kv-bpt-badge").textContent = kvStr;
  $("kv-bpt-badge").title = `Theoretical KV cache (${kvStr}) · Weights: ${formatBytes(wBytes)} (${wLabel})`;
}

function renderScene() {
  renderer.renderTopology(state.topology, sim.capacity, {
    selected: state.selected,
    snapTarget: state.snapTarget,
    draggingKind: state.draggingKind,
    workload: state.workload,
  });
  renderer.updateLiveState(sim.getSnapshot(), state.topology, state.workload);
}

function updateBanner() {
  const banner = $("study-banner");
  const tag = $("study-banner-tag");
  const text = $("study-banner-text");
  const actionBtn = $("study-banner-action");
  const cap = sim.capacity;
  const activeScenario = state.scenarioId ? SCENARIOS.find((x) => x.id === state.scenarioId) : null;

  banner.classList.remove("is-error", "is-warn", "is-experiment");
  actionBtn.hidden = true;

  if (state.transientNotice) {
    tag.textContent = "Notice";
    text.textContent = state.transientNotice;
  } else if (cap.placement === "empty") {
    banner.classList.add("is-warn");
    tag.textContent = "No Nodes";
    text.textContent = "Your cluster has 0 compute nodes. Click the empty bay or drag Compute Node from the left palette to add a server.";
  } else if (!cap.fits) {
    banner.classList.add("is-error");
    tag.textContent = "Weights Overflow";
    const m = MODELS[state.modelId];
    const smallerPrecs = (m.supportedPrecisions ?? []).filter(
      (p) => (p === "fp8" && state.precision === "bf16") || (p === "fp4" && state.precision !== "fp4"),
    );
    const quantHint = smallerPrecs.length ? `switch to ${smallerPrecs.map((p) => p.toUpperCase()).join("/")} or ` : "";
    text.textContent = `${m.name} (${precisionWeightLabel(m, state.precision)}) needs ${formatBytes(cap.weightsBytes)} HBM (${formatBytes(cap.deficitBytes)} more). Drag more GPUs or Compute Nodes onto the canvas, or ${quantHint}pick a smaller model.`;
  } else if (cap.sizingWarning) {
    banner.classList.add("is-warn");
    tag.textContent = cap.nvlinkExceeded
      ? "NVLink 72 Limit"
      : cap.standbyNodeIndices?.length
        ? cap.placement === "pipeline"
          ? "Pipeline Standby"
          : "Standby Node"
        : "Write-Through Tip";
    text.textContent = cap.sizingWarning;
  } else {
    if (activeScenario?.experiment) {
      banner.classList.toggle("is-experiment", state.experimentApplied);
      tag.textContent = state.experimentApplied ? "Experiment" : "Guided Study";
      actionBtn.hidden = false;
      actionBtn.textContent = state.experimentApplied ? "↺ Restore baseline" : `Try: ${activeScenario.experiment.label} →`;
      actionBtn.title = state.experimentApplied
        ? `Restore ${activeScenario.title} baseline configuration`
        : `Run one-click experiment: ${activeScenario.experiment.label}`;
    } else {
      tag.textContent = state.scenarioId ? "Guided Study" : "Live Sandbox";
    }
    text.textContent = state.studyPrompt;
  }
}

function formatClock(seconds) {
  const s = Math.floor(seconds);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

let lastMathKey = "";

function updateStudyDrawer(snap = null, force = false) {
  const drawer = $("study-drawer");
  if (!force && !drawer.open) return;

  const mathPane = $("pane-math");
  if (!mathPane.hidden) {
    const mathKey = JSON.stringify([state.modelId, state.precision, state.topology, state.workload]);
    if (force || mathKey !== lastMathKey) {
      lastMathKey = mathKey;
      const cards = buildFormulaCards(state.topology, state.modelId, state.precision, state.workload);
      mathPane.innerHTML = cards
        .map((c) => {
          const rowsHtml = (c.rows ?? []).length
            ? `<div class="formula-rows">${c.rows
                .map(
                  (r) => `<div class="formula-row ${r.emphasis ? "is-emph" : ""} ${r.muted ? "is-muted" : ""}">
                    <span class="formula-key">${r.dot ? `<i style="background:${r.dot}"></i>` : ""}<span>${r.labelHtml}${r.sub ? `<small class="formula-sub">${r.sub}</small>` : ""}</span></span>
                    <span class="formula-val">${r.value}</span>
                  </div>`,
                )
                .join("")}</div>`
            : "";
          const noteHtml = c.note ? `<div class="formula-note is-${c.noteKind ?? "info"}">${c.note}</div>` : "";
          return `<div class="formula-card">
            <div class="formula-head">
              <h4><span class="formula-num">${c.num}</span>${c.title}</h4>
              ${c.badge ? `<span class="formula-badge">${c.badge}</span>` : ""}
            </div>
            ${c.summary ? `<p class="formula-summary">${c.summary}</p>` : ""}
            <div class="formula-eq">${c.formulaHtml ?? c.formula}</div>
            ${rowsHtml}
            ${noteHtml}
          </div>`;
        })
        .join("");
    }
  }

  const logPane = $("pane-log");
  if (snap && !logPane.hidden) {
    if (!snap.recentLog.length) {
      logPane.innerHTML = `<p class="log-empty">Waiting for requests…</p>`;
    } else {
      logPane.innerHTML = snap.recentLog
        .slice(0, 8)
        .map((entry) => {
          const meta = TIER_META[entry.dominantTier] ?? TIER_META.gpu;
          let timeLabel;
          if (entry.dominantTier === "cold") {
            timeLabel = "Cold (Turn 1)";
          } else if (entry.missTokens > 0 && entry.hitTokens === 0) {
            timeLabel = `MISS · ${formatMs(entry.effectivePrefixMs)}`;
          } else if (entry.missTokens > 0 && entry.hitTokens > 0) {
            timeLabel = `Partial Miss · ${formatMs(entry.effectivePrefixMs)}`;
          } else if (entry.sysPromptHit) {
            timeLabel = `Sys ${meta.shortLabel} · ${formatMs(entry.cacheReadMs)}`;
          } else {
            timeLabel = `${meta.shortLabel} · ${formatMs(entry.cacheReadMs)}`;
          }
          const tokCount = entry.turn === 1 ? entry.totalTokens : entry.prefixTokens;
          const turnLabel = entry.sysPromptHit ? "T1 (sys)" : `T${entry.turn}`;
          return `<div class="log-item">
            <span class="log-meta">Chat #${entry.convId} · ${turnLabel} · ${formatTokens(tokCount)} tok → N${entry.nodeIdx + 1}</span>
            <span class="log-tier" style="background:${meta.softBg};color:${meta.color}">${timeLabel}</span>
          </div>`;
        })
        .join("");
    }
  }
}

function updateMetricsUI() {
  const snap = sim.getSnapshot();
  const cap = snap.capacity;

  $("sim-clock").textContent = formatClock(snap.now);
  updateBanner();

  // KPI 1: KV Cache Capacity
  $("kpi-total-tokens").textContent = formatTokens(cap.tokens.total);
  $("kpi-total-gb").textContent = `${formatBytes(cap.bytes.total)} unique`;
  $("kpi-fill-pct").textContent = `${Math.round(snap.fill.total * 100)}% used (${formatTokens(snap.usedTokens.total)})`;
  const activeTps = cap.nodes.filter((n) => n.role === "active").map((n) => n.tp);
  const tpLabel =
    activeTps.length === 0
      ? "TP=0"
      : Math.min(...activeTps) === Math.max(...activeTps)
        ? `TP=${activeTps[0]}`
        : `TP=${Math.min(...activeTps)}–${Math.max(...activeTps)}`;
  $("placement-badge").textContent =
    cap.placement === "empty"
      ? "0 Nodes"
      : cap.placement === "overflow"
        ? "Model too large"
        : cap.placement === "pipeline"
          ? `${cap.totalReplicas}× PP=${cap.pp} · ${tpLabel}`
          : `${cap.totalReplicas}× Replica${cap.totalReplicas > 1 ? "s" : ""} · ${tpLabel}`;

  // Capacity stacked bar & per-tier fill rows
  const capTiers = [
    { key: "gpu", label: "GPU HBM", color: TIER_META.gpu.color },
    { key: "ram", label: "Host RAM", color: TIER_META.ram.color },
    { key: "nvme", label: "Local NVMe", color: TIER_META.nvme.color },
    { key: "shared", label: "Shared", color: TIER_META.shared.color },
  ];

  const sumPhysicalBytes = Math.max(1, capTiers.reduce((a, t) => a + cap.bytes[t.key], 0));
  const capBar = $("cap-stack-bar");
  capBar.innerHTML = capTiers
    .filter((t) => cap.bytes[t.key] > 0)
    .map((t) => `<span style="width:${((cap.bytes[t.key] / sumPhysicalBytes) * 100).toFixed(1)}%;background:${t.color}"></span>`)
    .join("");

  $("tier-cap-rows").innerHTML = capTiers
    .map((t) => {
      const capTok = cap.tokens[t.key];
      const usedTok = snap.usedTokens[t.key];
      const pct = Math.round(snap.fill[t.key] * 100);
      const off = cap.bytes[t.key] <= 0;
      return `<div class="tier-row" style="${off ? "opacity:0.45" : ""}">
        <span class="tier-name"><i style="background:${t.color}"></i>${t.label}</span>
        <div class="tier-meter"><b style="width:${pct}%;background:${t.color}"></b></div>
        <span class="tier-nums">${off ? "Off" : `${formatTokens(usedTok)} / ${formatTokens(capTok)}`}</span>
      </div>`;
    })
    .join("");

  // KPI 2: Average Cache Read Time & Hits
  $("kpi-read-ms").textContent = snap.avgCacheReadMs != null ? formatMs(snap.avgCacheReadMs) : "—";
  $("kpi-eff-ms").textContent = snap.avgEffectivePrefixMs != null ? formatMs(snap.avgEffectivePrefixMs) : "—";
  $("kpi-hit-rate").textContent = snap.hitRate != null ? `${(snap.hitRate * 100).toFixed(1)}% hit` : "Warming…";

  const hitKeys = ["gpu", "peer-nvl", "ram", "peer", "nvme", "shared", "miss", "cold"];
  $("hit-stack-bar").innerHTML = hitKeys
    .filter((k) => snap.tokenShare[k] > 0.001)
    .map((k) => `<span style="width:${(snap.tokenShare[k] * 100).toFixed(1)}%;background:${TIER_META[k].color}"></span>`)
    .join("");

  const activeHitRows = hitKeys.filter(
    (k) =>
      snap.tokenShare[k] > 0.0005 ||
      k === "gpu" ||
      (k === "ram" && cap.bytes.ram > 0) ||
      (k === "nvme" && cap.bytes.nvme > 0) ||
      (k === "shared" && cap.bytes.shared > 0) ||
      (k === "peer-nvl" && cap.nvlinkActive) ||
      (k === "peer" && state.topology.nodes.length > 1 && !cap.nvlinkActive),
  );

  $("tier-hit-rows").innerHTML = activeHitRows
    .map((k) => {
      const m = TIER_META[k];
      const pctStr = snap.requestsTotal > 0 ? `${(snap.tokenShare[k] * 100).toFixed(1)}%` : "—";
      const msStr = k === "cold" ? "new" : snap.tierAvgMs[k] != null ? formatMs(snap.tierAvgMs[k]) : "—";
      return `<div class="tier-hit-row">
        <span class="tier-name"><i style="background:${m.color}"></i>${m.label}</span>
        <span class="pct">${pctStr}</span>
        <span class="ms">${msStr}</span>
      </div>`;
    })
    .join("");

  const evictStrip = $("evict-strip");
  if (snap.evictedTokens > 0) {
    evictStrip.hidden = false;
    $("evict-summary").textContent = `Evicted: ${formatTokens(snap.evictedTokens)} tok (${formatTokens(snap.evictionRateTokPerS)} tok/s)`;
  } else {
    evictStrip.hidden = true;
  }

  // GPU load > 100% means requests arrive faster than prefill + decode can be served: the queue keeps growing.
  // A backlog of 30 s+ also counts, since it builds up before the 5-minute load average catches up
  // (bursts of misses in the presets peak around 15 s).
  const gpuStrip = $("gpu-strip");
  const backlogS = Math.max(0, snap.gpuBacklogS ?? 0);
  const overloaded = (snap.gpuLoad != null && snap.gpuLoad > 1) || backlogS > 30;
  gpuStrip.classList.toggle("is-overloaded", overloaded);
  $("gpu-summary").textContent =
    snap.gpuLoad == null
      ? `GPU load — · backlog ${formatMs(backlogS * 1000)}`
      : `GPU load ${Math.round(snap.gpuLoad * 100)}% (5m) · backlog ${formatMs(backlogS * 1000)}${overloaded ? " · overloaded" : ""}`;

  renderer.updateLiveState(snap, state.topology, state.workload);
  updateStudyDrawer(snap);
}

function syncAllUI() {
  syncModelHeader();
  syncScenarioPills();
  syncPaletteActiveFabric();
  syncWorkloadControls();
  syncTransport();
  renderScene();
  renderInspector();
  updateMetricsUI();
}

// ---- Main 60 FPS Simulation & Animation Loop ----
let lastFrameTime = performance.now();
let lastMetricsPaint = 0;

function frame(nowMs) {
  const dtReal = Math.min(0.05, Math.max(0, (nowMs - lastFrameTime) / 1000));
  lastFrameTime = nowMs;

  if (state.playing && sim.capacity.fits) {
    sim.advanceBy(dtReal * state.speed);
    renderer.spawnEvents(sim.drainVisualEvents());
  }

  renderer.tickAnimations(dtReal);

  // Update DOM metrics & 3D gauges cleanly at ~12 Hz only while actively simulating
  // (avoids overwriting Study Drawer DOM while paused so users can select/copy text)
  if (state.playing && sim.capacity.fits && nowMs - lastMetricsPaint >= 80) {
    lastMetricsPaint = nowMs;
    updateMetricsUI();
  }

  requestAnimationFrame(frame);
}

// ---- Boot ----
buildPalette();
initTopBar();
initWorkloadControls();
syncAllUI();
renderer.fitToView();
window.addEventListener("resize", () => {
  if (!renderer.userMovedCamera) renderer.fitToView();
});
requestAnimationFrame(frame);
