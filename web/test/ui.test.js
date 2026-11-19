import assert from "node:assert/strict";
import { test } from "node:test";

import { FABRICS, GPUS, NVME_TIERS, SCENARIOS, SHARED_TIERS } from "../js/catalog.js";
import { KVClusterSim } from "../js/engine.js";
import { isoIconSvg, IsoRenderer, project } from "../js/iso-renderer.js";

// Lightweight DOM/SVG shim so IsoRenderer runs end-to-end under Node without a browser.
class FakeEl {
  constructor(tag) {
    this.tag = tag;
    this.attrs = new Map();
    this.children = [];
    this.style = {};
    this.listeners = new Map();
    this.classList = {
      _set: new Set(),
      add: (c) => this.classList._set.add(c),
      remove: (c) => this.classList._set.delete(c),
      contains: (c) => this.classList._set.has(c),
    };
    this._text = "";
  }
  setAttribute(k, v) {
    this.attrs.set(k, String(v));
  }
  getAttribute(k) {
    return this.attrs.get(k) ?? null;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
      if (typeof n === "string") this._text += n;
      else this.children.push(n);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    this._removed = true;
  }
  addEventListener(type, fn) {
    this.listeners.set(type, fn);
  }
  get textContent() {
    return this._text;
  }
  set textContent(v) {
    this._text = String(v);
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 960, height: 760 };
  }
  walk(fn) {
    fn(this);
    for (const c of this.children) if (c instanceof FakeEl) c.walk(fn);
  }
}

function installFakeDom() {
  const prevDoc = globalThis.document;
  globalThis.document = {
    createElementNS: (_ns, tag) => new FakeEl(tag),
    createElement: (tag) => new FakeEl(tag),
    createTextNode: (t) => String(t),
  };
  return () => {
    globalThis.document = prevDoc;
  };
}

test("isoIconSvg generates valid crisp SVG markup for every hardware palette category", () => {
  for (const kind of ["node", "gpu", "ram", "nvme", "shared", "fabric"]) {
    const svg = isoIconSvg(kind, "#2563eb");
    assert.ok(svg.startsWith("<svg ") && svg.endsWith("</svg>"), `valid svg for ${kind}`);
    assert.ok(!svg.includes("NaN") && !svg.includes("undefined"), `no NaN/undefined in ${kind} icon`);
  }
});

test("IsoRenderer renders all guided study scenarios and 1..6 nodes with finite geometry, no NaNs, and live animations", () => {
  const restore = installFakeDom();
  try {
    for (const sc of SCENARIOS) {
      const svg = new FakeEl("svg");
      const renderer = new IsoRenderer(svg);
      const sim = new KVClusterSim({
        topology: sc.topology,
        modelId: sc.modelId,
        precision: sc.precision,
        workload: sc.workload,
        seed: 42,
      });

      renderer.renderTopology(sc.topology, sim.capacity, { workload: sc.workload });
      renderer.fitToView();

      // Verify finite scene bounds and valid transform
      assert.ok(Number.isFinite(renderer.sceneBounds.minX));
      assert.ok(Number.isFinite(renderer.sceneBounds.maxX));
      assert.ok(renderer.sceneBounds.maxX > renderer.sceneBounds.minX);
      assert.ok(renderer.scale >= 0.48 && renderer.scale <= 1.28);

      // Walk every SVG element to confirm zero NaN or undefined coordinates
      let elementCount = 0;
      svg.walk((el) => {
        elementCount++;
        for (const [k, v] of el.attrs.entries()) {
          assert.ok(!v.includes("NaN") && !v.includes("undefined"), `Scenario ${sc.id} ${el.tag}[${k}]="${v}"`);
        }
      });
      assert.ok(elementCount > 40, `Scenario ${sc.id} rendered rich isometric scene (${elementCount} SVG nodes)`);

      // Advance simulation, update live 3D gauges, spawn & tick animated packets
      sim.advanceBy(40);
      renderer.spawnEvents(sim.drainVisualEvents());
      assert.ok(renderer.activePackets.length <= 10, "Visual packet rate limiter caps active sprites cleanly");
      renderer.updateLiveState(sim.getSnapshot(), sc.topology, sc.workload);
      renderer.tickAnimations(0.16);
      renderer.tickAnimations(2.5); // drains completed constant-velocity packets cleanly
      assert.equal(renderer.activePackets.length, 0, "Completed packet animations cleaned up");
    }

    // Verify 1..6 nodes do not collide on screen centers
    for (let count = 1; count <= 6; count++) {
      const svg = new FakeEl("svg");
      const renderer = new IsoRenderer(svg);
      const topology = {
        fabricId: "ib-xdr-800g",
        shared: { tierId: "s3-express", capacityGB: 256 },
        nodes: Array.from({ length: count }, (_, i) => ({
          id: `n-${i + 1}`,
          gpuId: "h200",
          gpuCount: i % 2 === 0 ? 4 : 8,
          ramGB: 256,
          nvme: { tierId: "nvme-gen5", capacityGB: 256 },
        })),
      };
      const sim = new KVClusterSim({ topology, modelId: "qwen3-32b", precision: "bf16" });
      renderer.renderTopology(topology, sim.capacity, {});
      renderer.fitToView();

      const centers = renderer.anchors.nodes.map((a) => a.center);
      for (let i = 0; i < centers.length; i++) {
        for (let j = i + 1; j < centers.length; j++) {
          const dist = Math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]);
          assert.ok(dist >= 150, `Nodes ${i} and ${j} in ${count}-node layout are well separated (${dist.toFixed(1)}px)`);
        }
        // Also ensure zero node overlaps Chat, Fabric, Shared, or Eviction anchors
        for (const [name, pt] of [
          ["chat", renderer.anchors.chat],
          ["fabric", renderer.anchors.fabric],
          ["shared", renderer.anchors.shared],
          ["evict", renderer.anchors.evict],
        ]) {
          const d = Math.hypot(centers[i][0] - pt[0], centers[i][1] - pt[1]);
          assert.ok(d >= 160, `Node ${i} cleared from ${name} (${d.toFixed(1)}px)`);
        }
      }
      const shEvDist = Math.hypot(
        renderer.anchors.shared[0] - renderer.anchors.evict[0],
        renderer.anchors.shared[1] - renderer.anchors.evict[1],
      );
      assert.ok(shEvDist >= 130, `Shared storage cleared from Eviction tile (${shEvDist.toFixed(1)}px)`);
    }

    // Verify odd-node PP=2 (3 nodes, DeepSeek-V3) renders pipeline enclosure + standby node cleanly
    const ppSvg = new FakeEl("svg");
    const ppRenderer = new IsoRenderer(ppSvg);
    const ppTopo = {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: Array.from({ length: 3 }, (_, i) => ({ id: `n-${i + 1}`, gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null })),
    };
    const ppSim = new KVClusterSim({ topology: ppTopo, modelId: "deepseek-v3", precision: "fp8" });
    ppRenderer.renderTopology(ppTopo, ppSim.capacity, {});
    ppSim.fastForward(60);
    ppRenderer.updateLiveState(ppSim.getSnapshot(), ppTopo, ppSim.workload);
    assert.match(ppRenderer.labels.nodes[2].textContent, /Idle.*\+1 node for PP2/);
    assert.ok(ppSim.getSnapshot().nodes[2].gpu.usedBytes === 0, "Standby Node 3 stays idle with 0 cached bytes");

    // Verify 6-node PP=3 (DeepSeek-V3 on 6x 2x H200) has 2 completely disjoint pipeline enclosures (0 px overlap)
    const pp3Svg = new FakeEl("svg");
    const pp3Renderer = new IsoRenderer(pp3Svg);
    const pp3Topo = {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: Array.from({ length: 6 }, (_, i) => ({ id: `n-${i + 1}`, gpuId: "h200", gpuCount: 2, ramGB: 256, nvme: null })),
    };
    const pp3Sim = new KVClusterSim({ topology: pp3Topo, modelId: "deepseek-v3", precision: "fp8" });
    assert.equal(pp3Sim.capacity.pp, 3);
    assert.equal(pp3Sim.capacity.totalReplicas, 2);
    pp3Renderer.renderTopology(pp3Topo, pp3Sim.capacity, {});
    assert.equal(pp3Renderer.pipelineEnclosures.length, 2);
    const [e0, e1] = pp3Renderer.pipelineEnclosures;
    const overlapX = Math.max(0, Math.min(e0.maxX, e1.maxX) - Math.max(e0.minX, e1.minX));
    const overlapY = Math.max(0, Math.min(e0.maxY, e1.maxY) - Math.max(e0.minY, e1.minY));
    assert.equal(overlapX * overlapY, 0, `6-node PP=3 enclosures must not overlap (overlapX=${overlapX}, overlapY=${overlapY})`);

    // Verify 3-node Add-Node ghost clears all existing nodes AND does not cause a mid-drag camera jump
    const dragSvg = new FakeEl("svg");
    const dragRenderer = new IsoRenderer(dragSvg);
    dragRenderer.renderTopology(ppTopo, ppSim.capacity, {});
    const camBefore = { scale: dragRenderer.scale, panX: dragRenderer.panX, panY: dragRenderer.panY };
    dragRenderer.renderTopology(ppTopo, ppSim.capacity, { draggingKind: "node" });
    assert.deepEqual(
      { scale: dragRenderer.scale, panX: dragRenderer.panX, panY: dragRenderer.panY },
      camBefore,
      "Dragging Add-Node ghost must not jump the camera",
    );
    assert.ok(dragRenderer.anchors.addNode != null);
    for (let i = 0; i < dragRenderer.anchors.nodes.length; i++) {
      const nc = dragRenderer.anchors.nodes[i].center;
      const d = Math.hypot(dragRenderer.anchors.addNode[0] - nc[0], dragRenderer.anchors.addNode[1] - nc[1]);
      assert.ok(d >= 150, `3-node Add-Node ghost clears Node ${i + 1} (${d.toFixed(1)}px)`);
    }

    // Verify 0-node empty cluster renders cleanly with zero NaN/Infinity coordinates
    const emptySvg = new FakeEl("svg");
    const emptyRenderer = new IsoRenderer(emptySvg);
    const emptyTopo = { fabricId: "eth-100g", shared: null, nodes: [] };
    const emptySim = new KVClusterSim({ topology: emptyTopo, modelId: "qwen3-32b", precision: "bf16" });
    emptyRenderer.renderTopology(emptyTopo, emptySim.capacity, {});
    emptyRenderer.fitToView();
    emptySvg.walk((el) => {
      for (const [k, v] of el.attrs.entries()) {
        assert.ok(!v.includes("NaN") && !v.includes("Infinity") && !v.includes("undefined"), `0-node ${el.tag}[${k}]="${v}"`);
      }
    });

    // Verify 6-node PP=5 keeps Standby Node 6 strictly outside the PP=5 enclosure
    const pp5Svg = new FakeEl("svg");
    const pp5Renderer = new IsoRenderer(pp5Svg);
    const pp5Topo = {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: Array.from({ length: 6 }, (_, i) => ({ id: `n-${i + 1}`, gpuId: "h100", gpuCount: 2, ramGB: 256, nvme: null })),
    };
    const pp5Sim = new KVClusterSim({ topology: pp5Topo, modelId: "deepseek-v3", precision: "fp8" });
    assert.equal(pp5Sim.capacity.pp, 5);
    pp5Renderer.renderTopology(pp5Topo, pp5Sim.capacity, {});
    const [sbX, sbY] = pp5Renderer.anchors.nodes[pp5Sim.capacity.standbyNodeIndices[0]].center;
    const enc5 = pp5Renderer.pipelineEnclosures[0];
    assert.ok(
      sbX < enc5.minX || sbX > enc5.maxX || sbY < enc5.minY || sbY > enc5.maxY,
      "6-node PP=5 standby node must lie outside the active pipeline enclosure",
    );

    // Verify 10-node cluster (>72 GPUs on NVLink 72) renders with zero collisions and rejects an 11th node in hitTestDrop
    const tenSvg = new FakeEl("svg");
    const tenRenderer = new IsoRenderer(tenSvg);
    const tenTopo = {
      fabricId: "nvl72-5",
      shared: null,
      nodes: Array.from({ length: 10 }, (_, i) => ({ id: `n-${i + 1}`, gpuId: "gb200", gpuCount: 8, ramGB: 512, nvme: null })),
    };
    const tenSim = new KVClusterSim({ topology: tenTopo, modelId: "qwen3-32b", precision: "bf16" });
    assert.equal(tenSim.capacity.nvlinkExceeded, true);
    tenRenderer.renderTopology(tenTopo, tenSim.capacity, {});
    tenRenderer.updateLiveState(tenSim.getSnapshot(), tenTopo, tenSim.workload);
    assert.match(tenRenderer.labels.fabricUtil.textContent, /Scale-out IB/i);
    assert.equal(tenRenderer.hitTestDrop(480, 380, { kind: "node" }), null);

    // Verify heterogeneous standby nodes display valid HBM shortfall text (never "add 0" or "add -1")
    const hetSvg = new FakeEl("svg");
    const hetRenderer = new IsoRenderer(hetSvg);
    const hetTopo = {
      fabricId: "ib-xdr-800g",
      shared: null,
      nodes: [
        { id: "n1", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
        { id: "n2", gpuId: "h100", gpuCount: 1, ramGB: 128, nvme: null },
        { id: "n3", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
        { id: "n4", gpuId: "h200", gpuCount: 4, ramGB: 512, nvme: null },
      ],
    };
    const hetSim = new KVClusterSim({ topology: hetTopo, modelId: "deepseek-v3", precision: "fp8" });
    hetRenderer.renderTopology(hetTopo, hetSim.capacity, {});
    hetRenderer.updateLiveState(hetSim.getSnapshot(), hetTopo, hetSim.workload);
    assert.match(hetRenderer.labels.nodes[0].textContent, /needs \+.*HBM/i);
    assert.doesNotMatch(hetRenderer.labels.nodes[0].textContent, /\+[0-]/);
  } finally {
    restore();
  }
});

test("IsoRenderer hitTestDrop snaps GPU, RAM, NVMe, Fabric, Shared, and Add-Node accurately", () => {
  const restore = installFakeDom();
  try {
    const svg = new FakeEl("svg");
    const renderer = new IsoRenderer(svg);
    const sc = SCENARIOS[2]; // 2-node scenario
    const sim = new KVClusterSim({ topology: sc.topology, modelId: sc.modelId, precision: sc.precision });
    renderer.renderTopology(sc.topology, sim.capacity, {});
    renderer.fitToView();

    const n0Client = renderer.worldToClient(...renderer.anchors.nodes[0].center);
    const n1Client = renderer.worldToClient(...renderer.anchors.nodes[1].center);

    const gpuHit = renderer.hitTestDrop(n0Client.x, n0Client.y, { kind: "gpu", gpuId: "b200" });
    assert.deepEqual(gpuHit.target, { kind: "node", nodeIdx: 0, subKind: "gpu" });

    const ramHit = renderer.hitTestDrop(n1Client.x, n1Client.y, { kind: "ram", ramGB: 256 });
    assert.deepEqual(ramHit.target, { kind: "node", nodeIdx: 1, subKind: "ram" });

    const nvmeHit = renderer.hitTestDrop(n0Client.x, n0Client.y, { kind: "nvme", tierId: "nvme-gen5" });
    assert.deepEqual(nvmeHit.target, { kind: "node", nodeIdx: 0, subKind: "nvme" });

    const fabHit = renderer.hitTestDrop(480, 380, { kind: "fabric", fabricId: "nvl72-5" });
    assert.deepEqual(fabHit.target, { kind: "fabric" });

    const sharedHit = renderer.hitTestDrop(480, 380, { kind: "shared", tierId: "s3-express" });
    assert.deepEqual(sharedHit.target, { kind: "shared" });

    const nodeHit = renderer.hitTestDrop(480, 380, { kind: "node" });
    assert.deepEqual(nodeHit.target, { kind: "add-node" });

    // Sanity check isometric projection monotonicity
    const [x0, y0] = project(0, 0, 0);
    const [xR, yR] = project(1, -1, 0);
    const [xUp, yUp] = project(0, 0, 1);
    assert.ok(xR > x0 && yR === y0);
    assert.ok(xUp === x0 && yUp < y0);
    assert.ok(Object.keys(GPUS).length >= 6 && Object.keys(FABRICS).length >= 6 && Object.keys(NVME_TIERS).length >= 3 && Object.keys(SHARED_TIERS).length >= 3);
  } finally {
    restore();
  }
});
