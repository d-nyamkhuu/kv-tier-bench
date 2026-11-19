// Crisp light-architectural isometric SVG renderer & live packet animation layer.
// Zero external dependencies. Structural geometry rebuilds only on topology/selection changes;
// live fill gauges and animated KV packets update smoothly in place at 60 fps.

import { FABRICS, GPUS, MAX_STUDIO_NODES, NVME_TIERS, SCALE_OUT_FALLBACK_BW_GBS, SHARED_TIERS, TIER_META } from "./catalog.js";
import { formatBytes, formatMs, formatTokens } from "./physics.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const UX = 24;
const UY = 12;
const UZ = 22;

function svgEl(tag, attrs = {}, children = []) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  for (const c of children) {
    if (c != null) el.append(c);
  }
  return el;
}

function pts(arr) {
  return arr.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
}

/**
 * 2:1 dimetric isometric projection (u, v on ground plane, z upward).
 */
export function project(u, v, z = 0) {
  return [(u - v) * UX, (u + v) * UY - z * UZ];
}

/**
 * Draws a shaded 3D isometric box from (u, v, z) with size (du, dv, dz).
 */
function isoBox(u, v, z, du, dv, dz, { top, left, right, stroke = "#475569", strokeWidth = 0.9, opacity = 1, cls = "", id = null } = {}) {
  const p000 = project(u, v, z);
  const p100 = project(u + du, v, z);
  const p110 = project(u + du, v + dv, z);
  const p010 = project(u, v + dv, z);
  const p001 = project(u, v, z + dz);
  const p101 = project(u + du, v, z + dz);
  const p111 = project(u + du, v + dv, z + dz);
  const p011 = project(u, v + dv, z + dz);

  const g = svgEl("g", { class: cls || undefined, id: id || undefined, opacity: opacity < 1 ? opacity : undefined });
  // Left visible face (v + dv side: p010 -> p110 -> p111 -> p011)
  g.append(svgEl("polygon", {
    points: pts([p010, p110, p111, p011]),
    fill: left,
    stroke,
    "stroke-width": strokeWidth,
    "stroke-linejoin": "round",
  }));
  // Right visible face (u + du side: p100 -> p110 -> p111 -> p101)
  g.append(svgEl("polygon", {
    points: pts([p100, p110, p111, p101]),
    fill: right,
    stroke,
    "stroke-width": strokeWidth,
    "stroke-linejoin": "round",
  }));
  // Top face
  g.append(svgEl("polygon", {
    points: pts([p001, p101, p111, p011]),
    fill: top,
    stroke,
    "stroke-width": strokeWidth,
    "stroke-linejoin": "round",
  }));
  // Subtle top-front specular edge highlight
  g.append(svgEl("polyline", {
    points: pts([p011, p111, p101]),
    fill: "none",
    stroke: "rgba(255,255,255,0.55)",
    "stroke-width": Math.max(0.6, strokeWidth * 0.8),
    "stroke-linecap": "round",
  }));
  return g;
}

/**
 * Draws a flat isometric footprint diamond (for shadows, drop zones, floor plates).
 */
function isoQuad(u, v, z, du, dv, attrs = {}) {
  const p00 = project(u, v, z);
  const p10 = project(u + du, v, z);
  const p11 = project(u + du, v + dv, z);
  const p01 = project(u, v + dv, z);
  return svgEl("polygon", { points: pts([p00, p10, p11, p01]), ...attrs });
}

/**
 * Draws a shaded 3D isometric cylinder (used for Shared Object Storage / S3 bucket).
 */
function isoCylinder(cu, cv, z, r, h, { top, sideLeft, sideRight, stroke = "#3730a3" } = {}) {
  const [cx, cyBot] = project(cu, cv, z);
  const [, cyTop] = project(cu, cv, z + h);
  const rx = r * UX * 1.15;
  const ry = r * UY * 1.15;

  const g = svgEl("g");
  // Cylinder body split into left/right subtle gradient via path
  const bodyPath = `M ${(cx - rx).toFixed(1)} ${cyTop.toFixed(1)} L ${(cx - rx).toFixed(1)} ${cyBot.toFixed(1)} A ${rx.toFixed(1)} ${ry.toFixed(1)} 0 0 0 ${(cx + rx).toFixed(1)} ${cyBot.toFixed(1)} L ${(cx + rx).toFixed(1)} ${cyTop.toFixed(1)} Z`;
  g.append(svgEl("path", { d: bodyPath, fill: sideLeft, stroke, "stroke-width": 1, "stroke-linejoin": "round" }));

  // Right-half darker shading overlay
  const shadePath = `M ${cx.toFixed(1)} ${(cyTop + ry).toFixed(1)} L ${cx.toFixed(1)} ${(cyBot + ry).toFixed(1)} A ${rx.toFixed(1)} ${ry.toFixed(1)} 0 0 0 ${(cx + rx).toFixed(1)} ${cyBot.toFixed(1)} L ${(cx + rx).toFixed(1)} ${cyTop.toFixed(1)} A ${rx.toFixed(1)} ${ry.toFixed(1)} 0 0 1 ${cx.toFixed(1)} ${(cyTop + ry).toFixed(1)} Z`;
  g.append(svgEl("path", { d: shadePath, fill: sideRight, opacity: 0.45 }));

  // Top ellipse
  g.append(svgEl("ellipse", {
    cx: cx.toFixed(1),
    cy: cyTop.toFixed(1),
    rx: rx.toFixed(1),
    ry: ry.toFixed(1),
    fill: top,
    stroke,
    "stroke-width": 1,
  }));
  return g;
}

/**
 * Builds a live updatable 3D glass prism gauge.
 * Returns { group, update(fillFraction) } so live frames update polygon points in O(1).
 */
function createIsoGauge(u, v, zBase, du, dv, maxDz, palette) {
  const g = svgEl("g", { class: "iso-gauge" });

  // Outer translucent shell
  const shell = isoBox(u, v, zBase, du, dv, maxDz, {
    top: palette.shellTop,
    left: palette.shellLeft,
    right: palette.shellRight,
    stroke: palette.shellStroke,
    strokeWidth: 0.85,
  });
  g.append(shell);

  // Dynamic liquid fill faces (updated in-place)
  const fillLeft = svgEl("polygon", { fill: palette.left, stroke: palette.stroke, "stroke-width": 0.65, "stroke-linejoin": "round" });
  const fillRight = svgEl("polygon", { fill: palette.right, stroke: palette.stroke, "stroke-width": 0.65, "stroke-linejoin": "round" });
  const fillTop = svgEl("polygon", { fill: palette.top, stroke: palette.stroke, "stroke-width": 0.65, "stroke-linejoin": "round" });
  const fillGroup = svgEl("g", { class: "iso-gauge-fill" }, [fillLeft, fillRight, fillTop]);
  g.append(fillGroup);

  // Front glass highlight ribs on top of liquid
  const p001 = project(u, v, zBase + maxDz);
  const p101 = project(u + du, v, zBase + maxDz);
  const p111 = project(u + du, v + dv, zBase + maxDz);
  const p011 = project(u, v + dv, zBase + maxDz);
  const p110 = project(u + du, v + dv, zBase);
  g.append(svgEl("polyline", {
    points: pts([p001, p011, p111, p101, p001]),
    fill: "none",
    stroke: palette.shellStroke,
    "stroke-width": 0.75,
    opacity: 0.7,
  }));
  g.append(svgEl("line", {
    x1: p110[0].toFixed(1),
    y1: p110[1].toFixed(1),
    x2: p111[0].toFixed(1),
    y2: p111[1].toFixed(1),
    stroke: "rgba(255,255,255,0.65)",
    "stroke-width": 0.9,
  }));

  const inset = 0.04;
  const fu = u + inset;
  const fv = v + inset;
  const fdu = Math.max(0.1, du - inset * 2);
  const fdv = Math.max(0.1, dv - inset * 2);

  const update = (fraction) => {
    const f = Math.max(0, Math.min(1, fraction || 0));
    if (f <= 0.004) {
      fillGroup.style.display = "none";
      return;
    }
    fillGroup.style.display = "";
    const dz = Math.max(0.08, maxDz * f);
    const b00 = project(fu, fv, zBase + 0.02);
    const b10 = project(fu + fdu, fv, zBase + 0.02);
    const b11 = project(fu + fdu, fv + fdv, zBase + 0.02);
    const b01 = project(fu, fv + fdv, zBase + 0.02);
    const t00 = project(fu, fv, zBase + 0.02 + dz);
    const t10 = project(fu + fdu, fv, zBase + 0.02 + dz);
    const t11 = project(fu + fdu, fv + fdv, zBase + 0.02 + dz);
    const t01 = project(fu, fv + fdv, zBase + 0.02 + dz);
    fillLeft.setAttribute("points", pts([b01, b11, t11, t01]));
    fillRight.setAttribute("points", pts([b10, b11, t11, t10]));
    fillTop.setAttribute("points", pts([t00, t10, t11, t01]));
  };

  update(0);
  return { group: g, update };
}

/**
 * Generates mini isometric SVG icons for the Left Hardware Palette & Drag Ghost.
 */
export function isoIconSvg(kind, accent = "#2563eb") {
  if (kind === "node") {
    return `<svg viewBox="0 0 44 36" aria-hidden="true">
      <polygon points="22,6 40,15 22,24 4,15" fill="#f8fafc" stroke="#475569" stroke-width="1.3"/>
      <polygon points="4,15 22,24 22,30 4,21" fill="#e2e8f0" stroke="#475569" stroke-width="1.3"/>
      <polygon points="40,15 22,24 22,30 40,21" fill="#cbd5e1" stroke="#475569" stroke-width="1.3"/>
      <polygon points="16,11 23,14.5 16,18 9,14.5" fill="#60a5fa" stroke="#1d4ed8" stroke-width="1"/>
      <polygon points="28,12 34,15 28,18 22,15" fill="#5eead4" stroke="#0f766e" stroke-width="1"/>
    </svg>`;
  }
  if (kind === "gpu") {
    return `<svg viewBox="0 0 44 36" aria-hidden="true">
      <polygon points="22,5 37,12.5 22,20 7,12.5" fill="${accent}" opacity="0.25" stroke="${accent}" stroke-width="1.2"/>
      <polygon points="7,12.5 22,20 22,31 7,23.5" fill="${accent}" opacity="0.82" stroke="#1e3a8a" stroke-width="1.2"/>
      <polygon points="37,12.5 22,20 22,31 37,23.5" fill="${accent}" stroke="#1e3a8a" stroke-width="1.2"/>
      <polygon points="22,5 37,12.5 22,20 7,12.5" fill="#93c5fd" stroke="#1e3a8a" stroke-width="1.2"/>
    </svg>`;
  }
  if (kind === "ram") {
    return `<svg viewBox="0 0 44 36" aria-hidden="true">
      <polygon points="15,8 23,12 23,29 15,25" fill="#14b8a6" stroke="#0f766e" stroke-width="1.1"/>
      <polygon points="23,12 27,10 27,27 23,29" fill="#0d9488" stroke="#0f766e" stroke-width="1.1"/>
      <polygon points="15,8 19,6 27,10 23,12" fill="#5eead4" stroke="#0f766e" stroke-width="1.1"/>
      <polygon points="24,11 32,15 32,31 24,27" fill="#14b8a6" stroke="#0f766e" stroke-width="1.1"/>
      <polygon points="32,15 36,13 36,29 32,31" fill="#0f766e" stroke="#0f766e" stroke-width="1.1"/>
      <polygon points="24,11 28,9 36,13 32,15" fill="#99f6e4" stroke="#0f766e" stroke-width="1.1"/>
    </svg>`;
  }
  if (kind === "nvme") {
    return `<svg viewBox="0 0 44 36" aria-hidden="true">
      <polygon points="22,10 38,18 22,26 6,18" fill="#fcd34d" stroke="#b45309" stroke-width="1.2"/>
      <polygon points="6,18 22,26 22,31 6,23" fill="#f59e0b" stroke="#b45309" stroke-width="1.2"/>
      <polygon points="38,18 22,26 22,31 38,23" fill="#d97706" stroke="#b45309" stroke-width="1.2"/>
    </svg>`;
  }
  if (kind === "shared") {
    return `<svg viewBox="0 0 44 36" aria-hidden="true">
      <path d="M10,12 L10,26 A12,6 0 0 0 34,26 L34,12 Z" fill="#6366f1" stroke="#3730a3" stroke-width="1.2"/>
      <ellipse cx="22" cy="12" rx="12" ry="6" fill="#a5b4fc" stroke="#3730a3" stroke-width="1.2"/>
      <path d="M10,19 A12,6 0 0 0 34,19" fill="none" stroke="#c7d2fe" stroke-width="1"/>
    </svg>`;
  }
  // fabric
  return `<svg viewBox="0 0 44 36" aria-hidden="true">
    <polygon points="22,8 39,16.5 22,25 5,16.5" fill="${accent}" opacity="0.22" stroke="${accent}" stroke-width="1.3"/>
    <polygon points="5,16.5 22,25 22,30 5,21.5" fill="${accent}" opacity="0.72" stroke="#1e293b" stroke-width="1.1"/>
    <polygon points="39,16.5 22,25 22,30 39,21.5" fill="${accent}" stroke="#1e293b" stroke-width="1.1"/>
    <circle cx="15" cy="24" r="1.4" fill="#fff"/><circle cx="19" cy="26" r="1.4" fill="#fff"/>
  </svg>`;
}

const GAUGE_PALETTES = {
  gpu: {
    top: "#60a5fa",
    left: "#3b82f6",
    right: "#1d4ed8",
    stroke: "#1e40af",
    shellTop: "rgba(219, 234, 254, 0.55)",
    shellLeft: "rgba(191, 219, 254, 0.35)",
    shellRight: "rgba(147, 197, 253, 0.35)",
    shellStroke: "#60a5fa",
  },
  ram: {
    top: "#5eead4",
    left: "#14b8a6",
    right: "#0f766e",
    stroke: "#115e59",
    shellTop: "rgba(204, 251, 241, 0.55)",
    shellLeft: "rgba(153, 246, 228, 0.3)",
    shellRight: "rgba(94, 234, 212, 0.3)",
    shellStroke: "#2dd4bf",
  },
  nvme: {
    top: "#fde68a",
    left: "#f59e0b",
    right: "#b45309",
    stroke: "#92400e",
    shellTop: "rgba(254, 243, 199, 0.55)",
    shellLeft: "rgba(253, 230, 138, 0.35)",
    shellRight: "rgba(252, 211, 77, 0.35)",
    shellStroke: "#f59e0b",
  },
  shared: {
    top: "#a5b4fc",
    left: "#6366f1",
    right: "#4338ca",
    stroke: "#3730a3",
    shellTop: "rgba(224, 231, 255, 0.55)",
    shellLeft: "rgba(199, 210, 254, 0.35)",
    shellRight: "rgba(165, 180, 252, 0.35)",
    shellStroke: "#818cf8",
  },
};

export class IsoRenderer {
  constructor(svgElement, { onSelect } = {}) {
    this.svg = svgElement;
    this.onSelect = onSelect ?? (() => {});

    // View transform (pan & zoom)
    this.scale = 1;
    this.panX = 0;
    this.panY = 0;
    this.userMovedCamera = false;

    // Layers
    this.defs = svgEl("defs");
    this.gridLayer = svgEl("g", { class: "iso-grid-layer" });
    this.worldGroup = svgEl("g", { class: "iso-world" });
    this.floorLayer = svgEl("g", { class: "iso-floor-layer" });
    this.cableLayer = svgEl("g", { class: "iso-cable-layer" });
    this.objectLayer = svgEl("g", { class: "iso-object-layer" });
    this.overlayLayer = svgEl("g", { class: "iso-overlay-layer" });
    this.fxLayer = svgEl("g", { class: "iso-fx-layer" });

    this.worldGroup.append(this.floorLayer, this.cableLayer, this.objectLayer, this.overlayLayer, this.fxLayer);
    this.svg.append(this.defs, this.gridLayer, this.worldGroup);

    this.#buildGridPattern();
    this.#bindPanZoom();

    // Runtime lookup tables updated by renderTopology
    this.gauges = { nodes: [], shared: null };
    this.labels = { nodes: [], fabricUtil: null, sharedFill: null, evictCount: null, chatBadge: null };
    this.anchors = { chat: [0, 0], nodes: [], fabric: [0, 0], shared: [0, 0], evict: [0, 0] };
    this.hitZones = []; // [{ kind, nodeIdx?, rectWorld: { u, v, du, dv, z } }]
    this.activePackets = [];
    this.animClock = 0;
    this.lastSpawnAt = { hit: -1, miss: -1, arrive: -1, spill: -1, evict: -1 };
    this.evictFlash = 0;
    this.lastTopologyKey = "";
  }

  #buildGridPattern() {
    // Crisp isometric dot & diamond pattern
    const pat = svgEl("pattern", {
      id: "iso-grid-pat",
      width: UX * 2,
      height: UY * 2,
      patternUnits: "userSpaceOnUse",
    });
    pat.append(svgEl("path", {
      d: `M 0 ${UY} L ${UX} 0 L ${UX * 2} ${UY} L ${UX} ${UY * 2} Z`,
      fill: "none",
      stroke: "#e2e8f0",
      "stroke-width": 0.75,
    }));
    pat.append(svgEl("circle", { cx: UX, cy: 0, r: 1, fill: "#cbd5e1" }));
    pat.append(svgEl("circle", { cx: UX, cy: UY * 2, r: 1, fill: "#cbd5e1" }));
    this.defs.append(pat);

    this.gridRect = svgEl("rect", {
      x: -5000,
      y: -5000,
      width: 10000,
      height: 10000,
      fill: "url(#iso-grid-pat)",
      opacity: 0.75,
    });
    this.gridLayer.append(this.gridRect);
  }

  #bindPanZoom() {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origPanX = 0;
    let origPanY = 0;

    this.svg.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (e.target.closest("[data-interactive]")) return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      origPanX = this.panX;
      origPanY = this.panY;
      this.svg.setPointerCapture?.(e.pointerId);
      this.svg.classList.add("panning");
    });

    this.svg.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      this.userMovedCamera = true;
      this.panX = origPanX + (e.clientX - startX);
      this.panY = origPanY + (e.clientY - startY);
      this.#applyCamera();
    });

    const endPan = () => {
      if (!dragging) return;
      dragging = false;
      this.svg.classList.remove("panning");
    };
    this.svg.addEventListener("pointerup", endPan);
    this.svg.addEventListener("pointercancel", endPan);

    this.svg.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.userMovedCamera = true;
        const rect = this.svg.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.1 : 0.91;
        const nextScale = Math.max(0.45, Math.min(2.1, this.scale * factor));
        const ratio = nextScale / this.scale;
        this.panX = mx - (mx - this.panX) * ratio;
        this.panY = my - (my - this.panY) * ratio;
        this.scale = nextScale;
        this.#applyCamera();
      },
      { passive: false },
    );

    // Clicking empty background deselects inspector
    this.svg.addEventListener("click", (e) => {
      if (!e.target.closest("[data-interactive]")) {
        this.onSelect(null);
      }
    });
  }

  zoomBy(factor) {
    this.userMovedCamera = true;
    const rect = this.svg.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const nextScale = Math.max(0.45, Math.min(2.1, this.scale * factor));
    const ratio = nextScale / this.scale;
    this.panX = cx - (cx - this.panX) * ratio;
    this.panY = cy - (cy - this.panY) * ratio;
    this.scale = nextScale;
    this.#applyCamera();
  }

  fitToView() {
    this.userMovedCamera = false;
    const rect = this.svg.getBoundingClientRect();
    if (!(rect.width > 0 && rect.height > 0)) return;
    const b = this.sceneBounds ?? { minX: -260, maxX: 340, minY: -120, maxY: 220 };
    const padX = 56;
    const padY = 58;
    const bw = Math.max(200, b.maxX - b.minX);
    const bh = Math.max(160, b.maxY - b.minY);
    const s = Math.min((rect.width - padX * 2) / bw, (rect.height - padY * 2) / bh, 1.28);
    this.scale = Math.max(0.48, s);
    this.panX = rect.width / 2 - ((b.minX + b.maxX) / 2) * this.scale;
    this.panY = rect.height / 2 - ((b.minY + b.maxY) / 2) * this.scale + 8;
    this.#applyCamera();
  }

  #applyCamera() {
    const t = `translate(${this.panX.toFixed(1)}, ${this.panY.toFixed(1)}) scale(${this.scale.toFixed(3)})`;
    this.worldGroup.setAttribute("transform", t);
    this.gridLayer.setAttribute("transform", t);
  }

  /**
   * Convert client viewport coordinates (e.clientX, e.clientY) to SVG world coordinates.
   */
  clientToWorld(clientX, clientY) {
    const rect = this.svg.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.panX) / this.scale,
      y: (clientY - rect.top - this.panY) / this.scale,
    };
  }

  /**
   * Convert world coordinates (x, y) to client viewport coordinates (for floating inspector popover positioning).
   */
  worldToClient(wx, wy) {
    const rect = this.svg.getBoundingClientRect();
    return {
      x: rect.left + this.panX + wx * this.scale,
      y: rect.top + this.panY + wy * this.scale,
    };
  }

  /**
   * Hit-test a dragged palette item against smart snap zones on the canvas.
   */
  hitTestDrop(clientX, clientY, dragItem) {
    const { x, y } = this.clientToWorld(clientX, clientY);
    const kind = dragItem.kind;

    // Fabric items snap to fabric switch (or anywhere inside canvas!)
    if (kind === "fabric") {
      const fab = this.hitZones.find((z) => z.kind === "fabric");
      if (fab) return { target: { kind: "fabric" }, label: `Switch fabric → ${FABRICS[dragItem.fabricId].shortName}` };
    }

    // Shared storage snaps to shared storage bay
    if (kind === "shared") {
      const sh = this.hitZones.find((z) => z.kind === "shared");
      if (sh) return { target: { kind: "shared" }, label: `Set shared store → ${SHARED_TIERS[dragItem.tierId].shortName}` };
    }

    // Compute Node snaps to next open node slot (up to MAX_STUDIO_NODES in studio canvas)
    if (kind === "node") {
      if (this.anchors.nodes.length >= MAX_STUDIO_NODES) return null;
      return { target: { kind: "add-node" }, label: `+ Add Compute Node` };
    }

    // GPU, RAM, NVMe snap to the closest Compute Node under pointer (or nearest node within generous radius)
    if (kind === "gpu" || kind === "ram" || kind === "nvme") {
      let best = null;
      let bestDist = Infinity;
      for (const z of this.hitZones) {
        if (z.kind !== "node") continue;
        const dx = x - z.cx;
        const dy = y - z.cy;
        const d = Math.hypot(dx, dy);
        if (d < 155 && d < bestDist) {
          bestDist = d;
          best = z;
        }
      }
      if (best) {
        const idx = best.nodeIdx;
        let label = "";
        if (kind === "gpu") label = `Drop on Node ${idx + 1}: +1 ${GPUS[dragItem.gpuId].shortName}`;
        else if (kind === "ram") label = `Drop on Node ${idx + 1}: +${dragItem.ramGB} GB RAM`;
        else if (kind === "nvme") label = `Drop on Node ${idx + 1}: ${NVME_TIERS[dragItem.tierId].shortName}`;
        return { target: { kind: "node", nodeIdx: idx, subKind: kind }, label };
      }
    }

    return null;
  }

  /**
   * Computes deterministic isometric layout coordinates for 0..MAX_STUDIO_NODES compute nodes,
   * chat source, fabric switch, shared store, and eviction drain with guaranteed
   * non-overlapping screen-space clearances across all TP and PP groupings.
   */
  #computeLayout(topology, capacity = null) {
    const n = topology.nodes.length;
    const nodeW = 5.4;
    const nodeD = 3.9;
    const halfNodeW = ((nodeW + nodeD) * UX) / 2; // ~111.6 px

    // Inverse of project(u, v, 0): places the center of a (du x dv) box at screen (cx, cy).
    const boxAtScreen = (cx, cy, du, dv) => {
      const cu = (cx / UX + cy / UY) / 2;
      const cv = (cy / UY - cx / UX) / 2;
      return { u: cu - du / 2, v: cv - dv / 2, du, dv };
    };

    // Enclosures span [-126..+126] in X (252 px) and [-86..+78] in Y (164 px) around node centers,
    // so 276 px horizontal and 176 px vertical pitches guarantee positive gap between PP groups.
    const rowPitchY = 176;
    const colPitchX = 276;

    // Empty cluster (0 nodes): place a crisp drop bay at the origin with valid finite peripheral anchors
    if (n === 0) {
      const emptyBayPos = boxAtScreen(0, 0, nodeW, nodeD);
      const clusterMinX = -halfNodeW;
      const clusterMaxX = halfNodeW;
      const chatPos = boxAtScreen(clusterMinX - 118, 0, 2.2, 2.2);
      const fabricCenterX = clusterMaxX + 138;
      const fabricPos = boxAtScreen(fabricCenterX, 0, 2.5, 3.0);
      const sharedPos = boxAtScreen(fabricCenterX + 188, -64, 2.8, 2.8);
      const evictPos = boxAtScreen(fabricCenterX + 188, 86, 2.4, 2.2);
      const clusterRect = { minX: clusterMinX - 24, maxX: clusterMaxX + 24, minY: -96, maxY: 86 };
      return { nodePositions: [], emptyBayPos, chatPos, fabricPos, sharedPos, evictPos, addNodePos: emptyBayPos, clusterRect };
    }

    // Assign integer (col, row) grid cells so every PP group is a disjoint rectangle
    // and standby nodes never sit inside any active pipeline enclosure.
    const coords = new Array(n);
    let addCell = { col: 0, row: n };

    if (capacity?.placement === "pipeline" && capacity.pipelineGroups?.length) {
      const groups = capacity.pipelineGroups;
      const standby = capacity.standbyNodeIndices ?? [];
      const pp = capacity.pp;

      if (n <= 3) {
        let r = 0;
        for (const grp of groups) {
          for (const ni of grp) coords[ni] = { col: 0, row: r++ };
        }
        for (const ni of standby) coords[ni] = { col: 0, row: r++ };
        addCell = { col: 0, row: r };
      } else if (pp === 2) {
        groups.forEach((grp, gIdx) => {
          grp.forEach((ni, sIdx) => {
            coords[ni] = { col: sIdx, row: gIdx };
          });
        });
        standby.forEach((ni, sIdx) => {
          coords[ni] = { col: sIdx % 2, row: groups.length + Math.floor(sIdx / 2) };
        });
        addCell = { col: standby.length % 2, row: groups.length + Math.floor(standby.length / 2) };
      } else if (pp === 3) {
        groups.forEach((grp, gIdx) => {
          grp.forEach((ni, sIdx) => {
            coords[ni] = { col: gIdx, row: sIdx };
          });
        });
        if (groups.length < 3) {
          standby.forEach((ni, sIdx) => {
            coords[ni] = { col: groups.length + Math.floor(sIdx / 3), row: sIdx % 3 };
          });
          addCell = { col: groups.length + Math.floor(standby.length / 3), row: standby.length % 3 };
        } else {
          const spanCols = Math.max(3, groups.length);
          standby.forEach((ni, sIdx) => {
            coords[ni] = { col: sIdx % spanCols, row: 3 + Math.floor(sIdx / spanCols) };
          });
          addCell = { col: standby.length % spanCols, row: 3 + Math.floor(standby.length / spanCols) };
        }
      } else {
        // pp >= 4: each group occupies its own 2-column sub-block; standby nodes sit on the row below
        const rowsPerGroup = Math.ceil(pp / 2);
        const totalCols = Math.max(2, groups.length * 2);
        groups.forEach((grp, gIdx) => {
          grp.forEach((ni, sIdx) => {
            coords[ni] = { col: gIdx * 2 + (sIdx % 2), row: Math.floor(sIdx / 2) };
          });
        });
        standby.forEach((ni, sIdx) => {
          coords[ni] = { col: sIdx % totalCols, row: rowsPerGroup + Math.floor(sIdx / totalCols) };
        });
        addCell = { col: standby.length % totalCols, row: rowsPerGroup + Math.floor(standby.length / totalCols) };
      }

      // Defensive fallback in case any index wasn't listed
      for (let i = 0; i < n; i++) {
        if (!coords[i]) coords[i] = { col: 0, row: i };
      }
    } else {
      const cols = n <= 3 ? 1 : n <= 6 ? 2 : 3;
      for (let i = 0; i < n; i++) {
        coords[i] = { col: i % cols, row: Math.floor(i / cols) };
      }
      addCell = { col: n % cols, row: Math.floor(n / cols) };
    }

    const minCol = Math.min(...coords.map((c) => c.col));
    const maxCol = Math.max(...coords.map((c) => c.col));
    const minRow = Math.min(...coords.map((c) => c.row));
    const maxRow = Math.max(...coords.map((c) => c.row));
    const midCol = (minCol + maxCol) / 2;
    const midRow = (minRow + maxRow) / 2;

    const nodePositions = coords.map((c) =>
      boxAtScreen((c.col - midCol) * colPitchX, (c.row - midRow) * rowPitchY, nodeW, nodeD),
    );
    const addNodePos = boxAtScreen((addCell.col - midCol) * colPitchX, (addCell.row - midRow) * rowPitchY, nodeW, nodeD);

    // Exact screen X/Y extent of the compute node cluster
    const nodeCenters = nodePositions.map((p) => project(p.u + p.du / 2, p.v + p.dv / 2, 0));
    const clusterMinX = Math.min(...nodeCenters.map(([x]) => x)) - halfNodeW;
    const clusterMaxX = Math.max(...nodeCenters.map(([x]) => x)) + halfNodeW;
    const clusterMidY = nodeCenters.reduce((a, [, y]) => a + y, 0) / n;

    const chatPos = boxAtScreen(clusterMinX - 118, clusterMidY, 2.2, 2.2);
    const fabricCenterX = clusterMaxX + 138;
    const fabricPos = boxAtScreen(fabricCenterX, clusterMidY, 2.5, 3.0);
    const sharedPos = boxAtScreen(fabricCenterX + 188, clusterMidY - 64, 2.8, 2.8);
    const evictPos = boxAtScreen(fabricCenterX + 188, clusterMidY + 86, 2.4, 2.2);

    const clusterRect = {
      minX: clusterMinX - 24,
      maxX: clusterMaxX + 24,
      minY: Math.min(...nodeCenters.map(([, y]) => y)) - 96,
      maxY: Math.max(...nodeCenters.map(([, y]) => y)) + 86,
    };

    return { nodePositions, emptyBayPos: null, chatPos, fabricPos, sharedPos, evictPos, addNodePos, clusterRect };
  }

  /**
   * Rebuilds the static & structural isometric scene when topology, selection, or snap target changes.
   */
  renderTopology(topology, capacity, { selected = null, snapTarget = null, draggingKind = null, workload = null } = {}) {
    this.floorLayer.replaceChildren();
    this.cableLayer.replaceChildren();
    this.objectLayer.replaceChildren();
    this.overlayLayer.replaceChildren();

    this.gauges = { nodes: [], shared: null };
    this.labels = { nodes: [], fabricUtil: null, sharedFill: null, evictCount: null, chatBadge: null };
    this.hitZones = [];
    this.pipelineEnclosures = [];
    this.anchors.addNode = null;

    const layout = this.#computeLayout(topology, capacity);
    const fabric = FABRICS[topology.fabricId];
    const nvlinkActive = capacity.nvlinkActive;

    // Track screen bounds for auto-fit
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    const includePoint = ([x, y]) => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    };
    const includeBox = (u, v, du, dv, dz = 2) => {
      includePoint(project(u, v, dz));
      includePoint(project(u + du, v, dz));
      includePoint(project(u, v + dv, 0));
      includePoint(project(u + du, v + dv, 0));
    };

    // 1. NVLink 72 Coherent Rack Domain enclosure (clean tight rack boundary around compute nodes)
    if (nvlinkActive) {
      const cr = layout.clusterRect;
      includePoint([cr.minX, cr.minY]);
      includePoint([cr.maxX, cr.maxY]);
      this.floorLayer.append(
        svgEl("rect", {
          x: cr.minX.toFixed(1),
          y: cr.minY.toFixed(1),
          width: (cr.maxX - cr.minX).toFixed(1),
          height: (cr.maxY - cr.minY).toFixed(1),
          rx: 18,
          fill: "rgba(16, 185, 129, 0.06)",
          stroke: "#059669",
          "stroke-width": 1.6,
          "stroke-dasharray": "7 4",
        }),
      );
      this.overlayLayer.append(
        svgEl("text", {
          x: (cr.minX + 14).toFixed(1),
          y: (cr.minY + 18).toFixed(1),
          class: "iso-domain-tag",
          fill: "#047857",
        }, [document.createTextNode(`${fabric.shortName} Coherent HBM Domain (${capacity.totalGpus}/72 GPUs)`)]),
      );
    }

    // 1b. Pipeline-Parallel Instance Enclosures (when model spans PP > 1 nodes)
    if (capacity.placement === "pipeline" && capacity.pipelineGroups?.length) {
      const groupColors = ["#2563eb", "#7c3aed", "#0284c7"];
      capacity.pipelineGroups.forEach((indices, gIdx) => {
        const color = groupColors[gIdx % groupColors.length];
        const ptsGroup = indices.map((ni) => {
          const p = layout.nodePositions[ni];
          return project(p.u + p.du / 2, p.v + p.dv / 2, 0);
        });
        const gMinX = Math.min(...ptsGroup.map(([x]) => x)) - 126;
        const gMaxX = Math.max(...ptsGroup.map(([x]) => x)) + 126;
        const gMinY = Math.min(...ptsGroup.map(([, y]) => y)) - 86;
        const gMaxY = Math.max(...ptsGroup.map(([, y]) => y)) + 78;
        includePoint([gMinX, gMinY]);
        includePoint([gMaxX, gMaxY]);
        this.pipelineEnclosures.push({ minX: gMinX, maxX: gMaxX, minY: gMinY, maxY: gMaxY, indices });
        this.floorLayer.append(
          svgEl("rect", {
            x: gMinX.toFixed(1),
            y: gMinY.toFixed(1),
            width: (gMaxX - gMinX).toFixed(1),
            height: (gMaxY - gMinY).toFixed(1),
            rx: 14,
            fill: "rgba(37, 99, 235, 0.045)",
            stroke: color,
            "stroke-width": 1.4,
            "stroke-dasharray": "6 4",
          }),
        );
        this.overlayLayer.append(
          svgEl("text", {
            x: (gMinX + 12).toFixed(1),
            y: (gMinY + 16).toFixed(1),
            class: "iso-domain-tag",
            fill: color,
          }, [document.createTextNode(`Pipeline Instance ${gIdx + 1} (PP=${capacity.pp})`)]),
        );
        // Connect sequential pipeline stages along the actual inter-stage vector (vertical or horizontal)
        for (let s = 0; s < ptsGroup.length - 1; s++) {
          const [x1, y1] = ptsGroup[s];
          const [x2, y2] = ptsGroup[s + 1];
          const dx = x2 - x1;
          const dy = y2 - y1;
          const dist = Math.max(1, Math.hypot(dx, dy));
          const pad = Math.min(28, dist * 0.2);
          const ux = dx / dist;
          const uy = dy / dist;
          this.cableLayer.append(
            svgEl("line", {
              x1: (x1 + ux * pad).toFixed(1),
              y1: (y1 + uy * pad).toFixed(1),
              x2: (x2 - ux * pad).toFixed(1),
              y2: (y2 - uy * pad).toFixed(1),
              stroke: color,
              "stroke-width": 2.4,
              "stroke-dasharray": "5 3",
              opacity: 0.75,
            }),
          );
        }
      });
    }

    // 2. Chat Traffic Portal (left)
    const cp = layout.chatPos;
    includeBox(cp.u, cp.v, cp.du, cp.dv, 1.8);
    const chatAnchor = project(cp.u + cp.du * 0.85, cp.v + cp.dv * 0.5, 0.55);
    this.anchors.chat = chatAnchor;

    this.floorLayer.append(
      isoQuad(cp.u + 0.15, cp.v + 0.15, -0.02, cp.du, cp.dv, { fill: "rgba(15, 23, 42, 0.07)" }),
    );
    const chatGroup = svgEl("g", { class: "iso-chat-portal" });
    chatGroup.append(
      isoBox(cp.u, cp.v, 0, cp.du, cp.dv, 0.35, {
        top: "#ffffff",
        left: "#e2e8f0",
        right: "#cbd5e1",
        stroke: "#64748b",
      }),
    );
    // Little chat bubbles stacked isometrically
    chatGroup.append(
      isoBox(cp.u + 0.45, cp.v + 0.45, 0.35, 1.3, 1.3, 0.85, {
        top: "#dbeafe",
        left: "#93c5fd",
        right: "#3b82f6",
        stroke: "#1d4ed8",
      }),
    );
    const [chatLabelX, chatLabelY] = project(cp.u + cp.du * 0.5, cp.v + cp.dv + 0.65, 0);
    chatGroup.append(
      svgEl("text", { x: chatLabelX, y: chatLabelY, "text-anchor": "middle", class: "iso-title" }, [
        document.createTextNode("Chat Traffic"),
      ]),
    );
    const chatBadge = svgEl("text", {
      x: chatLabelX,
      y: chatLabelY + 14,
      "text-anchor": "middle",
      class: "iso-sub",
    }, [document.createTextNode(workload ? `${workload.requestRatePerMin} req/m · ${workload.avgTurns} turns` : "")]);
    this.labels.chatBadge = chatBadge;
    chatGroup.append(chatBadge);
    this.objectLayer.append(chatGroup);

    // 3. Network Fabric Switch (center-right)
    const fp = layout.fabricPos;
    includeBox(fp.u, fp.v, fp.du, fp.dv, 2.2);
    const fabCenter = project(fp.u + fp.du / 2, fp.v + fp.dv / 2, 0.6);
    const fabPortLeft = project(fp.u, fp.v + fp.dv / 2, 0.45);
    const fabPortRight = project(fp.u + fp.du, fp.v + fp.dv / 2, 0.45);
    this.anchors.fabric = fabCenter;
    this.anchors.fabricLeft = fabPortLeft;
    this.anchors.fabricRight = fabPortRight;

    const fabSelected = selected?.kind === "fabric";
    const fabSnapped = snapTarget?.kind === "fabric";
    const fabGroup = svgEl("g", {
      class: `iso-entity ${fabSelected ? "is-selected" : ""} ${fabSnapped ? "is-snap" : ""}`,
      "data-interactive": "fabric",
    });

    this.floorLayer.append(
      isoQuad(fp.u + 0.18, fp.v + 0.18, -0.02, fp.du, fp.dv, { fill: "rgba(15, 23, 42, 0.08)" }),
    );

    if (fabSelected || fabSnapped) {
      fabGroup.append(
        isoQuad(fp.u - 0.25, fp.v - 0.25, 0.01, fp.du + 0.5, fp.dv + 0.5, {
          fill: fabSnapped ? "rgba(37, 99, 235, 0.12)" : "rgba(124, 58, 237, 0.08)",
          stroke: fabSnapped ? "#2563eb" : fabric.color,
          "stroke-width": 2,
          "stroke-dasharray": fabSnapped ? "5 3" : undefined,
        }),
      );
    }

    const fabColors =
      fabric.kind === "nvlink"
        ? { top: "#6ee7b7", left: "#10b981", right: "#047857", stroke: "#065f46" }
        : fabric.kind === "infiniband"
          ? { top: "#c4b5fd", left: "#8b5cf6", right: "#6d28d9", stroke: "#4c1d95" }
          : { top: "#cbd5e1", left: "#94a3b8", right: "#64748b", stroke: "#334155" };

    const fabHeight = fabric.kind === "nvlink" ? 1.35 : fabric.kind === "infiniband" ? 1.05 : 0.72;
    fabGroup.append(isoBox(fp.u, fp.v, 0, fp.du, fp.dv, fabHeight, fabColors));

    // Decorative optical ports on front-left face of fabric switch
    for (let p = 0; p < 4; p++) {
      const [px, py] = project(fp.u + 0.45 + p * 0.48, fp.v + fp.dv, fabHeight * 0.45);
      fabGroup.append(svgEl("circle", { cx: px, cy: py, r: 2.1, fill: "#ffffff", opacity: 0.9 }));
    }

    const [fabLX, fabLY] = project(fp.u + fp.du * 0.5, fp.v + fp.dv + 0.7, 0);
    fabGroup.append(
      svgEl("text", { x: fabLX, y: fabLY, "text-anchor": "middle", class: "iso-title", fill: fabric.color }, [
        document.createTextNode(fabric.shortName),
      ]),
    );
    const fabBwText = capacity.nvlinkExceeded
      ? `Scale-out IB · ${SCALE_OUT_FALLBACK_BW_GBS} GB/s/GPU (>72 GPUs)`
      : fabric.perGpu
        ? `${fabric.bwGBs} GB/s × GPU · ${fabric.latencyUs} µs`
        : `${fabric.bwGBs} GB/s/node · ${fabric.latencyUs} µs`;
    const fabSub = svgEl("text", { x: fabLX, y: fabLY + 14, "text-anchor": "middle", class: "iso-sub" }, [
      document.createTextNode(fabBwText),
    ]);
    this.labels.fabricUtil = fabSub;
    fabGroup.append(fabSub);

    fabGroup.addEventListener("click", (e) => {
      e.stopPropagation();
      this.onSelect({ kind: "fabric", worldPos: fabCenter });
    });
    this.objectLayer.append(fabGroup);
    this.hitZones.push({ kind: "fabric", cx: fabCenter[0], cy: fabCenter[1] });

    // 4. Shared Cluster Storage (far-right)
    const sp = layout.sharedPos;
    includeBox(sp.u, sp.v, sp.du, sp.dv, 2.3);
    const sharedCenter = project(sp.u + sp.du / 2, sp.v + sp.dv / 2, 0.7);
    const sharedPort = project(sp.u, sp.v + sp.dv / 2, 0.45);
    this.anchors.shared = sharedCenter;
    this.anchors.sharedPort = sharedPort;

    const sharedSelected = selected?.kind === "shared";
    const sharedSnapped = snapTarget?.kind === "shared";

    // Cable between Fabric and Shared Storage
    this.cableLayer.append(
      svgEl("line", {
        x1: fabPortRight[0].toFixed(1),
        y1: fabPortRight[1].toFixed(1),
        x2: sharedPort[0].toFixed(1),
        y2: sharedPort[1].toFixed(1),
        stroke: topology.shared ? "#6366f1" : "#cbd5e1",
        "stroke-width": topology.shared ? 2.4 : 1.4,
        "stroke-dasharray": topology.shared ? undefined : "5 4",
        "stroke-linecap": "round",
      }),
    );

    const sharedGroup = svgEl("g", {
      class: `iso-entity ${sharedSelected ? "is-selected" : ""} ${sharedSnapped ? "is-snap" : ""}`,
      "data-interactive": "shared",
    });

    if (topology.shared) {
      const st = SHARED_TIERS[topology.shared.tierId];
      this.floorLayer.append(
        isoQuad(sp.u + 0.16, sp.v + 0.16, -0.02, sp.du, sp.dv, { fill: "rgba(15, 23, 42, 0.08)" }),
      );
      if (sharedSelected || sharedSnapped) {
        sharedGroup.append(
          isoQuad(sp.u - 0.25, sp.v - 0.25, 0.01, sp.du + 0.5, sp.dv + 0.5, {
            fill: "rgba(79, 70, 229, 0.1)",
            stroke: "#4f46e5",
            "stroke-width": 2,
          }),
        );
      }
      // Base platform
      sharedGroup.append(
        isoBox(sp.u, sp.v, 0, sp.du, sp.dv, 0.3, {
          top: "#eef2ff",
          left: "#e0e7ff",
          right: "#c7d2fe",
          stroke: "#6366f1",
        }),
      );
      // Cylinder + live 3D fill column beside it
      sharedGroup.append(
        isoCylinder(sp.u + 1.0, sp.v + 1.4, 0.3, 0.72, 1.35, {
          top: "#c7d2fe",
          sideLeft: "#818cf8",
          sideRight: "#4338ca",
          stroke: "#3730a3",
        }),
      );
      const shGauge = createIsoGauge(sp.u + 1.75, sp.v + 0.65, 0.3, 0.75, 1.5, 1.45, GAUGE_PALETTES.shared);
      sharedGroup.append(shGauge.group);
      this.gauges.shared = shGauge;

      const [slx, sly] = project(sp.u + sp.du * 0.5, sp.v + sp.dv + 0.7, 0);
      sharedGroup.append(
        svgEl("text", { x: slx, y: sly, "text-anchor": "middle", class: "iso-title", fill: "#4338ca" }, [
          document.createTextNode(`${st.shortName} · ${topology.shared.capacityGB} GB`),
        ]),
      );
      const shLabel = svgEl("text", { x: slx, y: sly + 14, "text-anchor": "middle", class: "iso-sub" }, [
        document.createTextNode(`${formatTokens(capacity.tokens.shared)} tok · 0%`),
      ]);
      this.labels.sharedFill = shLabel;
      sharedGroup.append(shLabel);
    } else {
      // Dashed drop-zone bay for Shared Storage
      sharedGroup.append(
        isoQuad(sp.u, sp.v, 0.02, sp.du, sp.dv, {
          fill: sharedSnapped || draggingKind === "shared" ? "rgba(79, 70, 229, 0.1)" : "rgba(241, 245, 249, 0.7)",
          stroke: sharedSnapped || draggingKind === "shared" ? "#4f46e5" : "#94a3b8",
          "stroke-width": sharedSnapped ? 2.2 : 1.3,
          "stroke-dasharray": "5 4",
        }),
      );
      const [dx, dy] = project(sp.u + sp.du / 2, sp.v + sp.dv / 2, 0.15);
      sharedGroup.append(
        svgEl("text", { x: dx, y: dy - 2, "text-anchor": "middle", class: "iso-drop-label" }, [
          document.createTextNode("+ Shared Store"),
        ]),
      );
      sharedGroup.append(
        svgEl("text", { x: dx, y: dy + 12, "text-anchor": "middle", class: "iso-drop-sub" }, [
          document.createTextNode("Drop S3 / FS here"),
        ]),
      );
    }

    sharedGroup.addEventListener("click", (e) => {
      e.stopPropagation();
      this.onSelect({ kind: "shared", worldPos: sharedCenter });
    });
    this.objectLayer.append(sharedGroup);
    this.hitZones.push({ kind: "shared", cx: sharedCenter[0], cy: sharedCenter[1] });

    // 5. Eviction Drain Tile (shows evicted blocks leaving deepest tier)
    const ep = layout.evictPos;
    includeBox(ep.u, ep.v, ep.du, ep.dv, 1.0);
    const evictCenter = project(ep.u + ep.du / 2, ep.v + ep.dv / 2, 0.25);
    this.anchors.evict = evictCenter;

    // Dashed eviction overflow line from Shared (or Fabric) into Eviction Drain
    const evictSource = topology.shared ? project(sp.u + sp.du * 0.5, sp.v + sp.dv, 0.2) : fabPortRight;
    this.cableLayer.append(
      svgEl("line", {
        x1: evictSource[0].toFixed(1),
        y1: evictSource[1].toFixed(1),
        x2: evictCenter[0].toFixed(1),
        y2: evictCenter[1].toFixed(1),
        stroke: "#fca5a5",
        "stroke-width": 1.6,
        "stroke-dasharray": "4 4",
      }),
    );

    const evictGroup = svgEl("g", { class: "iso-evict-tile", id: "iso-evict-tile" });
    this.evictQuad = isoQuad(ep.u, ep.v, 0.02, ep.du, ep.dv, {
      fill: "#fef2f2",
      stroke: "#ef4444",
      "stroke-width": 1.3,
      "stroke-dasharray": "4 3",
    });
    evictGroup.append(this.evictQuad);
    const [ex, ey] = project(ep.u + ep.du / 2, ep.v + ep.dv / 2, 0.12);
    evictGroup.append(
      svgEl("text", { x: ex, y: ey - 3, "text-anchor": "middle", class: "iso-title", fill: "#b91c1c" }, [
        document.createTextNode("Evicted"),
      ]),
    );
    const evictCount = svgEl("text", { x: ex, y: ey + 11, "text-anchor": "middle", class: "iso-sub", fill: "#dc2626" }, [
      document.createTextNode("0 tok"),
    ]);
    this.labels.evictCount = evictCount;
    evictGroup.append(evictCount);
    this.objectLayer.append(evictGroup);

    // 6. Compute Nodes (or Empty Cluster Drop Bay when 0 nodes)
    this.anchors.nodes = new Array(topology.nodes.length);
    this.gauges.nodes = new Array(topology.nodes.length);
    this.labels.nodes = new Array(topology.nodes.length);

    if (topology.nodes.length === 0 && layout.emptyBayPos) {
      const bp = layout.emptyBayPos;
      includeBox(bp.u, bp.v, bp.du, bp.dv, 1.4);
      const emptyGroup = svgEl("g", {
        class: `iso-entity ${snapTarget?.kind === "add-node" ? "is-snap" : ""}`,
        "data-interactive": "empty-bay",
      });
      emptyGroup.append(
        isoQuad(bp.u, bp.v, 0.04, bp.du, bp.dv, {
          fill: draggingKind === "node" ? "rgba(37, 99, 235, 0.14)" : "rgba(241, 245, 249, 0.85)",
          stroke: draggingKind === "node" ? "#2563eb" : "#94a3b8",
          "stroke-width": draggingKind === "node" ? 2.2 : 1.5,
          "stroke-dasharray": "6 4",
        }),
      );
      const [bx, by] = project(bp.u + bp.du / 2, bp.v + bp.dv / 2, 0.25);
      emptyGroup.append(
        svgEl("text", { x: bx, y: by - 3, "text-anchor": "middle", class: "iso-drop-label", fill: "#1e40af" }, [
          document.createTextNode("+ Add Compute Node"),
        ]),
      );
      emptyGroup.append(
        svgEl("text", { x: bx, y: by + 12, "text-anchor": "middle", class: "iso-drop-sub" }, [
          document.createTextNode("Click or drag a server here"),
        ]),
      );
      emptyGroup.addEventListener("click", (e) => {
        e.stopPropagation();
        this.onSelect({ kind: "empty-bay" });
      });
      this.objectLayer.append(emptyGroup);
    }

    const sortedIndices = layout.nodePositions
      .map((pos, idx) => ({ idx, pos, depth: pos.u + pos.v }))
      .sort((a, b) => a.depth - b.depth);

    for (const { idx, pos } of sortedIndices) {
      const node = topology.nodes[idx];
      const nc = capacity.nodes[idx];
      const gpu = GPUS[node.gpuId];
      includeBox(pos.u, pos.v, pos.du, pos.dv, 2.5);

      const nodeCenter = project(pos.u + pos.du / 2, pos.v + pos.dv / 2, 0.6);
      const portIn = project(pos.u, pos.v + pos.dv * 0.55, 0.35);
      const portOut = project(pos.u + pos.du, pos.v + pos.dv * 0.5, 0.35);
      const gpuAnchor = project(pos.u + 1.45, pos.v + 1.4, 1.35);
      const ramAnchor = project(pos.u + 4.05, pos.v + 1.05, 1.25);
      const nvmeAnchor = project(pos.u + 4.0, pos.v + 2.85, 0.85);

      this.anchors.nodes[idx] = {
        center: nodeCenter,
        portIn,
        portOut,
        gpu: gpuAnchor,
        ram: ramAnchor,
        nvme: nvmeAnchor,
      };

      const isStandby = nc.role === "standby";

      // Chat -> Node cable (only connect to active entry nodes: solo replicas or Stage 1 of each PP group)
      const isEntryNode = !isStandby && (capacity.placement !== "pipeline" || nc.pipelineStage === 0);
      if (isEntryNode) {
        this.cableLayer.append(
          svgEl("path", {
            d: `M ${chatAnchor[0].toFixed(1)} ${chatAnchor[1].toFixed(1)} Q ${((chatAnchor[0] + portIn[0]) / 2).toFixed(1)} ${(chatAnchor[1] + (portIn[1] - chatAnchor[1]) * 0.25).toFixed(1)} ${portIn[0].toFixed(1)} ${portIn[1].toFixed(1)}`,
            fill: "none",
            stroke: "#94a3b8",
            "stroke-width": 1.6,
            "stroke-dasharray": "4 4",
          }),
        );
      }

      // Node -> Fabric cable (thickness & style reflect fabric tier!)
      const cableWidth = fabric.kind === "nvlink" ? 4.2 : fabric.kind === "infiniband" ? 3.0 : 1.9;
      this.cableLayer.append(
        svgEl("line", {
          x1: portOut[0].toFixed(1),
          y1: portOut[1].toFixed(1),
          x2: fabPortLeft[0].toFixed(1),
          y2: fabPortLeft[1].toFixed(1),
          stroke: fabric.color,
          "stroke-width": cableWidth,
          "stroke-linecap": "round",
          opacity: isStandby ? 0.2 : topology.nodes.length > 1 || topology.shared ? 0.92 : 0.35,
          "stroke-dasharray": isStandby ? "4 4" : undefined,
        }),
      );
      if (fabric.kind === "nvlink" && nvlinkActive && !isStandby) {
        // Inner bright highlight rail for active intra-rack NVLink 72 links (suppressed when >72 GPUs)
        this.cableLayer.append(
          svgEl("line", {
            x1: portOut[0].toFixed(1),
            y1: portOut[1].toFixed(1),
            x2: fabPortLeft[0].toFixed(1),
            y2: fabPortLeft[1].toFixed(1),
            stroke: "#a7f3d0",
            "stroke-width": 1.3,
            "stroke-linecap": "round",
          }),
        );
      }

      // Shadow under chassis
      this.floorLayer.append(
        isoQuad(pos.u + 0.2, pos.v + 0.2, -0.02, pos.du, pos.dv, { fill: "rgba(15, 23, 42, 0.08)" }),
      );

      const isSelected = selected?.kind === "node" && selected.nodeIdx === idx;
      const isSnapped = snapTarget?.kind === "node" && snapTarget.nodeIdx === idx;
      const nodeGroup = svgEl("g", {
        class: `iso-entity ${isSelected ? "is-selected" : ""} ${isSnapped ? "is-snap" : ""}`,
        "data-interactive": `node-${idx}`,
        opacity: isStandby ? 0.58 : undefined,
      });

      // Selection / snap glow border
      if (isSelected || isSnapped) {
        nodeGroup.append(
          isoQuad(pos.u - 0.24, pos.v - 0.24, 0.01, pos.du + 0.48, pos.dv + 0.48, {
            fill: isSnapped ? "rgba(37, 99, 235, 0.12)" : "rgba(37, 99, 235, 0.06)",
            stroke: "#2563eb",
            "stroke-width": isSnapped ? 2.4 : 1.8,
            "stroke-dasharray": isSnapped ? "6 3" : undefined,
          }),
        );
      }

      // Server Node Chassis Base
      nodeGroup.append(
        isoBox(pos.u, pos.v, 0, pos.du, pos.dv, 0.36, {
          top: capacity.fits ? "#ffffff" : "#fff1f2",
          left: capacity.fits ? "#e2e8f0" : "#fecdd3",
          right: capacity.fits ? "#cbd5e1" : "#fda4af",
          stroke: capacity.fits ? "#64748b" : "#e11d48",
          strokeWidth: 1.05,
        }),
      );

      // Subtle internal bus traces on chassis top (GPU -> RAM -> NVMe)
      const [bGpuX, bGpuY] = project(pos.u + 2.8, pos.v + 1.2, 0.37);
      const [bRamX, bRamY] = project(pos.u + 3.25, pos.v + 1.2, 0.37);
      nodeGroup.append(
        svgEl("line", {
          x1: bGpuX,
          y1: bGpuY,
          x2: bRamX,
          y2: bRamY,
          stroke: gpu.nvl72Capable ? "#0f766e" : "#94a3b8",
          "stroke-width": gpu.nvl72Capable ? 2.5 : 1.6,
        }),
      );

      // --- Tier 0: GPU Bay (left half of chassis) ---
      const gpuZoneU = pos.u + 0.35;
      const gpuZoneV = pos.v + 0.35;
      const gpuZoneDu = 2.4;
      const gpuZoneDv = 2.6;
      nodeGroup.append(
        isoQuad(gpuZoneU - 0.08, gpuZoneV - 0.08, 0.37, gpuZoneDu + 0.16, gpuZoneDv + 0.16, {
          fill: "#eff6ff",
          stroke: isSnapped && snapTarget.subKind === "gpu" ? "#2563eb" : "#bfdbfe",
          "stroke-width": isSnapped && snapTarget.subKind === "gpu" ? 2 : 0.9,
        }),
      );

      // Draw individual GPU blades (1..8)
      const count = node.gpuCount;
      const cols = count <= 2 ? count : count <= 4 ? 2 : 4;
      const rows = Math.ceil(count / cols);
      const gap = 0.14;
      const bladeDu = (gpuZoneDu - gap * (cols - 1)) / cols;
      const bladeDv = (gpuZoneDv - gap * (rows - 1)) / rows;
      const totalBladeHeight = 1.45;
      const weightsFrac = nc.usableHbmBytes > 0 ? Math.min(1, nc.weightsOnNodeBytes / nc.usableHbmBytes) : 1;
      const weightsH = Math.max(0.14, totalBladeHeight * Math.min(0.85, weightsFrac));
      const kvMaxH = Math.max(0.25, totalBladeHeight - weightsH);

      const gpuGauges = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const gIdx = r * cols + c;
          if (gIdx >= count) continue;
          const bu = gpuZoneU + c * (bladeDu + gap);
          const bv = gpuZoneV + r * (bladeDv + gap);
          // Model weights base slice (slate)
          nodeGroup.append(
            isoBox(bu, bv, 0.37, bladeDu, bladeDv, weightsH, {
              top: "#64748b",
              left: "#475569",
              right: "#334155",
              stroke: "#1e293b",
              strokeWidth: 0.7,
            }),
          );
          // Live KV HBM gauge stacked directly atop the weights slice!
          const gGauge = createIsoGauge(bu, bv, 0.37 + weightsH, bladeDu, bladeDv, kvMaxH, GAUGE_PALETTES.gpu);
          nodeGroup.append(gGauge.group);
          gpuGauges.push(gGauge);
        }
      }

      // --- Tier 1: Host CPU RAM Bay (back-right of chassis) ---
      const ramU = pos.u + 3.2;
      const ramV = pos.v + 0.35;
      const ramDu = 1.85;
      const ramDv = 1.5;
      let ramGauge = null;
      if (node.ramGB > 0) {
        nodeGroup.append(
          isoQuad(ramU - 0.08, ramV - 0.08, 0.37, ramDu + 0.16, ramDv + 0.16, {
            fill: "#f0fdfa",
            stroke: isSnapped && snapTarget.subKind === "ram" ? "#0d9488" : "#99f6e4",
            "stroke-width": isSnapped && snapTarget.subKind === "ram" ? 2 : 0.9,
          }),
        );
        const ramHeight = Math.min(1.55, 0.72 + Math.log2(Math.max(1, node.ramGB / 32)) * 0.22);
        ramGauge = createIsoGauge(ramU, ramV, 0.37, ramDu, ramDv, ramHeight, GAUGE_PALETTES.ram);
        nodeGroup.append(ramGauge.group);
      } else {
        nodeGroup.append(
          isoQuad(ramU, ramV, 0.38, ramDu, ramDv, {
            fill: draggingKind === "ram" ? "rgba(13, 148, 136, 0.14)" : "rgba(240, 253, 250, 0.75)",
            stroke: draggingKind === "ram" ? "#0d9488" : "#94a3b8",
            "stroke-width": draggingKind === "ram" ? 1.8 : 1.0,
            "stroke-dasharray": "4 3",
          }),
        );
        const [rx, ry] = project(ramU + ramDu / 2, ramV + ramDv / 2, 0.42);
        nodeGroup.append(
          svgEl("text", { x: rx, y: ry + 3, "text-anchor": "middle", class: "iso-mini-drop" }, [
            document.createTextNode("+ RAM"),
          ]),
        );
      }

      // --- Tier 2: Local NVMe SSD Bay (front-right of chassis) ---
      const nvU = pos.u + 3.2;
      const nvV = pos.v + 2.15;
      const nvDu = 1.85;
      const nvDv = 1.35;
      let nvmeGauge = null;
      if (node.nvme) {
        nodeGroup.append(
          isoQuad(nvU - 0.08, nvV - 0.08, 0.37, nvDu + 0.16, nvDv + 0.16, {
            fill: "#fffbeb",
            stroke: isSnapped && snapTarget.subKind === "nvme" ? "#d97706" : "#fde68a",
            "stroke-width": isSnapped && snapTarget.subKind === "nvme" ? 2 : 0.9,
          }),
        );
        nvmeGauge = createIsoGauge(nvU, nvV, 0.37, nvDu, nvDv, 0.85, GAUGE_PALETTES.nvme);
        nodeGroup.append(nvmeGauge.group);
      } else {
        nodeGroup.append(
          isoQuad(nvU, nvV, 0.38, nvDu, nvDv, {
            fill: draggingKind === "nvme" ? "rgba(217, 119, 6, 0.14)" : "rgba(255, 251, 235, 0.75)",
            stroke: draggingKind === "nvme" ? "#d97706" : "#94a3b8",
            "stroke-width": draggingKind === "nvme" ? 1.8 : 1.0,
            "stroke-dasharray": "4 3",
          }),
        );
        const [nx, ny] = project(nvU + nvDu / 2, nvV + nvDv / 2, 0.42);
        nodeGroup.append(
          svgEl("text", { x: nx, y: ny + 3, "text-anchor": "middle", class: "iso-mini-drop" }, [
            document.createTextNode("+ NVMe"),
          ]),
        );
      }

      // Node labels (clean typography anchored below front-left edge of chassis)
      const [nlx, nly] = project(pos.u + pos.du * 0.4, pos.v + pos.dv + 0.95, 0);
      const repTag = isStandby
        ? `Standby`
        : capacity.placement === "pipeline"
          ? `Stage ${nc.pipelineStage + 1}/${capacity.pp}`
          : nc.replicasPerNode > 1
            ? `${nc.replicasPerNode}×TP${nc.tp}`
            : `TP${nc.tp}`;
      nodeGroup.append(
        svgEl("text", { x: nlx, y: nly, "text-anchor": "middle", class: "iso-title", fill: isStandby ? "#64748b" : undefined }, [
          document.createTextNode(`Node ${idx + 1} · ${node.gpuCount}× ${gpu.shortName} (${repTag})`),
        ]),
      );
      const nodeStatus = svgEl("text", { x: nlx, y: nly + 14, "text-anchor": "middle", class: "iso-sub" }, [
        document.createTextNode(
          isStandby
            ? capacity.standbyShortLabel || "Standby"
            : `GPU 0% · RAM ${node.ramGB > 0 ? node.ramGB + " GB" : "Off"}`,
        ),
      ]);
      nodeGroup.append(nodeStatus);

      nodeGroup.addEventListener("click", (e) => {
        e.stopPropagation();
        this.onSelect({ kind: "node", nodeIdx: idx, worldPos: nodeCenter });
      });

      this.objectLayer.append(nodeGroup);
      this.gauges.nodes[idx] = { gpuGauges, ramGauge, nvmeGauge };
      this.labels.nodes[idx] = nodeStatus;
      this.hitZones.push({ kind: "node", nodeIdx: idx, cx: nodeCenter[0], cy: nodeCenter[1] });
    }

    // 7. Add-Node Ghost Preview (shown while dragging a new Compute Node; excluded from sceneBounds so camera never jumps mid-drag)
    if (draggingKind === "node" && topology.nodes.length > 0 && topology.nodes.length < MAX_STUDIO_NODES) {
      const ap = layout.addNodePos;
      const ghost = svgEl("g", { class: "iso-snap-ghost" });
      ghost.append(
        isoQuad(ap.u, ap.v, 0.05, ap.du, ap.dv, {
          fill: "rgba(37, 99, 235, 0.14)",
          stroke: "#2563eb",
          "stroke-width": 2.2,
          "stroke-dasharray": "6 4",
        }),
      );
      const [ax, ay] = project(ap.u + ap.du / 2, ap.v + ap.dv / 2, 0.25);
      this.anchors.addNode = [ax, ay];
      ghost.append(
        svgEl("text", { x: ax, y: ay + 4, "text-anchor": "middle", class: "iso-title", fill: "#1d4ed8" }, [
          document.createTextNode(`+ Drop to add Node ${topology.nodes.length + 1}`),
        ]),
      );
      this.overlayLayer.append(ghost);
    }

    // Store scene bounds and auto-fit if user hasn't manually panned/zoomed
    this.sceneBounds = { minX: minX - 24, maxX: maxX + 24, minY: minY - 24, maxY: maxY + 34 };
    const topologyKey = `${topology.nodes.length}:${topology.fabricId}:${Boolean(topology.shared)}:${capacity.placement}:${capacity.pp}`;
    if (!this.userMovedCamera || topologyKey !== this.lastTopologyKey) {
      this.lastTopologyKey = topologyKey;
      if (!this.userMovedCamera) this.fitToView();
    }
  }

  /**
   * Fast in-place update of live 3D gauge levels and text badges (no SVG structural rebuild).
   */
  updateLiveState(snapshot, topology, workload) {
    if (this.labels.chatBadge && workload) {
      this.labels.chatBadge.textContent = `${workload.requestRatePerMin} req/m · ${workload.avgTurns} turns`;
    }

    for (let i = 0; i < snapshot.nodes.length; i++) {
      const ns = snapshot.nodes[i];
      const g = this.gauges.nodes[i];
      if (!g) continue;
      for (const gg of g.gpuGauges) gg.update(ns.gpu.fill);
      if (g.ramGauge) g.ramGauge.update(ns.ram.fill);
      if (g.nvmeGauge) g.nvmeGauge.update(ns.nvme.fill);

      const label = this.labels.nodes[i];
      if (label) {
        const nc = snapshot.capacity.nodes[i];
        if (nc?.role === "standby") {
          label.textContent = snapshot.capacity.standbyShortLabel || "Standby";
        } else {
          const parts = [`GPU ${Math.round(ns.gpu.fill * 100)}%`];
          if (ns.ram.capBytes > 0) parts.push(`RAM ${Math.round(ns.ram.fill * 100)}%`);
          if (ns.nvme.capBytes > 0) parts.push(`NVMe ${Math.round(ns.nvme.fill * 100)}%`);
          label.textContent = parts.join(" · ");
        }
      }
    }

    if (this.gauges.shared && snapshot.capacity.bytes.shared > 0) {
      this.gauges.shared.update(snapshot.fill.shared);
      if (this.labels.sharedFill) {
        this.labels.sharedFill.textContent = `${formatTokens(snapshot.usedTokens.shared)} / ${formatTokens(snapshot.capacity.tokens.shared)} tok (${Math.round(snapshot.fill.shared * 100)}%)`;
      }
    }

    if (this.labels.fabricUtil) {
      const fabric = FABRICS[topology.fabricId];
      const utilPct = Math.round(snapshot.fabricUtil * 100);
      const bwStr = snapshot.capacity.nvlinkExceeded
        ? `Scale-out IB ${SCALE_OUT_FALLBACK_BW_GBS} GB/s × GPU`
        : fabric.perGpu
          ? `${fabric.bwGBs} GB/s × GPU`
          : `${fabric.bwGBs} GB/s/node`;
      this.labels.fabricUtil.textContent =
        topology.nodes.length === 0
          ? `${bwStr} (no nodes)`
          : topology.nodes.length > 1 || topology.shared
            ? `${bwStr} · ${utilPct}% load`
            : `${bwStr} (add 2nd node)`;
    }

    if (this.labels.evictCount) {
      this.labels.evictCount.textContent = `${formatTokens(snapshot.evictedTokens)} tok`;
    }
  }

  /**
   * Queue visual KV cache flow packets from simulation events.
   * Rate-limited per category and constant-velocity arc-length animated so visual pace stays
   * calm and readable regardless of node count or simulation speed multiplier.
   */
  spawnEvents(events) {
    if (!events.length) return;
    const maxActive = 10;
    if (this.activePackets.length >= maxActive) return;

    const cooldowns = { hit: 0.24, miss: 0.28, arrive: 0.42, spill: 0.45, evict: 0.48 };
    const priority = { miss: 0, hit: 1, spill: 2, evict: 3, arrive: 4 };
    const sorted = [...events].sort((a, b) => (priority[a.kind] ?? 9) - (priority[b.kind] ?? 9));

    // At most one representative packet per category per spawn pass
    const spawnedKind = new Set();
    for (const ev of sorted) {
      if (this.activePackets.length >= maxActive) break;
      if (spawnedKind.has(ev.kind)) continue;
      const last = this.lastSpawnAt[ev.kind] ?? -10;
      if (this.animClock - last < (cooldowns[ev.kind] ?? 0.3)) continue;

      const nodeAnc = this.anchors.nodes[ev.nodeIdx];
      let added = false;

      if (ev.kind === "arrive" && nodeAnc) {
        added = this.#addPacket([this.anchors.chat, nodeAnc.portIn, nodeAnc.gpu], "#64748b", 220, null);
      } else if (ev.kind === "hit" && nodeAnc) {
        const meta = TIER_META[ev.tier] ?? TIER_META.gpu;
        const badge = ev.tier !== "gpu" ? `${formatMs(ev.ms)} ${meta.shortLabel}` : null;
        if (ev.tier === "gpu") {
          added = this.#addPacket([this.anchors.chat, nodeAnc.portIn, nodeAnc.gpu], meta.color, 230, null);
        } else if (ev.tier === "ram") {
          added = this.#addPacket([nodeAnc.ram, nodeAnc.gpu], meta.color, 180, badge);
        } else if (ev.tier === "nvme") {
          added = this.#addPacket([nodeAnc.nvme, nodeAnc.ram, nodeAnc.gpu], meta.color, 180, badge);
        } else if (ev.tier === "peer-nvl" || ev.tier === "peer") {
          const peerAnc = this.anchors.nodes[ev.peerIdx] ?? nodeAnc;
          const ptsPath = [peerAnc.gpu, peerAnc.portOut, this.anchors.fabric, nodeAnc.portOut, nodeAnc.gpu];
          added = this.#addPacket(ptsPath, meta.color, ev.tier === "peer-nvl" ? 310 : 240, badge);
        } else if (ev.tier === "shared") {
          const ptsPath = [this.anchors.shared, this.anchors.fabric, nodeAnc.portOut, nodeAnc.gpu];
          added = this.#addPacket(ptsPath, meta.color, 230, badge);
        }
      } else if (ev.kind === "miss" && nodeAnc) {
        added = this.#addPacket([this.anchors.chat, nodeAnc.portIn, nodeAnc.gpu], "#dc2626", 220, `MISS · ${formatMs(ev.ms)}`);
      } else if (ev.kind === "spill" && nodeAnc) {
        const fromPt =
          ev.fromTier === "gpu" ? nodeAnc.gpu : ev.fromTier === "ram" ? nodeAnc.ram : ev.fromTier === "nvme" ? nodeAnc.nvme : this.anchors.fabric;
        const toPt =
          ev.toTier === "ram" ? nodeAnc.ram : ev.toTier === "nvme" ? nodeAnc.nvme : this.anchors.shared;
        const color = ev.toTier === "ram" ? "#0d9488" : ev.toTier === "nvme" ? "#d97706" : "#4f46e5";
        const path = ev.toTier === "shared" ? [fromPt, nodeAnc.portOut, this.anchors.fabric, toPt] : [fromPt, toPt];
        added = this.#addPacket(path, color, 180, null, true);
      } else if (ev.kind === "evict") {
        this.evictFlash = 1.0;
        const fromPt =
          ev.fromTier === "shared"
            ? this.anchors.shared
            : nodeAnc
              ? ev.fromTier === "nvme"
                ? nodeAnc.nvme
                : ev.fromTier === "ram"
                  ? nodeAnc.ram
                  : nodeAnc.gpu
              : this.anchors.fabric;
        added = this.#addPacket([fromPt, this.anchors.evict], "#dc2626", 220, null, true);
      }

      if (added) {
        spawnedKind.add(ev.kind);
        this.lastSpawnAt[ev.kind] = this.animClock;
      }
    }
  }

  #addPacket(waypoints, color, speedPxPerS, labelText = null, isSquare = false) {
    if (!waypoints || waypoints.length < 2) return false;

    // Precompute cumulative arc lengths so packets glide at constant screen speed
    const cumDist = [0];
    let totalDist = 0;
    for (let i = 1; i < waypoints.length; i++) {
      const d = Math.hypot(waypoints[i][0] - waypoints[i - 1][0], waypoints[i][1] - waypoints[i - 1][1]);
      totalDist += d;
      cumDist.push(totalDist);
    }
    if (totalDist < 2) return false;
    const durationS = Math.max(0.75, Math.min(2.1, totalDist / Math.max(60, speedPxPerS)));

    const g = svgEl("g", { class: "iso-packet" });
    if (isSquare) {
      g.append(svgEl("rect", { x: -4, y: -4, width: 8, height: 8, rx: 1.5, fill: color, stroke: "#ffffff", "stroke-width": 1.2 }));
    } else {
      g.append(svgEl("circle", { r: 4.5, fill: color, stroke: "#ffffff", "stroke-width": 1.4 }));
    }
    if (labelText) {
      const pillW = Math.max(46, labelText.length * 6.2 + 12);
      g.append(svgEl("rect", {
        x: -pillW / 2,
        y: -23,
        width: pillW,
        height: 15,
        rx: 7.5,
        fill: "#ffffff",
        stroke: color,
        "stroke-width": 1,
        opacity: 0.96,
      }));
      g.append(svgEl("text", {
        x: 0,
        y: -12.5,
        "text-anchor": "middle",
        class: "iso-pill-text",
        fill: color,
      }, [document.createTextNode(labelText)]));
    }
    this.fxLayer.append(g);
    this.activePackets.push({ el: g, waypoints, cumDist, totalDist, elapsed: 0, durationS });
    return true;
  }

  tickAnimations(dtS) {
    this.animClock += dtS;
    // Advance flying packets smoothly by arc length
    for (let i = this.activePackets.length - 1; i >= 0; i--) {
      const p = this.activePackets[i];
      p.elapsed += dtS;
      const t = p.elapsed / p.durationS;
      if (t >= 1) {
        p.el.remove();
        this.activePackets.splice(i, 1);
        continue;
      }
      const targetDist = t * p.totalDist;
      let seg = 0;
      while (seg < p.cumDist.length - 2 && p.cumDist[seg + 1] < targetDist) seg++;
      const segLen = Math.max(1e-6, p.cumDist[seg + 1] - p.cumDist[seg]);
      const localT = (targetDist - p.cumDist[seg]) / segLen;
      const [x0, y0] = p.waypoints[seg];
      const [x1, y1] = p.waypoints[seg + 1];
      const x = x0 + (x1 - x0) * localT;
      const y = y0 + (y1 - y0) * localT;
      const alpha = t < 0.12 ? t / 0.12 : t > 0.85 ? (1 - t) / 0.15 : 1;
      p.el.setAttribute("transform", `translate(${x.toFixed(1)}, ${y.toFixed(1)})`);
      p.el.setAttribute("opacity", alpha.toFixed(2));
    }

    // Subtle eviction tile pulse decay
    if (this.evictFlash > 0 && this.evictQuad) {
      this.evictFlash = Math.max(0, this.evictFlash - dtS * 2.2);
      const strokeW = 1.3 + this.evictFlash * 1.8;
      this.evictQuad.setAttribute("stroke-width", strokeW.toFixed(2));
      this.evictQuad.setAttribute("fill", this.evictFlash > 0.2 ? "#fee2e2" : "#fef2f2");
    }
  }

  clearAnimations() {
    for (const p of this.activePackets) p.el.remove();
    this.activePackets = [];
    this.lastSpawnAt = { hit: -1, miss: -1, arrive: -1, spill: -1, evict: -1 };
  }
}
