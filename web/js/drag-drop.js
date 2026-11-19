// Pointer-event drag-and-drop builder with floating isometric ghost preview,
// smart canvas snapping, and accessible click-to-add fallback.

import { isoIconSvg } from "./iso-renderer.js";

export class DragDropController {
  constructor({ paletteRoot, canvasSvg, renderer, onDrop, onQuickAdd, onSnapChange }) {
    this.paletteRoot = paletteRoot;
    this.canvasSvg = canvasSvg;
    this.renderer = renderer;
    this.onDrop = onDrop;
    this.onQuickAdd = onQuickAdd;
    this.onSnapChange = onSnapChange;

    this.ghost = document.createElement("div");
    this.ghost.className = "drag-ghost";
    this.ghost.hidden = true;
    document.body.append(this.ghost);

    this.active = null;
    this.#bind();
  }

  #bind() {
    this.paletteRoot.addEventListener("pointerdown", (e) => {
      const card = e.target.closest("[data-drag-item]");
      if (!card || e.button !== 0) return;
      e.preventDefault();
      const item = JSON.parse(card.dataset.dragItem);
      this.active = {
        item,
        card,
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        dragging: false,
        snap: null,
      };
      window.addEventListener("pointermove", this.#onMove);
      window.addEventListener("pointerup", this.#onUp);
      window.addEventListener("pointercancel", this.#onCancel);
      window.addEventListener("blur", this.#onCancel);
    });
  }

  #onMove = (e) => {
    if (!this.active) return;
    if (e.pointerId != null && e.pointerId !== this.active.pointerId) return;
    const dx = e.clientX - this.active.startX;
    const dy = e.clientY - this.active.startY;
    if (!this.active.dragging && Math.hypot(dx, dy) > 6) {
      this.active.dragging = true;
      this.active.card.classList.add("is-dragging");
      try {
        this.active.card.setPointerCapture?.(this.active.pointerId);
      } catch {
        // Synthetic or non-capturable pointer events can safely continue via window listeners
      }
      this.ghost.innerHTML = `<span class="drag-ghost-icon">${isoIconSvg(this.active.item.kind, this.active.item.accent)}</span><span class="drag-ghost-label">${this.active.item.label}</span>`;
      this.ghost.hidden = false;
    }
    if (!this.active.dragging) return;

    this.ghost.style.transform = `translate(${Math.round(e.clientX + 14)}px, ${Math.round(e.clientY - 18)}px)`;

    const rect = this.canvasSvg.getBoundingClientRect();
    const inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
    const nextSnap = inside ? this.renderer.hitTestDrop(e.clientX, e.clientY, this.active.item) : null;

    const prevKey = JSON.stringify(this.active.snap?.target ?? null);
    const nextKey = JSON.stringify(nextSnap?.target ?? null);
    this.active.snap = nextSnap;

    if (nextSnap) {
      this.ghost.classList.add("is-snapped");
      this.ghost.querySelector(".drag-ghost-label").textContent = nextSnap.label;
    } else {
      this.ghost.classList.remove("is-snapped");
      this.ghost.querySelector(".drag-ghost-label").textContent = this.active.item.label;
    }

    if (prevKey !== nextKey) {
      this.onSnapChange(nextSnap?.target ?? null, this.active.item.kind);
    }
  };

  #onUp = (e) => {
    if (!this.active) return;
    if (e?.pointerId != null && e.pointerId !== this.active.pointerId) return;
    const { item, dragging, snap, card, pointerId } = this.active;
    this.#cleanup(card, pointerId);
    if (!dragging) {
      // Single click quick-adds cleanly for keyboard/trackpad convenience
      this.onQuickAdd(item);
    } else if (snap) {
      this.onDrop(item, snap.target);
    }
  };

  #onCancel = (e) => {
    if (!this.active) return;
    if (e?.pointerId != null && e.pointerId !== this.active.pointerId) return;
    this.#cleanup(this.active.card, this.active.pointerId);
  };

  #cleanup(card, pointerId) {
    if (pointerId != null) {
      try {
        card?.releasePointerCapture?.(pointerId);
      } catch {
        // Ignore if capture was never active or already released
      }
    }
    card?.classList.remove("is-dragging");
    this.ghost.hidden = true;
    this.ghost.innerHTML = "";
    this.ghost.classList.remove("is-snapped");
    window.removeEventListener("pointermove", this.#onMove);
    window.removeEventListener("pointerup", this.#onUp);
    window.removeEventListener("pointercancel", this.#onCancel);
    window.removeEventListener("blur", this.#onCancel);
    this.active = null;
    this.onSnapChange(null, null);
  }
}
