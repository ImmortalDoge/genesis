/**
 * Shared ViewportCamera supporting wheel zoom around cursor, mouse drag pan,
 * grid <-> screen transforms, and multi-canvas synchronization for A/B compare mode.
 */

export class ViewportCamera {
  constructor() {
    this.zoom = 1.0;
    this.panX = 0.0; // grid center offset in grid cells
    this.panY = 0.0;
    this.hoverCell = null; // { x, y } | null
    this._listeners = new Set();
  }

  subscribe(fn) {
    this._listeners.add(fn);
    return () => this._listeners.delete(fn);
  }

  _emit() {
    for (const fn of this._listeners) fn();
  }

  reset() {
    this.zoom = 1.0;
    this.panX = 0.0;
    this.panY = 0.0;
    this._emit();
  }

  setHover(cell) {
    const prev = this.hoverCell;
    if (prev === null && cell === null) return;
    if (prev && cell && prev.x === cell.x && prev.y === cell.y) return;
    this.hoverCell = cell;
    this._emit();
  }

  /**
   * Compute cell pixel size and top-left screen origin (px) for a canvas of (cw, ch) and grid (gw, gh).
   */
  getTransform(cw, ch, gw, gh) {
    const pad = 12;
    const availW = Math.max(10, cw - pad * 2);
    const availH = Math.max(10, ch - pad * 2);
    const baseScale = Math.min(availW / gw, availH / gh);
    const cellPx = baseScale * this.zoom;
    const mapW = gw * cellPx;
    const mapH = gh * cellPx;
    const originX = (cw - mapW) * 0.5 - this.panX * cellPx;
    const originY = (ch - mapH) * 0.5 - this.panY * cellPx;
    return { cellPx, originX, originY, mapW, mapH };
  }

  screenToGrid(sx, sy, cw, ch, gw, gh) {
    const { cellPx, originX, originY } = this.getTransform(cw, ch, gw, gh);
    const gx = (sx - originX) / cellPx;
    const gy = (sy - originY) / cellPx;
    return { gx, gy, cx: Math.floor(gx), cy: Math.floor(gy) };
  }

  zoomAt(factor, sx, sy, cw, ch, gw, gh) {
    const before = this.screenToGrid(sx, sy, cw, ch, gw, gh);
    const nextZoom = Math.min(20.0, Math.max(0.5, this.zoom * factor));
    if (nextZoom === this.zoom) return;
    this.zoom = nextZoom;
    const after = this.screenToGrid(sx, sy, cw, ch, gw, gh);
    this.panX += before.gx - after.gx;
    this.panY += before.gy - after.gy;
    this._emit();
  }

  panByPixels(dx, dy, cw, ch, gw, gh) {
    const { cellPx } = this.getTransform(cw, ch, gw, gh);
    if (cellPx <= 0) return;
    this.panX -= dx / cellPx;
    this.panY -= dy / cellPx;
    this._emit();
  }

  attachCanvas(canvas, getGridSize, onClickCell) {
    let dragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    const getLocal = (ev) => {
      const rect = canvas.getBoundingClientRect();
      return { x: ev.clientX - rect.left, y: ev.clientY - rect.top, w: rect.width, h: rect.height };
    };

    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const { gw, gh } = getGridSize();
      const p = getLocal(ev);
      const factor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
      this.zoomAt(factor, p.x, p.y, p.w, p.h, gw, gh);
    }, { passive: false });

    canvas.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      dragging = true;
      moved = false;
      lastX = ev.clientX;
      lastY = ev.clientY;
    });

    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
      lastX = ev.clientX;
      lastY = ev.clientY;
      const rect = canvas.getBoundingClientRect();
      const { gw, gh } = getGridSize();
      this.panByPixels(dx, dy, rect.width, rect.height, gw, gh);
    });

    window.addEventListener("mouseup", (ev) => {
      if (!dragging) return;
      dragging = false;
      if (!moved && onClickCell) {
        const rect = canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        if (sx >= 0 && sy >= 0 && sx <= rect.width && sy <= rect.height) {
          const { gw, gh } = getGridSize();
          const g = this.screenToGrid(sx, sy, rect.width, rect.height, gw, gh);
          if (g.cx >= 0 && g.cx < gw && g.cy >= 0 && g.cy < gh) {
            onClickCell(g.cx, g.cy, g.gx, g.gy);
          }
        }
      }
    });

    canvas.addEventListener("mousemove", (ev) => {
      if (dragging) return;
      const p = getLocal(ev);
      const { gw, gh } = getGridSize();
      const g = this.screenToGrid(p.x, p.y, p.w, p.h, gw, gh);
      if (g.cx >= 0 && g.cx < gw && g.cy >= 0 && g.cy < gh) {
        this.setHover({ x: g.cx, y: g.cy });
      } else {
        this.setHover(null);
      }
    });

    canvas.addEventListener("mouseleave", () => {
      this.setHover(null);
    });
  }
}
