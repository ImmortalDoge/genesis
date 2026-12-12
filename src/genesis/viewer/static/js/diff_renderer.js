/**
 * Spatial Diff Map renderer (B - A) for side-by-side A/B comparison mode.
 * Supports food_B - food_A, density_B - density_A (reconstructed on-the-fly in O(n_alive)),
 * and m_r_climate_B - m_r_climate_A.
 */

import { rampDiff } from "./colormaps.js";

export class DiffCanvasRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this._offCanvas = document.createElement("canvas");
    this._offCtx = this._offCanvas.getContext("2d");
    this._imgData = null;
    this._w = 0;
    this._h = 0;
    this._densA = null;
    this._densB = null;
    this._lastValues = null;
  }

  _ensure(w, h) {
    if (this._w !== w || this._h !== h) {
      this._w = w;
      this._h = h;
      this._offCanvas.width = w;
      this._offCanvas.height = h;
      this._imgData = this._offCtx.createImageData(w, h);
      this._densA = new Int32Array(w * h);
      this._densB = new Int32Array(w * h);
      this._lastValues = new Float32Array(w * h);
    }
  }

  _syncDpr() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.floor(rect.width));
    const cssH = Math.max(1, Math.floor(rect.height));
    const tw = Math.floor(cssW * dpr);
    const th = Math.floor(cssH * dpr);
    if (this.canvas.width !== tw || this.canvas.height !== th) {
      this.canvas.width = tw;
      this.canvas.height = th;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { cw: cssW, ch: cssH };
  }

  getValueAt(cx, cy) {
    if (!this._lastValues || cx < 0 || cy < 0 || cx >= this._w || cy >= this._h) return NaN;
    return this._lastValues[cy * this._w + cx];
  }

  render(sourceA, frameA, sourceB, frameB, camera, metric = "food") {
    const { cw, ch } = this._syncDpr();
    const ctx = this.ctx;
    ctx.fillStyle = "#080b10";
    ctx.fillRect(0, 0, cw, ch);

    if (!sourceA || !frameA || !sourceB || !frameB) return null;
    const stA = sourceA.staticLayers;
    const stB = sourceB.staticLayers;
    if (stA.width !== stB.width || stA.height !== stB.height) return null;

    const w = stA.width;
    const h = stA.height;
    const c = w * h;
    this._ensure(w, h);

    const vals = this._lastValues;
    let maxAbs = 0.001;

    if (metric === "food") {
      const sA = frameA.foodScale / 65535.0;
      const sB = frameB.foodScale / 65535.0;
      for (let i = 0; i < c; i++) {
        const diff = frameB.foodQ[i] * sB - frameA.foodQ[i] * sA;
        vals[i] = diff;
        const ad = Math.abs(diff);
        if (ad > maxAbs) maxAbs = ad;
      }
      maxAbs = Math.max(maxAbs, 1.0);
    } else if (metric === "density") {
      const dA = this._densA;
      const dB = this._densB;
      dA.fill(0);
      dB.fill(0);
      for (let i = 0; i < frameA.nAlive; i++) dA[frameA.agents.y[i] * w + frameA.agents.x[i]]++;
      for (let i = 0; i < frameB.nAlive; i++) dB[frameB.agents.y[i] * w + frameB.agents.x[i]]++;
      for (let i = 0; i < c; i++) {
        const diff = dB[i] - dA[i];
        vals[i] = diff;
        const ad = Math.abs(diff);
        if (ad > maxAbs) maxAbs = ad;
      }
      maxAbs = Math.max(maxAbs, 2.0);
    } else if (metric === "m_r_climate") {
      for (let i = 0; i < c; i++) {
        const mrA = frameA.mRClimQ ? frameA.mRClimQ[i] * 0.0001 : 1.0;
        const mrB = frameB.mRClimQ ? frameB.mRClimQ[i] * 0.0001 : 1.0;
        const diff = mrB - mrA;
        vals[i] = diff;
        const ad = Math.abs(diff);
        if (ad > maxAbs) maxAbs = ad;
      }
      maxAbs = Math.max(maxAbs, 0.25);
    }

    const data = this._imgData.data;
    for (let i = 0; i < c; i++) {
      const bid = stA.biomeId[i];
      const passable = bid !== 0 && bid !== 6;
      const p = i * 4;
      if (!passable) {
        data[p] = 28;
        data[p + 1] = 32;
        data[p + 2] = 40;
        data[p + 3] = 255;
      } else {
        const t = 0.5 + 0.5 * (vals[i] / maxAbs);
        const rgb = rampDiff(t);
        data[p] = rgb[0];
        data[p + 1] = rgb[1];
        data[p + 2] = rgb[2];
        data[p + 3] = 255;
      }
    }
    this._offCtx.putImageData(this._imgData, 0, 0);

    const { cellPx, originX, originY, mapW, mapH } = camera.getTransform(cw, ch, w, h);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this._offCanvas, originX, originY, mapW, mapH);
    ctx.restore();

    ctx.strokeStyle = "#30363d";
    ctx.lineWidth = 1;
    ctx.strokeRect(originX - 0.5, originY - 0.5, mapW + 1, mapH + 1);

    if (camera.hoverCell) {
      const hx = camera.hoverCell.x;
      const hy = camera.hoverCell.y;
      if (hx >= 0 && hx < w && hy >= 0 && hy < h) {
        ctx.save();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(originX + hx * cellPx, originY + hy * cellPx, cellPx, cellPx);
        ctx.restore();
      }
    }

    return { maxAbs };
  }
}
