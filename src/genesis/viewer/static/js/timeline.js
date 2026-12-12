/**
 * Timeline controller: Play/Pause, ±1 step, Home/End, 1..60 FPS loop,
 * scrubber input, and Canvas-rendered Chronicle event marker pins.
 */

import { CHRONICLE_COLORS } from "./colormaps.js";

export class TimelineController {
  constructor(dom, onTickChange) {
    this.dom = dom; // { slider, pinsCanvas, btnPlay, btnPrev, btnNext, btnHome, btnEnd, fpsSlider, fpsVal, tickReadout, frameReadout }
    this.onTickChange = onTickChange;
    this.ticks = [];
    this.index = 0;
    this.playing = false;
    this.fps = Number(dom.fpsSlider.value) || 15;
    this._rafId = null;
    this._lastStepMs = 0;
    this._chronicleMarkers = [];

    this._bindEvents();
  }

  _bindEvents() {
    this.dom.btnPlay.addEventListener("click", () => this.togglePlay());
    this.dom.btnPrev.addEventListener("click", () => { this.pause(); this.step(-1); });
    this.dom.btnNext.addEventListener("click", () => { this.pause(); this.step(1); });
    this.dom.btnHome.addEventListener("click", () => { this.pause(); this.setIndex(0); });
    this.dom.btnEnd.addEventListener("click", () => { this.pause(); this.setIndex(this.ticks.length - 1); });

    this.dom.slider.addEventListener("input", () => {
      this.pause();
      this.setIndex(Number(this.dom.slider.value));
    });

    this.dom.fpsSlider.addEventListener("input", () => {
      this.fps = Number(this.dom.fpsSlider.value);
      this.dom.fpsVal.textContent = String(this.fps);
    });
  }

  setTicks(ticks, chronicleEntries = []) {
    this.ticks = ticks;
    this._chronicleMarkers = chronicleEntries;
    this.dom.slider.min = "0";
    this.dom.slider.max = String(Math.max(0, ticks.length - 1));
    this.index = 0;
    this.dom.slider.value = "0";
    this.drawPins();
    this._updateReadout();
  }

  get currentTick() {
    return this.ticks.length > 0 ? this.ticks[this.index] : 0;
  }

  get minTick() {
    return this.ticks.length > 0 ? this.ticks[0] : 0;
  }

  get maxTick() {
    return this.ticks.length > 0 ? this.ticks[this.ticks.length - 1] : 0;
  }

  setFps(val) {
    const clamped = Math.max(1, Math.min(60, Math.round(val)));
    this.fps = clamped;
    this.dom.fpsSlider.value = String(clamped);
    this.dom.fpsVal.textContent = String(clamped);
  }

  setIndex(idx) {
    if (this.ticks.length === 0) return;
    const clamped = Math.max(0, Math.min(this.ticks.length - 1, idx));
    this.index = clamped;
    this.dom.slider.value = String(clamped);
    this._updateReadout();
    this.onTickChange(this.currentTick, this.index);
  }

  jumpToTick(targetTick) {
    if (this.ticks.length === 0) return;
    let lo = 0;
    let hi = this.ticks.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (this.ticks[mid] === targetTick) {
        this.setIndex(mid);
        return;
      }
      if (this.ticks[mid] < targetTick) lo = mid + 1;
      else hi = mid - 1;
    }
    const idx = Math.max(0, Math.min(this.ticks.length - 1, lo));
    this.setIndex(idx);
  }

  step(delta) {
    this.setIndex(this.index + delta);
  }

  togglePlay() {
    if (this.playing) this.pause();
    else this.play();
  }

  play() {
    if (this.playing || this.ticks.length <= 1) return;
    if (this.index >= this.ticks.length - 1) this.setIndex(0);
    this.playing = true;
    this.dom.btnPlay.textContent = "⏸ Pause";
    this._lastStepMs = performance.now();
    const loop = (now) => {
      if (!this.playing) return;
      const interval = 1000 / Math.max(1, this.fps);
      if (now - this._lastStepMs >= interval) {
        this._lastStepMs = now;
        if (this.index < this.ticks.length - 1) {
          this.setIndex(this.index + 1);
        } else {
          this.pause();
          return;
        }
      }
      this._rafId = requestAnimationFrame(loop);
    };
    this._rafId = requestAnimationFrame(loop);
  }

  pause() {
    this.playing = false;
    this.dom.btnPlay.textContent = "▶ Play";
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  _updateReadout() {
    this.dom.tickReadout.textContent = `tick ${this.currentTick}`;
    this.dom.frameReadout.textContent = `${this.index + 1}/${this.ticks.length}`;
  }

  drawPins() {
    const canvas = this.dom.pinsCanvas;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(20, Math.floor(rect.width));
    const h = 14;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (this.ticks.length < 2 || this._chronicleMarkers.length === 0) return;
    const minT = this.minTick;
    const span = Math.max(1, this.maxTick - minT);

    for (const rec of this._chronicleMarkers) {
      if (rec.tick < minT || rec.tick > this.maxTick) continue;
      const x = 6 + ((rec.tick - minT) / span) * (w - 12);
      const col = CHRONICLE_COLORS[rec.kind] || "#8b949e";
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(x, h - 1);
      ctx.lineTo(x - 3.5, 2);
      ctx.lineTo(x + 3.5, 2);
      ctx.closePath();
      ctx.fill();
    }
  }
}
