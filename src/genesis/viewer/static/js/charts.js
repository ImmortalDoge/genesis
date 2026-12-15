/**
 * Synchronous Canvas 2D sparkline mini-charts:
 *  1. Population (n_alive) & active_lineages
 *  2. Total Food & mean_delta_t (°C)
 *  3. Physical adaptive genes: R_cont, E_max, mobility
 *  4. Action shares (FORAGE / MOVE / REPRODUCE / REST)
 * Supports dual-curve A (solid) vs B (dashed) overlay, shock bands, and NaN breaks.
 */

import { energyMaxFromGene, visionRadiusFromGene } from "./datasource.js";

function prepCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.floor(rect.width));
  const h = Math.max(10, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawShockBands(ctx, events, minTick, maxTick, padL, plotW, padT, plotH) {
  if (!events || events.length === 0 || maxTick <= minTick) return;
  const span = maxTick - minTick;
  for (const ev of events) {
    const t0 = Math.max(minTick, ev.start_tick);
    const isOneShot =
      ev.type === "blight" ||
      ev.type === "migration" ||
      (typeof ev.type === "string" && ev.type.startsWith("ext:") && Number(ev.duration || 1) <= 1);
    let t1;
    if (isOneShot) t1 = t0 + Math.max(1, span * 0.008);
    else if (ev.params?.permanent) t1 = maxTick;
    else t1 = Math.min(maxTick, ev.start_tick + ev.duration + Number(ev.params?.recovery_ticks || 0));
    if (t1 < minTick || t0 > maxTick) continue;
    const x0 = padL + ((t0 - minTick) / span) * plotW;
    const x1 = padL + ((t1 - minTick) / span) * plotW;
    ctx.fillStyle =
      ev.type === "climate_shift"
        ? "rgba(188, 140, 255, 0.14)"
        : ev.type === "blight"
          ? "rgba(248, 81, 73, 0.25)"
          : ev.type === "migration"
            ? "rgba(57, 197, 207, 0.28)"
            : (typeof ev.type === "string" && ev.type.startsWith("ext:"))
              ? "rgba(255, 59, 92, 0.26)"
              : "rgba(240, 136, 62, 0.14)";
    ctx.fillRect(x0, padT, Math.max(2, x1 - x0), plotH);
  }
}

function drawLineSeries(ctx, ticks, vals, minTick, maxTick, yMin, yMax, padL, plotW, padT, plotH, color, dashed = false) {
  if (!ticks || !vals || ticks.length === 0 || maxTick <= minTick) return;
  const xSpan = maxTick - minTick;
  const ySpan = Math.max(1e-6, yMax - yMin);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = dashed ? 1.3 : 1.6;
  if (dashed) ctx.setLineDash([4, 3]);

  let penDown = false;
  ctx.beginPath();
  for (let i = 0; i < ticks.length; i++) {
    const v = vals[i];
    if (!Number.isFinite(v)) {
      if (penDown) {
        ctx.stroke();
        ctx.beginPath();
        penDown = false;
      }
      continue;
    }
    const x = padL + ((ticks[i] - minTick) / xSpan) * plotW;
    const y = padT + plotH - ((v - yMin) / ySpan) * plotH;
    if (!penDown) {
      ctx.moveTo(x, y);
      penDown = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  if (penDown) ctx.stroke();
  ctx.restore();
}

function seriesMinMax(arrays) {
  let mn = Infinity;
  let mx = -Infinity;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
  }
  if (!Number.isFinite(mn)) return [0, 1];
  if (mx - mn < 1e-6) return [mn - 0.5, mx + 0.5];
  return [mn, mx];
}

export class ChartsRenderer {
  constructor(canvases) {
    this.canvases = canvases; // { pop, food, genes, actions }
  }

  render(sourceA, sourceB, currentTick, minTick, maxTick) {
    if (!sourceA) return;
    this._renderPop(sourceA, sourceB, currentTick, minTick, maxTick);
    this._renderFood(sourceA, sourceB, currentTick, minTick, maxTick);
    this._renderGenes(sourceA, sourceB, currentTick, minTick, maxTick);
    this._renderActions(sourceA, sourceB, currentTick, minTick, maxTick);
  }

  _drawFrameAndCursor(ctx, w, h, currentTick, minTick, maxTick, labelTop, labelBot) {
    const padL = 34;
    const padR = 6;
    const padT = 5;
    const padB = 5;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, w, h);

    // Subtle horizontal grid
    ctx.strokeStyle = "rgba(48,54,61,0.5)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL + plotW, padT);
    ctx.moveTo(padL, padT + plotH * 0.5);
    ctx.lineTo(padL + plotW, padT + plotH * 0.5);
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = "#8b949e";
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(labelTop, padL - 3, padT + 8);
    ctx.fillText(labelBot, padL - 3, padT + plotH);

    return { padL, padR, padT, padB, plotW, plotH };
  }

  _drawPlayhead(ctx, currentTick, minTick, maxTick, padL, plotW, padT, plotH) {
    if (maxTick <= minTick) return;
    const x = padL + (Math.max(minTick, Math.min(maxTick, currentTick)) - minTick) / (maxTick - minTick) * plotW;
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  _renderPop(srcA, srcB, curTick, minTick, maxTick) {
    const { ctx, w, h } = prepCanvas(this.canvases.pop);
    const mA = srcA.metrics;
    const mB = srcB?.metrics;
    const [, maxPop] = seriesMinMax([mA?.cols.n_alive, mB?.cols.n_alive]);
    const yMax = Math.max(10, Math.ceil(maxPop * 1.08));
    const { padL, plotW, padT, plotH } = this._drawFrameAndCursor(ctx, w, h, curTick, minTick, maxTick, String(yMax), "0");

    drawShockBands(ctx, srcA.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);
    if (srcB) drawShockBands(ctx, srcB.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);

    drawLineSeries(ctx, mA.tick, mA.cols.n_alive, minTick, maxTick, 0, yMax, padL, plotW, padT, plotH, "#58a6ff", false);
    drawLineSeries(ctx, mA.tick, mA.cols.active_lineages, minTick, maxTick, 0, yMax, padL, plotW, padT, plotH, "#bc8cff", false);
    if (mB) {
      drawLineSeries(ctx, mB.tick, mB.cols.n_alive, minTick, maxTick, 0, yMax, padL, plotW, padT, plotH, "#f0883e", true);
    }
    this._drawPlayhead(ctx, curTick, minTick, maxTick, padL, plotW, padT, plotH);
  }

  _renderFood(srcA, srcB, curTick, minTick, maxTick) {
    const { ctx, w, h } = prepCanvas(this.canvases.food);
    const mA = srcA.metrics;
    const mB = srcB?.metrics;
    const [, maxFood] = seriesMinMax([mA?.cols.total_food, mB?.cols.total_food]);
    const yMax = Math.max(10, maxFood * 1.08);
    const lbl = yMax >= 1000 ? `${(yMax / 1000).toFixed(1)}k` : yMax.toFixed(0);
    const { padL, plotW, padT, plotH } = this._drawFrameAndCursor(ctx, w, h, curTick, minTick, maxTick, lbl, "0");

    drawShockBands(ctx, srcA.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);
    if (srcB) drawShockBands(ctx, srcB.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);

    drawLineSeries(ctx, mA.tick, mA.cols.total_food, minTick, maxTick, 0, yMax, padL, plotW, padT, plotH, "#3fb950", false);
    if (mB) {
      drawLineSeries(ctx, mB.tick, mB.cols.total_food, minTick, maxTick, 0, yMax, padL, plotW, padT, plotH, "#f0883e", true);
    }
    // Secondary overlay for mean_delta_t if non-zero
    const [dtMin, dtMax] = seriesMinMax([mA?.cols.mean_delta_t, mB?.cols.mean_delta_t]);
    if (Math.abs(dtMin) > 0.01 || Math.abs(dtMax) > 0.01) {
      const bound = Math.max(Math.abs(dtMin), Math.abs(dtMax), 1.0);
      drawLineSeries(ctx, mA.tick, mA.cols.mean_delta_t, minTick, maxTick, -bound, bound, padL, plotW, padT, plotH, "#ff7b72", false);
      if (mB) {
        drawLineSeries(ctx, mB.tick, mB.cols.mean_delta_t, minTick, maxTick, -bound, bound, padL, plotW, padT, plotH, "#ff7b72", true);
      }
    }
    this._drawPlayhead(ctx, curTick, minTick, maxTick, padL, plotW, padT, plotH);
  }

  _renderGenes(srcA, srcB, curTick, minTick, maxTick) {
    const { ctx, w, h } = prepCanvas(this.canvases.genes);
    const { padL, plotW, padT, plotH } = this._drawFrameAndCursor(ctx, w, h, curTick, minTick, maxTick, "1.0", "0.0");

    const mA = srcA.metrics;
    const mB = srcB?.metrics;
    drawShockBands(ctx, srcA.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);
    if (srcB) drawShockBands(ctx, srcB.meta.interventions, minTick, maxTick, padL, plotW, padT, plotH);

    // Normalized [0..1] scale plots R_cont, E_max, and mobility cleanly together; annotate physical values at curTick
    drawLineSeries(ctx, mA.tick, mA.cols.mean_vision, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#58a6ff", false);
    drawLineSeries(ctx, mA.tick, mA.cols.mean_storage, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#3fb950", false);
    drawLineSeries(ctx, mA.tick, mA.cols.mean_mobility, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#d29922", false);
    if (mA.cols.mean_repro_strategy) {
      drawLineSeries(ctx, mA.tick, mA.cols.mean_repro_strategy, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#d26eff", false);
    }
    if (mA.cols.mean_sociality) {
      drawLineSeries(ctx, mA.tick, mA.cols.mean_sociality, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#f778ba", false);
    }
    if (mA.cols.mean_inbreeding_f) {
      drawLineSeries(ctx, mA.tick, mA.cols.mean_inbreeding_f, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#f85149", false);
    }
    if (mB) {
      drawLineSeries(ctx, mB.tick, mB.cols.mean_vision, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#58a6ff", true);
      drawLineSeries(ctx, mB.tick, mB.cols.mean_storage, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#3fb950", true);
      drawLineSeries(ctx, mB.tick, mB.cols.mean_mobility, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#d29922", true);
      if (mB.cols.mean_repro_strategy) {
        drawLineSeries(ctx, mB.tick, mB.cols.mean_repro_strategy, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#d26eff", true);
      }
      if (mB.cols.mean_sociality) {
        drawLineSeries(ctx, mB.tick, mB.cols.mean_sociality, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#f778ba", true);
      }
      if (mB.cols.mean_inbreeding_f) {
        drawLineSeries(ctx, mB.tick, mB.cols.mean_inbreeding_f, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#f85149", true);
      }
    }

    // Current physical units readout in corner
    const rowA = srcA.getMetricsAtTick(curTick);
    if (rowA && Number.isFinite(rowA.mean_vision)) {
      const g = srcA.meta.genetics;
      const rCont = visionRadiusFromGene(rowA.mean_vision, g).toFixed(2);
      const eMax = energyMaxFromGene(rowA.mean_storage, g).toFixed(1);
      const mob = rowA.mean_mobility.toFixed(2);
      ctx.fillStyle = "rgba(13,17,23,0.75)";
      ctx.fillRect(padL + 2, padT + 1, 160, 12);
      ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillStyle = "#58a6ff"; ctx.fillText(`R=${rCont}`, padL + 4, padT + 10);
      ctx.fillStyle = "#3fb950"; ctx.fillText(`E=${eMax}`, padL + 56, padT + 10);
      ctx.fillStyle = "#d29922"; ctx.fillText(`m=${mob}`, padL + 110, padT + 10);
    }

    this._drawPlayhead(ctx, curTick, minTick, maxTick, padL, plotW, padT, plotH);
  }

  _renderActions(srcA, srcB, curTick, minTick, maxTick) {
    const { ctx, w, h } = prepCanvas(this.canvases.actions);
    const { padL, plotW, padT, plotH } = this._drawFrameAndCursor(ctx, w, h, curTick, minTick, maxTick, "100%", "0%");

    const computeShares = (m) => {
      if (!m || m.length === 0) return null;
      const n = m.length;
      const f = new Float32Array(n);
      const mv = new Float32Array(n);
      const rp = new Float32Array(n);
      const sh = new Float32Array(n);
      const rs = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const af = m.cols.act_forage?.[i] || 0;
        const am = m.cols.act_move?.[i] || 0;
        const ar = m.cols.act_reproduce?.[i] || 0;
        const ash = m.cols.act_share?.[i] || 0;
        const ast = m.cols.act_rest?.[i] || 0;
        const tot = af + am + ar + ash + ast;
        if (tot > 0) {
          f[i] = af / tot;
          mv[i] = am / tot;
          rp[i] = ar / tot;
          sh[i] = ash / tot;
          rs[i] = ast / tot;
        } else {
          f[i] = NaN; mv[i] = NaN; rp[i] = NaN; sh[i] = NaN; rs[i] = NaN;
        }
      }
      return { f, mv, rp, sh, rs };
    };

    const sA = computeShares(srcA.metrics);
    if (sA) {
      drawLineSeries(ctx, srcA.metrics.tick, sA.f, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#3fb950", false);
      drawLineSeries(ctx, srcA.metrics.tick, sA.mv, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#58a6ff", false);
      drawLineSeries(ctx, srcA.metrics.tick, sA.rp, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#d26eff", false);
      drawLineSeries(ctx, srcA.metrics.tick, sA.sh, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#f778ba", false);
      drawLineSeries(ctx, srcA.metrics.tick, sA.rs, minTick, maxTick, 0, 1, padL, plotW, padT, plotH, "#8b949e", false);
    }
    this._drawPlayhead(ctx, curTick, minTick, maxTick, padL, plotW, padT, plotH);
  }
}
