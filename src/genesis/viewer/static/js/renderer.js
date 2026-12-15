/**
 * Pure WorldCanvasRenderer (HTML5 Canvas 2D): knows nothing about replay files or WebSockets.
 * Renders crisp offscreen ImageData terrain layers + vector overlays (rivers, event zones, agents,
 * vision circle R_cont, memory arrow, ENG-07 best_target arrow, and agent trajectory).
 */

import {
  ACTION_COLORS,
  DEFAULT_BIOME_RGB,
  INF_STATE_COLORS,
  MHC_HET_COLORS,
  energyColor,
  geneRampCss,
  lineageColor,
  rampCoolwarm,
  rampFood,
  rampMoisture,
  rampRdYlGn,
  rampTerrain,
  rampTrail,
  rampVirion,
  rampWaterDepth,
} from "./colormaps.js";
import { energyMaxFromGene, visionRadiusFromGene } from "./datasource.js";
import { VectorMapGeometry } from "./vector_map.js";

// Deterministic micro-offsets inside a cell when multiple agents occupy the same tile
const CELL_OFFSETS = [
  [0.0, 0.0],
  [0.24, -0.20],
  [-0.24, 0.20],
  [0.24, 0.22],
  [-0.24, -0.22],
  [0.0, -0.28],
  [0.0, 0.28],
  [0.28, 0.0],
  [-0.28, 0.0],
  [0.14, 0.14],
  [-0.14, -0.14],
  [0.14, -0.14],
];

export class WorldCanvasRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this._offCanvas = document.createElement("canvas");
    this._offCtx = this._offCanvas.getContext("2d");
    this._imgData = null;
    this._offW = 0;
    this._offH = 0;
    this._cellOccupancy = null;
    this._hillshadeKey = null;
    this._hillshade = null;
    this._vectorKey = null;
    this._vectorGeom = null;
  }

  _ensureVectorGeom(st, meta) {
    if (this._vectorKey === st && this._vectorGeom) return this._vectorGeom;
    this._vectorGeom = new VectorMapGeometry(st, meta);
    this._vectorKey = st;
    return this._vectorGeom;
  }

  _ensureHillshade(st) {
    if (this._hillshadeKey === st && this._hillshade) return this._hillshade;
    const w = st.width;
    const h = st.height;
    const elev = st.elevation;
    const shade = new Float32Array(w * h);

    // NW directional sunlight vector (normalized) for cartographic hillshade
    const lx = -0.64;
    const ly = -0.64;
    const lz = 0.42;
    const zScale = 3.2;

    for (let y = 0; y < h; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y < h - 1 ? y + 1 : h - 1;
      for (let x = 0; x < w; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < w - 1 ? x + 1 : w - 1;
        const dzdx = (elev[y * w + xp] - elev[y * w + xm]) * 0.5 * zScale;
        const dzdy = (elev[yp * w + x] - elev[ym * w + x]) * 0.5 * zScale;
        const nx = -dzdx;
        const ny = -dzdy;
        const nz = 1.0;
        const invLen = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
        const dot = (nx * lx + ny * ly + nz * lz) * invLen;
        // Center around 1.0 (neutral at lz = 0.42), bounded to subtle atlas shading [0.80, 1.18]
        const s = 1.0 + (dot - lz) * 0.65;
        shade[y * w + x] = s < 0.80 ? 0.80 : s > 1.18 ? 1.18 : s;
      }
    }
    this._hillshadeKey = st;
    this._hillshade = shade;
    return shade;
  }

  _ensureOffscreen(w, h) {
    if (this._offW !== w || this._offH !== h) {
      this._offW = w;
      this._offH = h;
      this._offCanvas.width = w;
      this._offCanvas.height = h;
      this._imgData = this._offCtx.createImageData(w, h);
      this._cellOccupancy = new Uint16Array(w * h);
    }
  }

  _syncCanvasDpr() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.floor(rect.width));
    const cssH = Math.max(1, Math.floor(rect.height));
    const targetW = Math.floor(cssW * dpr);
    const targetH = Math.floor(cssH * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { cw: cssW, ch: cssH };
  }

  _fillTerrainPixels(source, frame, options) {
    const st = source.staticLayers;
    const meta = source.meta;
    const w = st.width;
    const h = st.height;
    const c = w * h;
    this._ensureOffscreen(w, h);
    const data = this._imgData.data;
    const biomePalette = DEFAULT_BIOME_RGB;
    const layer = options.mapLayer || "biomes";
    const reliefShade = options.reliefShade !== false;
    const foodOverlay = Boolean(options.foodOverlay) && layer === "biomes";
    const invQ = frame.foodScale / 65535.0;
    const eSea = Math.max(0.05, Number(meta.map?.e_sea ?? 0.12));
    const shade = (layer === "biomes" && reliefShade) ? this._ensureHillshade(st) : null;

    let tMin = -5.0;
    let tMax = 35.0;
    if (layer === "temperature") {
      tMin = Infinity;
      tMax = -Infinity;
      for (let i = 0; i < c; i++) {
        const tb = st.temperatureBase[i] + (frame.deltaTQ ? frame.deltaTQ[i] * 0.01 : 0);
        if (tb < tMin) tMin = tb;
        if (tb > tMax) tMax = tb;
      }
      if (tMax - tMin < 1.0) { tMin -= 5; tMax += 5; }
    }

    for (let i = 0; i < c; i++) {
      const bid = st.biomeId[i];
      const passable = bid !== 0 && bid !== 6;
      let rgb;

      if (layer === "biomes") {
        let base;
        if (bid === 6 && reliefShade) {
          // Bathymetric water depth: deep ocean (E->0) to shallow shore / inland lake (E->e_sea)
          const depthT = Math.min(1.0, Math.max(0.0, st.elevation[i] / eSea));
          base = rampWaterDepth(depthT);
        } else {
          base = biomePalette[bid] || [128, 128, 128];
        }

        let mult = 1.0;
        if (shade && bid !== 6) {
          mult *= shade[i];
          // Subtle elevation brightness lift on high mountain barrier peaks
          if (bid === 0 && st.elevation[i] > 0.92) {
            mult *= 1.0 + (st.elevation[i] - 0.92) * 3.0;
          }
        }
        if (foodOverlay && passable) {
          const ke = frame.kEffQ ? frame.kEffQ[i] * invQ : st.kBase[i];
          const frac = ke > 0 ? Math.min(1, (frame.foodQ[i] * invQ) / ke) : 0;
          mult *= 0.58 + 0.52 * frac;
        }
        if (mult !== 1.0) {
          rgb = [
            Math.min(255, Math.max(0, Math.round(base[0] * mult))),
            Math.min(255, Math.max(0, Math.round(base[1] * mult))),
            Math.min(255, Math.max(0, Math.round(base[2] * mult))),
          ];
        } else {
          rgb = base;
        }
      } else if (layer === "food_ratio") {
        if (!passable) {
          rgb = bid === 6 ? [22, 54, 98] : [48, 48, 54];
        } else {
          const ke = frame.kEffQ ? frame.kEffQ[i] * invQ : st.kBase[i];
          const frac = ke > 0 ? (frame.foodQ[i] * invQ) / ke : 0;
          rgb = rampFood(frac);
        }
      } else if (layer === "food_raw") {
        if (!passable) {
          rgb = bid === 6 ? [22, 54, 98] : [48, 48, 54];
        } else {
          const frac = (frame.foodQ[i] * invQ) / Math.max(1.0, frame.foodScale * 0.85);
          rgb = rampFood(frac);
        }
      } else if (layer === "trail") {
        if (!passable) {
          rgb = bid === 6 ? [22, 54, 98] : [48, 48, 54];
        } else {
          const tVal = frame.trailQ ? (frame.trailQ[i] / 65535.0) * (frame.trailScale || 10.0) : 0.0;
          const frac = Math.log(1.0 + tVal) / Math.log(1.0 + (frame.trailScale || 10.0));
          rgb = rampTrail(frac);
        }
      } else if (layer === "env_virion") {
        if (!passable) {
          rgb = bid === 6 ? [22, 54, 98] : [48, 48, 54];
        } else {
          const virGrid = frame.extGrids ? frame.extGrids["virology.env_virion"] : null;
          const vVal = virGrid ? Math.max(0.0, virGrid[i]) : 0.0;
          const frac = Math.log(1.0 + vVal * 4.0) / Math.log(1.0 + 12.0);
          rgb = rampVirion(frac);
        }
      } else if (layer === "elevation") {
        rgb = rampTerrain(st.elevation[i]);
      } else if (layer === "temperature") {
        const teff = st.temperatureBase[i] + (frame.deltaTQ ? frame.deltaTQ[i] * 0.01 : 0);
        rgb = rampCoolwarm((teff - tMin) / (tMax - tMin));
      } else if (layer === "moisture") {
        if (st.riverMask[i]) {
          rgb = [0, 229, 255];
        } else if (bid === 6) {
          rgb = [22, 64, 126];
        } else {
          rgb = rampMoisture(st.moisture[i]);
        }
      } else if (layer === "climate_mr") {
        if (!passable) {
          rgb = bid === 6 ? [22, 54, 98] : [48, 48, 54];
        } else {
          const mr = frame.mRClimQ ? frame.mRClimQ[i] * 0.0001 : 1.0;
          // Center 1.0 at t=0.5 (range 0.2 .. 1.8)
          rgb = rampRdYlGn((mr - 0.2) / 1.6);
        }
      } else if (layer === "climate_dt") {
        const dt = frame.deltaTQ ? frame.deltaTQ[i] * 0.01 : 0.0;
        // Center 0°C at 0.5 (range -10 .. +10°C)
        rgb = rampCoolwarm((dt + 10.0) / 20.0);
      } else {
        rgb = biomePalette[bid] || [128, 128, 128];
      }

      const p = i * 4;
      data[p] = rgb[0];
      data[p + 1] = rgb[1];
      data[p + 2] = rgb[2];
      data[p + 3] = 255;
    }

    this._offCtx.putImageData(this._imgData, 0, 0);
  }

  _drawRiverThreads(ctx, st, originX, originY, cellPx, gw, gh) {
    const rm = st.riverMask;
    const bid = st.biomeId;
    if (!rm) return;

    ctx.save();
    ctx.strokeStyle = "rgba(74, 188, 240, 0.88)";
    ctx.fillStyle = "rgba(74, 188, 240, 0.88)";
    ctx.lineWidth = Math.max(1.25, Math.min(cellPx * 0.24, 4.0));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Connect each river cell to E, SE, S, SW neighbor river/water cells so rivers look like crisp streams
    const dirs = [
      [1, 0],
      [1, 1],
      [0, 1],
      [-1, 1],
    ];
    ctx.beginPath();
    let hasAny = false;
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        if (!rm[y * gw + x]) continue;
        hasAny = true;
        const x0 = originX + (x + 0.5) * cellPx;
        const y0 = originY + (y + 0.5) * cellPx;
        let linked = false;
        for (const [dx, dy] of dirs) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
          const nIdx = ny * gw + nx;
          if (rm[nIdx] || bid[nIdx] === 6) {
            ctx.moveTo(x0, y0);
            ctx.lineTo(originX + (nx + 0.5) * cellPx, originY + (ny + 0.5) * cellPx);
            linked = true;
          }
        }
        if (!linked) {
          // Isolated river pixel (e.g., headwater connecting only to N/W) gets a subtle dot if needed
          ctx.moveTo(x0, y0);
          ctx.lineTo(x0 + 0.01, y0);
        }
      }
    }
    if (hasAny) ctx.stroke();
    ctx.restore();
  }

  _drawEventZones(ctx, meta, frame, originX, originY, cellPx, gw, gh) {
    const events = meta.interventions || [];
    const tick = frame.tick;
    const mask = frame.activeEventMask;

    for (let idx = 0; idx < events.length; idx++) {
      const ev = events[idx];
      let active = false;
      if (idx < 16 && (mask & (1 << idx)) !== 0) {
        active = true;
      } else if (ev.type === "blight") {
        // Blight flash also triggered when tick matches or closely crosses start_tick
        active = tick === ev.start_tick;
      } else if (ev.type === "drought") {
        active = tick >= ev.start_tick && tick < ev.start_tick + ev.duration;
      } else if (ev.type === "climate_shift") {
        const perm = Boolean(ev.params?.permanent);
        const rec = Number(ev.params?.recovery_ticks || 0);
        active = tick >= ev.start_tick && (perm || tick < ev.start_tick + ev.duration + rec);
      }
      if (!active) continue;

      let stroke = "#f0883e";
      let fill = "rgba(240, 136, 62, 0.14)";
      if (ev.type === "blight") {
        stroke = "#ff4d5e";
        fill = "rgba(255, 77, 94, 0.25)";
      } else if (ev.type === "climate_shift") {
        stroke = "#bc8cff";
        fill = "rgba(188, 140, 255, 0.10)";
      }

      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.fillStyle = fill;
      ctx.lineWidth = Math.max(1.5, cellPx * 0.15);
      ctx.setLineDash([6, 4]);

      const reg = ev.region || { kind: "all" };
      if (reg.kind === "all") {
        ctx.strokeRect(originX + 1, originY + 1, gw * cellPx - 2, gh * cellPx - 2);
      } else if (reg.kind === "circle") {
        const cx = originX + (Number(reg.cx) + 0.5) * cellPx;
        const cy = originY + (Number(reg.cy) + 0.5) * cellPx;
        const r = Number(reg.radius) * cellPx;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else if (reg.kind === "rect") {
        const rx = originX + Number(reg.x0) * cellPx;
        const ry = originY + Number(reg.y0) * cellPx;
        const rw = (Number(reg.x1) - Number(reg.x0)) * cellPx;
        const rh = (Number(reg.y1) - Number(reg.y0)) * cellPx;
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
      }
      ctx.restore();
    }
  }

  _drawAgents(ctx, source, frame, options, originX, originY, cellPx, selectedAgentId) {
    const ag = frame.agents;
    const n = ag.count;
    if (n === 0) return;

    const roster = source.roster;
    const st = source.staticLayers;
    const genetics = source.meta.genetics;
    const w = st.width;
    const colorMode = options.agentColor || "lineage";
    const markIsland = Boolean(options.islandMark);
    const occ = this._cellOccupancy;
    occ.fill(0);

    const radius = Math.max(1.6, Math.min(cellPx * 0.34, 8.5));
    const drawOutlines = cellPx >= 5.5;
    let selectedDraw = null;

    for (let i = 0; i < n; i++) {
      const rIdx = ag.rosterIdx[i];
      const gx = ag.x[i];
      const gy = ag.y[i];
      const cellIdx = gy * w + gx;
      const k = occ[cellIdx]++;
      const off = CELL_OFFSETS[k % CELL_OFFSETS.length];

      const sx = originX + (gx + 0.5 + off[0]) * cellPx;
      const sy = originY + (gy + 0.5 + off[1]) * cellPx;

      let fill = "#ffffff";
      if (colorMode === "lineage") {
        fill = lineageColor(roster.lineageId[rIdx]);
      } else if (colorMode === "energy") {
        const gS = roster.genomeQ[1][rIdx] / 65535.0;
        const eMax = energyMaxFromGene(gS, genetics);
        fill = energyColor(ag.energy[i] / eMax);
      } else if (colorMode === "vision") {
        fill = geneRampCss(roster.genomeQ[0][rIdx] / 65535.0);
      } else if (colorMode === "storage") {
        fill = geneRampCss(roster.genomeQ[1][rIdx] / 65535.0);
      } else if (colorMode === "mobility") {
        fill = geneRampCss(roster.genomeQ[2][rIdx] / 65535.0);
      } else if (colorMode === "repro_strategy") {
        fill = geneRampCss(roster.genomeQ[3][rIdx] / 65535.0);
      } else if (colorMode === "sociality") {
        fill = geneRampCss(roster.genomeQ[4][rIdx] / 65535.0);
      } else if (colorMode === "sex") {
        fill = roster.sex[rIdx] === 0 ? "#f778ba" : "#58a6ff";
      } else if (colorMode === "inbreeding_f") {
        fill = geneRampCss(Math.min(1, (roster.inbreedingFQ[rIdx] / 65535.0) * 2.0));
      } else if (colorMode === "n_hom") {
        fill = geneRampCss(Math.min(1, roster.nHom[rIdx] / 6.0));
      } else if (colorMode === "n_het") {
        fill = geneRampCss(Math.min(1, roster.nHet[rIdx] / 10.0));
      } else if (colorMode === "action") {
        fill = ACTION_COLORS[ag.lastAction[i]] || "#ffffff";
      } else if (colorMode === "age") {
        const maxAge = source.meta.lifecycle?.hard_max_age || 150;
        fill = geneRampCss(Math.min(1, ag.age[i] / maxAge));
      } else if (colorMode === "generation") {
        fill = geneRampCss(Math.min(1, roster.generation[rIdx] / 30.0));
      } else if (colorMode === "inf_state") {
        const infArr = frame.extAgents ? frame.extAgents["virology.inf_state"] : null;
        fill = infArr ? (INF_STATE_COLORS[infArr[i]] || "#8b949e") : "#8b949e";
      } else if (colorMode === "mhc_het") {
        const mhcArr = frame.extAgents ? frame.extAgents["virology.mhc_het"] : null;
        fill = mhcArr ? (MHC_HET_COLORS[mhcArr[i]] || "#8b949e") : "#8b949e";
      }

      const isIsland = markIsland && st.componentId[cellIdx] > 1;
      const aid = roster.agentId[rIdx];

      ctx.beginPath();
      if (isIsland) {
        // Distinct diamond shape for island-dwelling agents
        const r = radius * 1.15;
        ctx.moveTo(sx, sy - r);
        ctx.lineTo(sx + r, sy);
        ctx.lineTo(sx, sy + r);
        ctx.lineTo(sx - r, sy);
        ctx.closePath();
      } else {
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      }
      ctx.fillStyle = fill;
      ctx.fill();

      if (isIsland) {
        ctx.strokeStyle = "#ffd866";
        ctx.lineWidth = Math.max(1.0, radius * 0.35);
        ctx.stroke();
      } else if (drawOutlines) {
        ctx.strokeStyle = "rgba(0,0,0,0.65)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      if (selectedAgentId !== null && aid === selectedAgentId) {
        selectedDraw = { sx, sy, gx, gy, i, rIdx };
      }
    }

    return selectedDraw;
  }

  _drawSelectedOverlays(ctx, source, frame, sel, originX, originY, cellPx, selectedDecision, trajectory) {
    if (!sel) return;
    const { sx, sy, gx, gy, i, rIdx } = sel;
    const ag = frame.agents;
    const roster = source.roster;
    const genetics = source.meta.genetics;

    // 1. Trajectory polyline (fading trail)
    if (trajectory && trajectory.length >= 2) {
      ctx.save();
      ctx.lineWidth = Math.max(1.5, cellPx * 0.14);
      for (let t = 1; t < trajectory.length; t++) {
        const a = trajectory[t - 1];
        const b = trajectory[t];
        const alpha = 0.18 + 0.72 * (t / trajectory.length);
        ctx.strokeStyle = `rgba(255, 224, 102, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.moveTo(originX + (a.x + 0.5) * cellPx, originY + (a.y + 0.5) * cellPx);
        ctx.lineTo(originX + (b.x + 0.5) * cellPx, originY + (b.y + 0.5) * cellPx);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 2. Euclidean vision circle R_cont centered on agent cell
    const gV = roster.genomeQ[0][rIdx] / 65535.0;
    const rCont = visionRadiusFromGene(gV, genetics);
    const cx = originX + (gx + 0.5) * cellPx;
    const cy = originY + (gy + 0.5) * cellPx;

    ctx.save();
    ctx.strokeStyle = "rgba(88, 166, 255, 0.9)";
    ctx.fillStyle = "rgba(88, 166, 255, 0.08)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, rCont * cellPx, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 3. Memory target dotted arrow (mem_x, mem_y)
    const mx = ag.memX[i];
    const my = ag.memY[i];
    if (mx >= 0 && my >= 0) {
      const tx = originX + (mx + 0.5) * cellPx;
      const ty = originY + (my + 0.5) * cellPx;
      this._drawArrow(ctx, cx, cy, tx, ty, "#3fb950", [3, 3], 1.6);
    }

    // 4. ENG-07 pre-tick best_target solid arrow
    if (selectedDecision && selectedDecision.targetX >= 0 && selectedDecision.targetY >= 0) {
      const fromX = originX + (selectedDecision.x + 0.5) * cellPx;
      const fromY = originY + (selectedDecision.y + 0.5) * cellPx;
      const toX = originX + (selectedDecision.targetX + 0.5) * cellPx;
      const toY = originY + (selectedDecision.targetY + 0.5) * cellPx;
      this._drawArrow(ctx, fromX, fromY, toX, toY, "#ff7b72", [], 2.2);
    }

    // 5. Highlight ring around selected agent
    ctx.save();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(5.5, cellPx * 0.52), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  _drawArrow(ctx, x1, y1, x2, y2, color, dash, width) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const head = 7;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(ang - 0.4), y2 - head * Math.sin(ang - 0.4));
    ctx.lineTo(x2 - head * Math.cos(ang + 0.4), y2 - head * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  render(source, frame, camera, options, selectedState = null) {
    const { cw, ch } = this._syncCanvasDpr();
    const ctx = this.ctx;
    ctx.fillStyle = "#080b10";
    ctx.fillRect(0, 0, cw, ch);

    if (!source || !frame) return;
    const st = source.staticLayers;
    const gw = st.width;
    const gh = st.height;
    this._ensureOffscreen(gw, gh);
    const renderMode = options.renderMode || "vector";
    const layer = options.mapLayer || "biomes";
    const { cellPx, originX, originY, mapW, mapH } = camera.getTransform(cw, ch, gw, gh);

    if (renderMode === "vector") {
      const vGeom = this._ensureVectorGeom(st, source.meta);
      const isStaticTemp = layer === "temperature" && !frame.deltaTQ;
      const vectorLayer = isStaticTemp ? "temperature" : (layer === "temperature" ? null : layer);

      ctx.save();
      ctx.beginPath();
      ctx.rect(originX, originY, mapW, mapH);
      ctx.clip();
      ctx.translate(originX, originY);
      ctx.scale(cellPx, cellPx);

      const handledVector = vectorLayer
        ? vGeom.renderVectorTerrain(ctx, vectorLayer, {
            reliefShade: options.reliefShade !== false,
            cellPx,
          })
        : false;

      if (!handledVector) {
        // Dynamic per-tick layers (food, climate, active delta_t temperature):
        // smooth bilinear heatmap clipped cleanly inside crisp vector landmass silhouette
        this._fillTerrainPixels(source, frame, options);
        if (vGeom.hasWater && layer !== "climate_dt" && layer !== "temperature") {
          ctx.fillStyle = "#163662";
          ctx.fillRect(0, 0, gw, gh);
          ctx.save();
          ctx.clip(vGeom.landPath, "evenodd");
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(this._offCanvas, 0, 0, gw, gh);
          if (vGeom.barrierPath) {
            ctx.fillStyle = "#34363e";
            ctx.fill(vGeom.barrierPath, "evenodd");
          }
          ctx.restore();
          ctx.strokeStyle = "rgba(18, 48, 86, 0.85)";
          ctx.lineWidth = 1.3 / Math.max(1.0, cellPx);
          ctx.stroke(vGeom.landPath);
        } else {
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(this._offCanvas, 0, 0, gw, gh);
          if (vGeom.hasWater) {
            ctx.strokeStyle = "rgba(15, 22, 32, 0.55)";
            ctx.lineWidth = 1.2 / Math.max(1.0, cellPx);
            ctx.stroke(vGeom.landPath);
          }
        }
      } else if (layer === "biomes" && options.foodOverlay) {
        // Translucent dynamic food heatmap clipped inside crisp vector landmass!
        this._fillTerrainPixels(source, frame, { ...options, mapLayer: "food_ratio" });
        ctx.save();
        ctx.clip(vGeom.landPath, "evenodd");
        ctx.globalAlpha = 0.42;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(this._offCanvas, 0, 0, gw, gh);
        ctx.restore();
      }
      ctx.restore();

      ctx.strokeStyle = "#30363d";
      ctx.lineWidth = 1;
      ctx.strokeRect(originX - 0.5, originY - 0.5, mapW + 1, mapH + 1);
    } else {
      this._fillTerrainPixels(source, frame, options);

      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this._offCanvas, originX, originY, mapW, mapH);
      ctx.restore();

      // Crisp subtle map border
      ctx.strokeStyle = "#30363d";
      ctx.lineWidth = 1;
      ctx.strokeRect(originX - 0.5, originY - 0.5, mapW + 1, mapH + 1);

      // Draw thin connected river threads over lush green floodplain on biomes layer
      if (layer === "biomes") {
        this._drawRiverThreads(ctx, st, originX, originY, cellPx, gw, gh);
      }
    }

    if (options.eventZones) {
      this._drawEventZones(ctx, source.meta, frame, originX, originY, cellPx, gw, gh);
    }

    let selDraw = null;
    if (options.showAgents) {
      const selId = selectedState ? selectedState.agentId : null;
      selDraw = this._drawAgents(ctx, source, frame, options, originX, originY, cellPx, selId);
    }

    if (selDraw && selectedState) {
      this._drawSelectedOverlays(
        ctx,
        source,
        frame,
        selDraw,
        originX,
        originY,
        cellPx,
        selectedState.decision,
        selectedState.trajectory,
      );
    }

    // Synchronized hover cell crosshair
    if (camera.hoverCell) {
      const hx = camera.hoverCell.x;
      const hy = camera.hoverCell.y;
      if (hx >= 0 && hx < gw && hy >= 0 && hy < gh) {
        ctx.save();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(originX + hx * cellPx, originY + hy * cellPx, cellPx, cellPx);
        ctx.restore();
      }
    }
  }
}
