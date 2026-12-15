/**
 * Genesis v0.2 Offline Web Viewer — main application controller.
 */

import { ChartsRenderer } from "./charts.js";
import { CHRONICLE_COLORS, DEFAULT_BIOME_RGB, rgbToCss } from "./colormaps.js";
import { CompareController, buildUnifiedTicks } from "./compare.js";
import { DiffCanvasRenderer } from "./diff_renderer.js";
import { AgentInspector } from "./inspector.js";
import { WorldCanvasRenderer } from "./renderer.js";
import { ReplayDataSource } from "./replay_store.js";
import { TimelineController } from "./timeline.js";
import { ViewportCamera } from "./viewport.js";

const MAP_LAYER_KEYS = [
  "biomes",
  "food_ratio",
  "food_raw",
  "trail",
  "elevation",
  "temperature",
  "moisture",
  "climate_mr",
  "climate_dt",
  "env_virion",
];

class ViewerApp {
  constructor() {
    this.mode = "single";
    this.srcA = null;
    this.srcB = null;
    this.camera = new ViewportCamera();
    this.renA = new WorldCanvasRenderer(document.getElementById("canvas-a"));
    this.renB = new WorldCanvasRenderer(document.getElementById("canvas-b"));
    this.renDiff = new DiffCanvasRenderer(document.getElementById("canvas-diff"));
    this.charts = new ChartsRenderer({
      pop: document.getElementById("chart-pop"),
      food: document.getElementById("chart-food"),
      genes: document.getElementById("chart-genes"),
      actions: document.getElementById("chart-actions"),
    });
    this.compare = new CompareController({
      deltaStrip: document.getElementById("delta-strip"),
      warnBadge: document.getElementById("compare-warn-badge"),
      btnToggleDiff: document.getElementById("btn-toggle-diff"),
      selDiffMetric: document.getElementById("sel-diff-metric"),
    });
    this.timeline = new TimelineController(
      {
        slider: document.getElementById("timeline-slider"),
        pinsCanvas: document.getElementById("scrubber-pins"),
        btnPlay: document.getElementById("btn-play"),
        btnPrev: document.getElementById("btn-prev"),
        btnNext: document.getElementById("btn-next"),
        btnHome: document.getElementById("btn-home"),
        btnEnd: document.getElementById("btn-end"),
        fpsSlider: document.getElementById("fps-slider"),
        fpsVal: document.getElementById("fps-val"),
        tickReadout: document.getElementById("tick-readout"),
        frameReadout: document.getElementById("frame-readout"),
      },
      () => this.renderAll(),
    );
    this.inspector = new AgentInspector(
      {
        filterInput: document.getElementById("tracked-filter"),
        trackedList: document.getElementById("tracked-list"),
        trackedCount: document.getElementById("tracked-count"),
        slotSelect: document.getElementById("sel-tracked-slot"),
        body: document.getElementById("inspector-body"),
      },
      {
        onSelectAgent: (slot, aid) => {
          this.selectedSlot = slot;
          this.selectedAgentId = aid;
          this.renderAll();
        },
        onJumpTick: (tick) => {
          this.timeline.pause();
          this.timeline.jumpToTick(tick);
        },
      },
    );

    this.selectedSlot = "a";
    this.selectedAgentId = null;
    this._lastClickCell = null;
    this._clickCycleIdx = 0;

    this.options = {
      mapLayer: "biomes",
      renderMode: "vector",
      agentColor: "lineage",
      showAgents: true,
      reliefShade: true,
      foodOverlay: false,
      eventZones: true,
      islandMark: true,
      diffMetric: "food",
    };
  }

  async init() {
    const overlay = document.getElementById("loading-overlay");
    const statusEl = document.getElementById("loading-status");
    try {
      const cfgResp = await fetch("/api/config");
      if (!cfgResp.ok) throw new Error(`/api/config HTTP ${cfgResp.status}`);
      const cfg = await cfgResp.json();
      this.mode = cfg.mode;

      this.srcA = new ReplayDataSource("a");
      await this.srcA.load((m) => { statusEl.textContent = m; });

      if (this.mode === "compare") {
        this.srcB = new ReplayDataSource("b");
        await this.srcB.load((m) => { statusEl.textContent = m; });
      }

      this._setupUI(cfg);
      this._bindControls();
      this._renderChronicle();
      this._renderLegend();

      const unifiedTicks = buildUnifiedTicks(this.srcA, this.srcB);
      const mergedChron = [
        ...this.srcA.chronicle,
        ...(this.srcB ? this.srcB.chronicle : []),
      ];
      this.timeline.setTicks(unifiedTicks, mergedChron);
      this.renderAll();
      overlay.classList.add("hidden");
    } catch (err) {
      statusEl.textContent = `Ошибка загрузки: ${err.message}`;
      console.error(err);
    }
  }

  _setupUI(cfg) {
    const titleEl = document.getElementById("run-title");
    const labelA = document.getElementById("label-a");
    const runA = cfg.runs.a;
    labelA.textContent = `A: ${runA.branch_name} (${runA.dir_name})`;

    if (this.mode === "compare" && this.srcB) {
      const runB = cfg.runs.b;
      titleEl.textContent = `${runA.dir_name} vs ${runB.dir_name}`;
      document.getElementById("label-b").textContent = `B: ${runB.branch_name} (${runB.dir_name})`;
      document.getElementById("card-b").classList.remove("hidden");
      document.getElementById("compare-controls").classList.remove("hidden");
      document.getElementById("delta-strip").classList.remove("hidden");
      document.getElementById("stage-grid").className = "stage-grid mode-compare";
      this.compare.configure(this.srcA, this.srcB);
      this.inspector.setCompareMode(true);
    } else {
      titleEl.textContent = `${runA.experiment_id} · ${runA.branch_name}`;
      document.getElementById("stage-grid").className = "stage-grid mode-single";
      this.inspector.setCompareMode(false);
    }
  }

  _bindControls() {
    const selLayer = document.getElementById("sel-map-layer");
    const selRenderMode = document.getElementById("sel-render-mode");
    const selAgent = document.getElementById("sel-agent-color");
    const chkAgents = document.getElementById("chk-show-agents");
    const chkRelief = document.getElementById("chk-relief-shade");
    const chkFoodOv = document.getElementById("chk-food-overlay");
    const chkZones = document.getElementById("chk-event-zones");
    const chkIsland = document.getElementById("chk-island-mark");
    const btnDiff = document.getElementById("btn-toggle-diff");
    const selDiff = document.getElementById("sel-diff-metric");
    const btnReset = document.getElementById("btn-reset-zoom");

    selLayer.addEventListener("change", () => {
      this.options.mapLayer = selLayer.value;
      this.renderAll();
    });
    selRenderMode.addEventListener("change", () => {
      this.options.renderMode = selRenderMode.value;
      this.renderAll();
    });
    selAgent.addEventListener("change", () => {
      this.options.agentColor = selAgent.value;
      this.renderAll();
    });
    chkAgents.addEventListener("change", () => {
      this.options.showAgents = chkAgents.checked;
      this.renderAll();
    });
    chkRelief.addEventListener("change", () => {
      this.options.reliefShade = chkRelief.checked;
      this.renderAll();
    });
    chkFoodOv.addEventListener("change", () => {
      this.options.foodOverlay = chkFoodOv.checked;
      this.renderAll();
    });
    chkZones.addEventListener("change", () => {
      this.options.eventZones = chkZones.checked;
      this.renderAll();
    });
    chkIsland.addEventListener("change", () => {
      this.options.islandMark = chkIsland.checked;
      this.renderAll();
    });
    btnReset.addEventListener("click", () => this.camera.reset());

    btnDiff.addEventListener("click", () => this._toggleDiff());
    selDiff.addEventListener("change", () => {
      this.options.diffMetric = selDiff.value;
      this.renderAll();
    });

    // Sidebar tabs
    for (const btn of document.querySelectorAll(".tab-btn")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll(".tab-btn")) b.classList.remove("active");
        for (const p of document.querySelectorAll(".tab-panel")) p.classList.remove("active");
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    }

    // Attach shared camera to canvases A, B, and Diff
    this.camera.attachCanvas(
      document.getElementById("canvas-a"),
      () => ({ gw: this.srcA.staticLayers.width, gh: this.srcA.staticLayers.height }),
      (cx, cy) => this._handleCellClick("a", cx, cy),
    );
    if (this.mode === "compare") {
      this.camera.attachCanvas(
        document.getElementById("canvas-b"),
        () => ({ gw: this.srcB.staticLayers.width, gh: this.srcB.staticLayers.height }),
        (cx, cy) => this._handleCellClick("b", cx, cy),
      );
      this.camera.attachCanvas(
        document.getElementById("canvas-diff"),
        () => ({ gw: this.srcA.staticLayers.width, gh: this.srcA.staticLayers.height }),
        null,
      );
    }

    this.camera.subscribe(() => this.renderCanvasesAndTooltips());
    window.addEventListener("resize", () => {
      this.timeline.drawPins();
      this.renderAll();
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (ev) => {
      if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT")) return;
      if (ev.code === "Space") { ev.preventDefault(); this.timeline.togglePlay(); }
      else if (ev.code === "ArrowLeft") { ev.preventDefault(); this.timeline.pause(); this.timeline.step(-1); }
      else if (ev.code === "ArrowRight") { ev.preventDefault(); this.timeline.pause(); this.timeline.step(1); }
      else if (ev.code === "Home") { ev.preventDefault(); this.timeline.pause(); this.timeline.setIndex(0); }
      else if (ev.code === "End") { ev.preventDefault(); this.timeline.pause(); this.timeline.setIndex(this.timeline.ticks.length - 1); }
      else if (ev.key === "[") { this.timeline.setFps(this.timeline.fps - 5); }
      else if (ev.key === "]") { this.timeline.setFps(this.timeline.fps + 5); }
      else if (ev.key === "r" || ev.key === "R") { this.camera.reset(); }
      else if (ev.key === "v" || ev.key === "V") {
        this.options.renderMode = this.options.renderMode === "vector" ? "grid" : "vector";
        selRenderMode.value = this.options.renderMode;
        this.renderAll();
      }
      else if (ev.key === "d" || ev.key === "D") { if (this.mode === "compare") this._toggleDiff(); }
      else if (ev.key >= "1" && ev.key <= "9") {
        const idx = Number(ev.key) - 1;
        if (MAP_LAYER_KEYS[idx]) {
          this.options.mapLayer = MAP_LAYER_KEYS[idx];
          selLayer.value = MAP_LAYER_KEYS[idx];
          this.renderAll();
        }
      }
      else if (ev.key === "0") {
        if (MAP_LAYER_KEYS[9]) {
          this.options.mapLayer = MAP_LAYER_KEYS[9];
          selLayer.value = MAP_LAYER_KEYS[9];
          this.renderAll();
        }
      }
    });
  }

  _toggleDiff() {
    if (!this.compare.diffAvailable) return;
    this.compare.showDiff = !this.compare.showDiff;
    const stage = document.getElementById("stage-grid");
    const cardDiff = document.getElementById("card-diff");
    const selDiff = document.getElementById("sel-diff-metric");
    const btnDiff = document.getElementById("btn-toggle-diff");
    if (this.compare.showDiff) {
      cardDiff.classList.remove("hidden");
      selDiff.classList.remove("hidden");
      stage.className = "stage-grid mode-compare-diff";
      btnDiff.textContent = "− Diff (D)";
    } else {
      cardDiff.classList.add("hidden");
      selDiff.classList.add("hidden");
      stage.className = "stage-grid mode-compare";
      btnDiff.textContent = "+ Diff (D)";
    }
    this.renderAll();
  }

  _handleCellClick(slot, cx, cy) {
    const src = slot === "b" && this.srcB ? this.srcB : this.srcA;
    const frameIdx = src.findFrameByTick(this.timeline.currentTick);
    const frame = src.getFrame(frameIdx);
    if (!frame || frame.nAlive === 0) return;

    // Collect all agents at (cx, cy); if none, pick nearest within 1.5 cells
    const ag = frame.agents;
    const roster = src.roster;
    const inCell = [];
    let nearestId = null;
    let nearestDist2 = 2.25;

    for (let i = 0; i < ag.count; i++) {
      const dx = ag.x[i] - cx;
      const dy = ag.y[i] - cy;
      if (dx === 0 && dy === 0) {
        inCell.push(roster.agentId[ag.rosterIdx[i]]);
      } else {
        const d2 = dx * dx + dy * dy;
        if (d2 < nearestDist2) {
          nearestDist2 = d2;
          nearestId = roster.agentId[ag.rosterIdx[i]];
        }
      }
    }

    let picked = null;
    if (inCell.length > 0) {
      const sameCell =
        this._lastClickCell &&
        this._lastClickCell.slot === slot &&
        this._lastClickCell.cx === cx &&
        this._lastClickCell.cy === cy;
      this._clickCycleIdx = sameCell ? (this._clickCycleIdx + 1) % inCell.length : 0;
      this._lastClickCell = { slot, cx, cy };
      picked = inCell[this._clickCycleIdx];
    } else if (nearestId !== null) {
      this._lastClickCell = null;
      picked = nearestId;
    }

    if (picked !== null) {
      this.selectedSlot = slot;
      this.selectedAgentId = picked;
      this.inspector.selectAgent(slot, picked);
      // Switch to inspector tab automatically
      document.querySelector('.tab-btn[data-tab="inspector"]')?.click();
      this.renderAll();
    }
  }

  _getCurrentFrames() {
    const tick = this.timeline.currentTick;
    const idxA = this.srcA.findFrameByTick(tick);
    const frameA = this.srcA.getFrame(idxA);
    let idxB = -1;
    let frameB = null;
    if (this.srcB) {
      idxB = this.srcB.findFrameByTick(tick);
      frameB = this.srcB.getFrame(idxB);
    }
    return { tick, idxA, frameA, idxB, frameB };
  }

  renderAll() {
    if (!this.srcA) return;
    const { tick, idxA, frameA, idxB, frameB } = this._getCurrentFrames();

    // Panel headers
    if (frameA) {
      const lagA = frameA.tick !== tick ? ` [кадр t=${frameA.tick}]` : "";
      document.getElementById("stats-a").textContent =
        `N=${frameA.nAlive} · S(t)=${frameA.seasonST.toFixed(2)}${lagA}`;
    }
    if (this.srcB && frameB) {
      const lagB = frameB.tick !== tick ? ` [кадр t=${frameB.tick}]` : "";
      document.getElementById("stats-b").textContent =
        `N=${frameB.nAlive} · S(t)=${frameB.seasonST.toFixed(2)}${lagB}`;
      this.compare.renderDeltas(this.srcA, frameA, this.srcB, frameB);
    }

    this.renderCanvasesAndTooltips();

    const inspSrc = this.selectedSlot === "b" && this.srcB ? this.srcB : this.srcA;
    const inspFrame = this.selectedSlot === "b" && frameB ? frameB : frameA;
    this.inspector.render(inspSrc, inspFrame);

    this.charts.render(this.srcA, this.srcB, tick, this.timeline.minTick, this.timeline.maxTick);
  }

  renderCanvasesAndTooltips() {
    if (!this.srcA) return;
    const { idxA, frameA, idxB, frameB } = this._getCurrentFrames();

    const selStateA = this._buildSelectedState("a", this.srcA, idxA, frameA);
    this.renA.render(this.srcA, frameA, this.camera, this.options, selStateA);
    this._updateTooltip("tooltip-a", this.srcA, frameA);

    if (this.mode === "compare" && this.srcB && frameB) {
      const selStateB = this._buildSelectedState("b", this.srcB, idxB, frameB);
      this.renB.render(this.srcB, frameB, this.camera, this.options, selStateB);
      this._updateTooltip("tooltip-b", this.srcB, frameB);

      if (this.compare.showDiff) {
        const res = this.renDiff.render(this.srcA, frameA, this.srcB, frameB, this.camera, this.options.diffMetric);
        if (res) {
          document.getElementById("stats-diff").textContent =
            `${this.options.diffMetric} · шкала ±${res.maxAbs.toFixed(2)}`;
        }
        this._updateDiffTooltip();
      }
    }
  }

  _buildSelectedState(slot, src, frameIdx, frame) {
    if (this.selectedAgentId === null || this.selectedSlot !== slot || !frame) return null;
    return {
      agentId: this.selectedAgentId,
      decision: src.getDecision(frame.tick, this.selectedAgentId),
      trajectory: src.getTrajectory(this.selectedAgentId, frameIdx, 30),
    };
  }

  _updateTooltip(elId, src, frame) {
    const el = document.getElementById(elId);
    const hc = this.camera.hoverCell;
    if (!hc || !src || !frame) {
      el.classList.add("hidden");
      return;
    }
    const st = src.staticLayers;
    if (hc.x < 0 || hc.y < 0 || hc.x >= st.width || hc.y >= st.height) {
      el.classList.add("hidden");
      return;
    }
    const idx = hc.y * st.width + hc.x;
    const bid = st.biomeId[idx];
    const bName = src.meta.map?.biome_names?.[bid] || String(bid);
    const invQ = frame.foodScale / 65535.0;
    const food = frame.foodQ[idx] * invQ;
    const kEff = frame.kEffQ ? frame.kEffQ[idx] * invQ : st.kBase[idx];
    const dt = frame.deltaTQ ? frame.deltaTQ[idx] * 0.01 : 0.0;
    const tEff = st.temperatureBase[idx] + dt;
    const mr = frame.mRClimQ ? frame.mRClimQ[idx] * 0.0001 : 1.0;
    const trailTxt = frame.trailQ
      ? ` | trail: ${((frame.trailQ[idx] / 65535.0) * (frame.trailScale || 10.0)).toFixed(2)}`
      : "";
    const virGrid = frame.extGrids ? frame.extGrids["virology.env_virion"] : null;
    const virTxt = virGrid ? ` | virions: ${virGrid[idx].toFixed(3)}` : "";

    let cnt = 0;
    for (let i = 0; i < frame.nAlive; i++) {
      if (frame.agents.x[i] === hc.x && frame.agents.y[i] === hc.y) cnt++;
    }
    const comp = st.componentId[idx];
    const compTxt = comp > 1 ? ` [остров #${comp}]` : comp === 1 ? " [материк]" : "";

    el.textContent =
      `(${hc.x}, ${hc.y}) ${bName}${compTxt}\n` +
      `food: ${food.toFixed(2)} / ${kEff.toFixed(2)} | agents: ${cnt}/${st.maxDensity[idx]}${trailTxt}${virTxt}\n` +
      `T: ${tEff.toFixed(1)}°C (ΔT ${dt >= 0 ? "+" : ""}${dt.toFixed(1)}) | m_r: ${mr.toFixed(2)} | elev: ${st.elevation[idx].toFixed(2)}`;
    el.classList.remove("hidden");
  }

  _updateDiffTooltip() {
    const el = document.getElementById("tooltip-diff");
    const hc = this.camera.hoverCell;
    if (!hc) { el.classList.add("hidden"); return; }
    const v = this.renDiff.getValueAt(hc.x, hc.y);
    if (!Number.isFinite(v)) { el.classList.add("hidden"); return; }
    el.textContent = `(${hc.x}, ${hc.y}) Δ${this.options.diffMetric} (B − A) = ${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
    el.classList.remove("hidden");
  }

  _renderChronicle() {
    const entries = [
      ...this.srcA.chronicle.map((r) => ({ ...r, _branch: this.mode === "compare" ? "A" : "" })),
      ...(this.srcB ? this.srcB.chronicle.map((r) => ({ ...r, _branch: "B" })) : []),
    ].sort((a, b) => a.tick - b.tick);

    document.getElementById("chronicle-count").textContent = String(entries.length);
    const list = document.getElementById("chronicle-list");
    if (entries.length === 0) {
      list.innerHTML = `<div class="empty-hint">Событий хроники нет.</div>`;
      return;
    }

    list.innerHTML = entries.map((r) => {
      const col = CHRONICLE_COLORS[r.kind] || "#8b949e";
      const br = r._branch ? `[${r._branch}] ` : "";
      let desc = r.kind;
      if (r.kind === "event_start") desc = `Старт шока: ${r.event_id}`;
      else if (r.kind === "event_end") desc = `Конец шока: ${r.event_id}`;
      else if (r.kind === "population_drop") desc = `Падение популяции: ${r.peak} → ${r.current} (−${(r.drop_frac * 100).toFixed(0)}%)`;
      else if (r.kind === "lineages_extinct") desc = `Вымерло династий: ${r.count} (ост. ${r.remaining})`;
      else if (r.kind === "pool_capacity_full") desc = `Переполнение пула (N=${r.n_alive})`;
      else if (r.kind === "world_extinct") desc = `Полное вымирание мира`;

      return `<div class="chron-item" data-tick="${r.tick}" style="border-left-color:${col}">
        <span class="chron-tick">t=${r.tick}</span>
        <span>${br}${desc}</span>
      </div>`;
    }).join("");

    for (const el of list.querySelectorAll(".chron-item")) {
      el.addEventListener("click", () => {
        this.timeline.pause();
        this.timeline.jumpToTick(Number(el.dataset.tick));
      });
    }
  }

  _renderLegend() {
    const names = this.srcA.meta.map?.biome_names || [];
    const rgb = DEFAULT_BIOME_RGB;
    const biomeRows = names.map((nm, i) => `
      <div class="legend-row">
        <span class="swatch" style="background:${rgbToCss(rgb[i] || [128, 128, 128])}"></span>
        <span class="mono">${i}: ${nm}</span>
      </div>
    `).join("");

    document.getElementById("legend-body").innerHTML = `
      <div class="section-title"><span>Биомы (7)</span></div>
      ${biomeRows}
      <div class="section-title" style="margin-top:12px"><span>Оверлеи агента</span></div>
      <div class="legend-row"><span class="swatch" style="background:#58a6ff"></span><span>Пунктирный круг — обзор R_cont</span></div>
      <div class="legend-row"><span class="swatch" style="background:#3fb950"></span><span>Пунктирная стрелка — память (mem_x, mem_y)</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ff7b72"></span><span>Сплошная стрелка — ENG-07 best_target</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ffe066"></span><span>Жёлтый ромб / шлейф — остров / траектория</span></div>
      <div class="section-title" style="margin-top:12px"><span>Расширение virology (GNE1)</span></div>
      <div class="legend-row"><span class="swatch" style="background:#3fb950"></span><span>Susceptible (S)</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ff3b5c"></span><span>Active infection (I)</span></div>
      <div class="legend-row"><span class="swatch" style="background:#d29922"></span><span>Latent infection (L)</span></div>
      <div class="section-title" style="margin-top:12px"><span>Горячие клавиши</span></div>
      <div class="kv-grid">
        <span class="kv-k">Space</span><span class="kv-v">Play / Pause</span>
        <span class="kv-k">← / →</span><span class="kv-v">Шаг ±1 кадр</span>
        <span class="kv-k">[ / ]</span><span class="kv-v">Скорость FPS ±5</span>
        <span class="kv-k">1 .. 9, 0</span><span class="kv-v">Слои карты (0 = env_virion)</span>
        <span class="kv-k">V</span><span class="kv-v">Вектор / Сетка</span>
        <span class="kv-k">D</span><span class="kv-v">Переключить Diff (A/B)</span>
        <span class="kv-k">R</span><span class="kv-v">Сбросить зум</span>
      </div>
    `;
  }
}

const app = new ViewerApp();
app.init();
