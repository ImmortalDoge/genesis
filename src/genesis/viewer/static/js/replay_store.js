/**
 * ReplayDataSource (v0.2): loads compact GNS2/GNR2/GNF2 + GND2/JSONL replay from local HTTP server,
 * exposes zero-copy TypedArray frames, O(log n) trajectory search, and strict tick-based metrics alignment.
 */

import {
  decodeDecisionsBin,
  decodeDecisionsJsonl,
  decodeExtFrame,
  decodeExtReplayIndex,
  decodeFramesIndex,
  decodeRoster,
  decodeSingleFrame,
  decodeStatic,
  emptyDecisions,
} from "./binary_codec.js";
import { SimulationDataSource } from "./datasource.js";

function binarySearchUint32(arr, target) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = arr[mid];
    if (v === target) return mid;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

export class ReplayDataSource extends SimulationDataSource {
  constructor(slot) {
    super();
    this.slot = slot;
    this._meta = null;
    this._static = null;
    this._roster = null;
    this._framesIndex = null;
    this._extReplayIndex = null;
    this._decisions = emptyDecisions();
    this._metrics = null;
    this._chronicle = [];
    this._frameCache = new Map();
    this._decByAgent = new Map(); // agent_id -> Int32Array/Array of indices into _decisions
    this._trackedIds = [];
  }

  async load(onProgress) {
    const base = `/api/runs/${this.slot}`;
    const report = (msg) => { if (onProgress) onProgress(msg); };

    report(`Загрузка метаданных (${this.slot.toUpperCase()})...`);
    const metaResp = await fetch(`${base}/meta.json`);
    if (!metaResp.ok) throw new Error(`Failed to load ${base}/meta.json (${metaResp.status})`);
    this._meta = await metaResp.json();

    report(`Загрузка слоёв карты и кадров (${this.slot.toUpperCase()})...`);
    const decIsJsonl = this._meta.decisions_format === "jsonl";
    const decUrl = decIsJsonl ? `${base}/decisions.jsonl` : `${base}/decisions.bin`;

    const hasExtReplay = Boolean(this._meta?.files?.ext_replay);
    const [staticBuf, rosterBuf, framesBuf, extBuf, decResp, metricsResp, chronResp] = await Promise.all([
      fetch(`${base}/static.bin`).then((r) => { if (!r.ok) throw new Error(`static.bin: ${r.status}`); return r.arrayBuffer(); }),
      fetch(`${base}/roster.bin`).then((r) => { if (!r.ok) throw new Error(`roster.bin: ${r.status}`); return r.arrayBuffer(); }),
      fetch(`${base}/frames.bin`).then((r) => { if (!r.ok) throw new Error(`frames.bin: ${r.status}`); return r.arrayBuffer(); }),
      hasExtReplay
        ? fetch(`${base}/ext_replay.bin`).then((r) => (r.ok ? r.arrayBuffer() : null))
        : Promise.resolve(null),
      fetch(decUrl),
      fetch(`${base}/metrics.json`),
      fetch(`${base}/chronicle.jsonl`),
    ]);

    this._static = decodeStatic(staticBuf);
    this._roster = decodeRoster(rosterBuf);
    this._framesIndex = decodeFramesIndex(framesBuf);
    this._extReplayIndex = extBuf ? decodeExtReplayIndex(extBuf) : null;

    if (decResp.ok) {
      if (decIsJsonl) {
        this._decisions = decodeDecisionsJsonl(await decResp.text());
      } else {
        this._decisions = decodeDecisionsBin(await decResp.arrayBuffer());
      }
    } else {
      this._decisions = emptyDecisions();
    }
    this._indexDecisions();

    if (metricsResp.ok) {
      const rawMetrics = await metricsResp.json();
      this._metrics = this._normalizeMetrics(rawMetrics);
    } else {
      this._metrics = { length: 0, tick: new Int32Array(0), cols: {} };
    }

    if (chronResp.ok) {
      const txt = await chronResp.text();
      this._chronicle = txt
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => JSON.parse(s));
    } else {
      this._chronicle = [];
    }
  }

  _normalizeMetrics(raw) {
    const rawTicks = raw.tick || [];
    const n = rawTicks.length;
    const tick = new Int32Array(n);
    for (let i = 0; i < n; i++) tick[i] = rawTicks[i] ?? 0;

    const cols = {};
    for (const [k, arr] of Object.entries(raw)) {
      if (k === "tick" || !Array.isArray(arr)) continue;
      const f32 = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const v = arr[i];
        // Critical: convert null -> NaN (never 0!) so post-extinction gene lines break cleanly
        f32[i] = v === null || v === undefined ? NaN : Number(v);
      }
      cols[k] = f32;
    }
    return { length: n, tick, cols };
  }

  _indexDecisions() {
    this._decByAgent.clear();
    const d = this._decisions;
    for (let i = 0; i < d.count; i++) {
      const aid = d.agentId[i];
      let list = this._decByAgent.get(aid);
      if (!list) {
        list = [];
        this._decByAgent.set(aid, list);
      }
      list.push(i);
    }
    if (this._meta && this._meta.track_mode === "all") {
      this._trackedIds = Array.from(this._decByAgent.keys()).sort((a, b) => a - b);
    } else {
      const set = new Set(this._meta?.tracked_agent_ids || []);
      for (const aid of this._decByAgent.keys()) set.add(aid);
      this._trackedIds = Array.from(set).sort((a, b) => a - b);
    }
  }

  get meta() { return this._meta; }
  get staticLayers() { return this._static; }
  get roster() { return this._roster; }
  get frameCount() { return this._framesIndex ? this._framesIndex.nFrames : 0; }
  get metrics() { return this._metrics; }
  get chronicle() { return this._chronicle; }
  get trackedAgentIds() { return this._trackedIds; }
  get decisions() { return this._decisions; }
  get extOverlays() { return this._extReplayIndex ? this._extReplayIndex.catalog : null; }

  getTickAt(frameIdx) {
    if (!this._framesIndex || frameIdx < 0 || frameIdx >= this._framesIndex.nFrames) return 0;
    return this._framesIndex.frameTicks[frameIdx];
  }

  /**
   * Binary search for the exact or nearest-prior frame index with frameTick <= tick.
   * Returns 0 if tick < start_tick.
   */
  findFrameByTick(tick) {
    const ticks = this._framesIndex.frameTicks;
    const n = ticks.length;
    if (n === 0) return -1;
    if (tick <= ticks[0]) return 0;
    if (tick >= ticks[n - 1]) return n - 1;
    let lo = 0;
    let hi = n - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = ticks[mid];
      if (v === tick) return mid;
      if (v < tick) lo = mid + 1;
      else hi = mid - 1;
    }
    return Math.max(0, hi);
  }

  getFrame(frameIdx) {
    if (frameIdx < 0 || frameIdx >= this.frameCount) return null;
    let frame = this._frameCache.get(frameIdx);
    if (!frame) {
      frame = decodeSingleFrame(this._framesIndex, frameIdx);
      if (this._extReplayIndex && frameIdx < this._extReplayIndex.nFrames) {
        const extF = decodeExtFrame(this._extReplayIndex, frameIdx);
        if (extF && extF.tick === frame.tick) {
          frame.extGrids = extF.grids;
          frame.extAgents = extF.agents;
        } else {
          frame.extGrids = null;
          frame.extAgents = null;
        }
      } else {
        frame.extGrids = null;
        frame.extAgents = null;
      }
      if (this._frameCache.size >= 64) {
        const firstKey = this._frameCache.keys().next().value;
        this._frameCache.delete(firstKey);
      }
      this._frameCache.set(frameIdx, frame);
    }
    return frame;
  }

  findRosterIdxByAgentId(agentId) {
    return binarySearchUint32(this._roster.agentId, agentId);
  }

  findAgentPosInFrame(frame, rosterIdx) {
    if (!frame || rosterIdx < 0 || frame.nAlive === 0) return -1;
    // Invariant: frame.agents.rosterIdx is strictly ascending!
    return binarySearchUint32(frame.agents.rosterIdx, rosterIdx);
  }

  /**
   * Reconstruct trajectory up to `upToFrameIdx` via O(log n) binary search per frame (no hash maps!).
   */
  getTrajectory(agentId, upToFrameIdx, maxPoints = 30) {
    const rIdx = this.findRosterIdxByAgentId(agentId);
    if (rIdx < 0) return [];
    const pts = [];
    const startIdx = Math.max(0, upToFrameIdx - maxPoints + 1);
    for (let f = startIdx; f <= upToFrameIdx; f++) {
      const frame = this.getFrame(f);
      const pos = this.findAgentPosInFrame(frame, rIdx);
      if (pos >= 0) {
        pts.push({
          tick: frame.tick,
          x: frame.agents.x[pos],
          y: frame.agents.y[pos],
          action: frame.agents.lastAction[pos],
        });
      }
    }
    return pts;
  }

  _extractDecision(idx) {
    const d = this._decisions;
    return {
      tick: d.tick[idx],
      agentId: d.agentId[idx],
      orderIndex: d.orderIndex[idx],
      x: d.x[idx],
      y: d.y[idx],
      energy: d.energy[idx],
      foodC0: d.foodC0[idx],
      scoreC0: d.scoreC0[idx],
      uForage: d.uForage[idx],
      uMove: d.uMove[idx],
      uReproduce: d.uReproduce[idx],
      uShare: d.uShare[idx],
      uRest: d.uRest[idx],
      bestTargetScore: d.bestTargetScore[idx],
      vMem: d.vMem[idx],
      shareTargetId: d.shareTargetId[idx],
      age: d.age[idx],
      targetX: d.targetX[idx],
      targetY: d.targetY[idx],
      memX: d.memX[idx],
      memY: d.memY[idx],
      othersC0: d.othersC0[idx],
      chosenAction: d.chosenAction[idx],
      outcomeCode: d.outcomeCode[idx],
      moveDir: d.moveDir[idx],
      moveReason: d.moveReason[idx],
      heading: d.heading[idx],
      flags: d.flags[idx],
    };
  }

  getDecision(tick, agentId) {
    const list = this._decByAgent.get(agentId);
    if (!list || list.length === 0) return null;
    const dTicks = this._decisions.tick;
    let lo = 0;
    let hi = list.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = dTicks[list[mid]];
      if (v === tick) return this._extractDecision(list[mid]);
      if (v < tick) lo = mid + 1;
      else hi = mid - 1;
    }
    return null;
  }

  getDecisionHistory(agentId, centerTick, radius = 5) {
    const list = this._decByAgent.get(agentId);
    if (!list || list.length === 0) return [];
    const dTicks = this._decisions.tick;
    // Find nearest index to centerTick
    let lo = 0;
    let hi = list.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = dTicks[list[mid]];
      if (v < centerTick) lo = mid + 1;
      else hi = mid - 1;
    }
    const anchor = Math.min(list.length - 1, Math.max(0, lo));
    const from = Math.max(0, anchor - radius);
    const to = Math.min(list.length - 1, anchor + radius);
    const out = [];
    for (let i = from; i <= to; i++) out.push(this._extractDecision(list[i]));
    return out;
  }

  getAgentLastDecisionTick(agentId) {
    const list = this._decByAgent.get(agentId);
    if (!list || list.length === 0) return null;
    const lastIdx = list[list.length - 1];
    return {
      tick: this._decisions.tick[lastIdx],
      outcomeCode: this._decisions.outcomeCode[lastIdx],
    };
  }

  getMetricsAtTick(tick) {
    const m = this._metrics;
    if (!m || m.length === 0) return null;
    const ticks = m.tick;
    if (tick < ticks[0]) return null;
    let lo = 0;
    let hi = m.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = ticks[mid];
      if (v === tick) {
        const res = { tick: v };
        for (const [k, arr] of Object.entries(m.cols)) res[k] = arr[mid];
        return res;
      }
      if (v < tick) lo = mid + 1;
      else hi = mid - 1;
    }
    const idx = Math.max(0, hi);
    const res = { tick: ticks[idx] };
    for (const [k, arr] of Object.entries(m.cols)) res[k] = arr[idx];
    return res;
  }
}
