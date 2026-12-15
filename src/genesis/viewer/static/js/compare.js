/**
 * Side-by-Side A/B Comparison Coordinator:
 * - Builds unified sorted tick timeline across Branch A and Branch B
 * - Computes live B - A deltas (Δpop, Δfood, Δlineages, Δmean_y with North/South arrow, Δphysical genes)
 * - Validates (W, H) compatibility for Diff Map and warns on differing map_seed
 */

import { energyMaxFromGene, visionRadiusFromGene } from "./datasource.js";

export function buildUnifiedTicks(srcA, srcB) {
  const set = new Set();
  for (let i = 0; i < srcA.frameCount; i++) set.add(srcA.getTickAt(i));
  if (srcB) {
    for (let i = 0; i < srcB.frameCount; i++) set.add(srcB.getTickAt(i));
  }
  return Array.from(set).sort((a, b) => a - b);
}

function meanYOfFrame(frame) {
  if (!frame || frame.nAlive === 0) return NaN;
  let sum = 0;
  const ys = frame.agents.y;
  for (let i = 0; i < frame.nAlive; i++) sum += ys[i];
  return sum / frame.nAlive;
}

function meanPhysicalGenes(source, frame) {
  if (!frame || frame.nAlive === 0) return { rCont: NaN, eMax: NaN, mob: NaN };
  const roster = source.roster;
  const gCfg = source.meta.genetics;
  const rIdxArr = frame.agents.rosterIdx;
  let sV = 0, sS = 0, sM = 0;
  for (let i = 0; i < frame.nAlive; i++) {
    const r = rIdxArr[i];
    sV += roster.genomeQ[0][r] / 65535.0;
    sS += roster.genomeQ[1][r] / 65535.0;
    sM += roster.genomeQ[2][r] / 65535.0;
  }
  const n = frame.nAlive;
  return {
    rCont: visionRadiusFromGene(sV / n, gCfg),
    eMax: energyMaxFromGene(sS / n, gCfg),
    mob: sM / n,
  };
}

function totalFoodOfFrame(frame) {
  if (!frame) return 0;
  const scale = frame.foodScale / 65535.0;
  let s = 0;
  const fq = frame.foodQ;
  for (let i = 0; i < fq.length; i++) s += fq[i];
  return s * scale;
}

function countActiveLineages(source, frame) {
  if (!frame || frame.nAlive === 0) return 0;
  const seen = new Set();
  const lid = source.roster.lineageId;
  const rIdx = frame.agents.rosterIdx;
  for (let i = 0; i < frame.nAlive; i++) seen.add(lid[rIdx[i]]);
  return seen.size;
}

function deltaSpan(val, formatted, invertColor = false) {
  if (!Number.isFinite(val)) return `<span class="delta-zero">—</span>`;
  let cls = "delta-zero";
  if (Math.abs(val) > 1e-6) {
    const positive = val > 0;
    cls = (positive !== invertColor) ? "delta-pos" : "delta-neg";
  }
  return `<span class="${cls}">${formatted}</span>`;
}

export class CompareController {
  constructor(dom) {
    this.dom = dom; // { deltaStrip, warnBadge, btnToggleDiff, selDiffMetric }
    this.diffAvailable = false;
    this.showDiff = false;
  }

  configure(srcA, srcB) {
    const stA = srcA.staticLayers;
    const stB = srcB.staticLayers;
    const sameDims = stA.width === stB.width && stA.height === stB.height;
    this.diffAvailable = sameDims;

    if (!sameDims) {
      this.showDiff = false;
      this.dom.btnToggleDiff.disabled = true;
      this.dom.btnToggleDiff.title = `Diff Map недоступен: разные размеры карт (${stA.width}×${stA.height} vs ${stB.width}×${stB.height})`;
      this.dom.warnBadge.textContent = `Разные размеры карт (${stA.width}×${stA.height} vs ${stB.width}×${stB.height})`;
      this.dom.warnBadge.classList.remove("hidden");
    } else {
      this.dom.btnToggleDiff.disabled = false;
      const warnings = [];
      const seedA = srcA.meta.seeds?.map_seed;
      const seedB = srcB.meta.seeds?.map_seed;
      if (seedA !== seedB) {
        warnings.push(`разные map_seed (${seedA} vs ${seedB})`);
      }
      const extKey = (m) => JSON.stringify(
        (m.active_extensions || [])
          .map((e) => ({ name: e.name, ext_id: e.ext_id, version: e.version, config_sha256: e.config_sha256 }))
          .sort((a, b) => a.name.localeCompare(b.name))
      );
      if (extKey(srcA.meta) !== extKey(srcB.meta)) {
        const namesA = (srcA.meta.active_extensions || []).map((e) => e.name).join(",") || "none";
        const namesB = (srcB.meta.active_extensions || []).map((e) => e.name).join(",") || "none";
        warnings.push(`разные active_extensions (A: ${namesA} vs B: ${namesB})`);
      }
      if (warnings.length > 0) {
        this.dom.warnBadge.textContent = `Внимание: ${warnings.join("; ")}`;
        this.dom.warnBadge.classList.remove("hidden");
      } else {
        this.dom.warnBadge.classList.add("hidden");
      }
    }
  }

  renderDeltas(srcA, frameA, srcB, frameB) {
    if (!frameA || !frameB) return;
    const dPop = frameB.nAlive - frameA.nAlive;
    const popPct = frameA.nAlive > 0 ? (100 * dPop) / frameA.nAlive : NaN;
    const popTxt = `${dPop >= 0 ? "+" : ""}${dPop}${Number.isFinite(popPct) ? ` (${popPct >= 0 ? "+" : ""}${popPct.toFixed(1)}%)` : ""}`;

    const fA = totalFoodOfFrame(frameA);
    const fB = totalFoodOfFrame(frameB);
    const dFoodPct = fA > 0 ? (100 * (fB - fA)) / fA : NaN;
    const foodTxt = Number.isFinite(dFoodPct) ? `${dFoodPct >= 0 ? "+" : ""}${dFoodPct.toFixed(1)}%` : "—";

    const linA = countActiveLineages(srcA, frameA);
    const linB = countActiveLineages(srcB, frameB);
    const dLin = linB - linA;

    const myA = meanYOfFrame(frameA);
    const myB = meanYOfFrame(frameB);
    const dY = myB - myA;
    let yTxt = "—";
    if (Number.isFinite(dY)) {
      const dir = Math.abs(dY) < 0.05 ? "" : dY < 0 ? " ↑ север" : " ↓ юг";
      yTxt = `${dY >= 0 ? "+" : ""}${dY.toFixed(2)}${dir}`;
    }

    const gA = meanPhysicalGenes(srcA, frameA);
    const gB = meanPhysicalGenes(srcB, frameB);
    const dR = gB.rCont - gA.rCont;
    const dE = gB.eMax - gA.eMax;
    const dM = gB.mob - gA.mob;

    this.dom.deltaStrip.innerHTML = `
      <span class="delta-item"><span class="delta-label">B − A:</span></span>
      <span class="delta-item"><span class="delta-label">Δpop</span>${deltaSpan(dPop, popTxt)}</span>
      <span class="delta-item"><span class="delta-label">Δfood</span>${deltaSpan(dFoodPct, foodTxt)}</span>
      <span class="delta-item"><span class="delta-label">Δlin</span>${deltaSpan(dLin, `${dLin >= 0 ? "+" : ""}${dLin}`)}</span>
      <span class="delta-item"><span class="delta-label">Δmean_y</span>${deltaSpan(dY, yTxt, true)}</span>
      <span class="delta-item"><span class="delta-label">ΔR_cont</span>${deltaSpan(dR, Number.isFinite(dR) ? `${dR >= 0 ? "+" : ""}${dR.toFixed(3)}` : "—")}</span>
      <span class="delta-item"><span class="delta-label">ΔE_max</span>${deltaSpan(dE, Number.isFinite(dE) ? `${dE >= 0 ? "+" : ""}${dE.toFixed(2)}` : "—")}</span>
      <span class="delta-item"><span class="delta-label">Δmob</span>${deltaSpan(dM, Number.isFinite(dM) ? `${dM >= 0 ? "+" : ""}${dM.toFixed(3)}` : "—")}</span>
    `;
  }
}
