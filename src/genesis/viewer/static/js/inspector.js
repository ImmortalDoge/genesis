/**
 * Agent Inspector & ENG-07 Pre-Tick Utility AI panel.
 * Displays searchable tracked-agent list (live first, dead below), full bio/genome card for ANY agent,
 * exact pre-tick ENG-07 utility breakdown with margin marker & decision history, or copy-CLI hint for untracked agents.
 */

import {
  ACTION_NAMES,
  DIR_NAMES_8,
  MOVE_REASON_NAMES,
  OUTCOME_NAMES,
  energyMaxFromGene,
  harvestRateFromGene,
  metabolismFromGenes,
  moveBaseFromGene,
  visionRadiusFromGene,
} from "./datasource.js";

function esc(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmt(val, digits = 3) {
  return Number.isFinite(val) ? val.toFixed(digits) : "—";
}

export class AgentInspector {
  constructor(dom, callbacks) {
    this.dom = dom; // { filterInput, trackedList, trackedCount, slotSelect, body }
    this.callbacks = callbacks; // { onSelectAgent(slot, agentId), onJumpTick(tick) }
    this.selectedSlot = "a";
    this.selectedAgentId = null;
    this._filterText = "";

    this.dom.filterInput.addEventListener("input", () => {
      this._filterText = this.dom.filterInput.value.trim().toLowerCase();
      if (this._lastRenderArgs) {
        this._renderTrackedList(...this._lastRenderArgs);
      }
    });

    this.dom.slotSelect.addEventListener("change", () => {
      this.selectedSlot = this.dom.slotSelect.value;
      this.selectedAgentId = null;
      this.callbacks.onSelectAgent(this.selectedSlot, null);
    });

    this._lastRenderArgs = null;
  }

  setCompareMode(enabled) {
    if (enabled) {
      this.dom.slotSelect.classList.remove("hidden");
    } else {
      this.dom.slotSelect.classList.add("hidden");
      this.selectedSlot = "a";
    }
  }

  selectAgent(slot, agentId) {
    this.selectedSlot = slot;
    this.dom.slotSelect.value = slot;
    this.selectedAgentId = agentId;
  }

  render(source, frame) {
    if (!source || !frame) return;
    this._lastRenderArgs = [source, frame];
    this._renderTrackedList(source, frame);
    this._renderDetails(source, frame);
  }

  _renderTrackedList(source, frame) {
    const ids = source.trackedAgentIds || [];
    this.dom.trackedCount.textContent = String(ids.length);
    const listEl = this.dom.trackedList;

    if (ids.length === 0) {
      listEl.innerHTML = `<div class="empty-hint" style="padding:6px">Нет отслеживаемых агентов (--track-auto none)</div>`;
      return;
    }

    const roster = source.roster;
    const q = this._filterText;
    const rows = [];

    for (let i = 0; i < ids.length; i++) {
      const aid = ids[i];
      const rIdx = source.findRosterIdxByAgentId(aid);
      const lin = rIdx >= 0 ? roster.lineageId[rIdx] : -1;
      if (q) {
        const matchId = String(aid).includes(q);
        const matchLin = lin >= 0 && String(lin).includes(q);
        if (!matchId && !matchLin) continue;
      }
      const pos = rIdx >= 0 ? source.findAgentPosInFrame(frame, rIdx) : -1;
      const aliveNow = pos >= 0;
      const lastDec = source.getAgentLastDecisionTick(aid);
      rows.push({ aid, lin, aliveNow, lastDec });
    }

    // Live on current frame first, then dead/absent sorted by agent_id
    rows.sort((a, b) => {
      if (a.aliveNow !== b.aliveNow) return a.aliveNow ? -1 : 1;
      return a.aid - b.aid;
    });

    const maxShow = 120;
    const slice = rows.slice(0, maxShow);
    const html = slice.map((r) => {
      const selCls = this.selectedAgentId === r.aid ? " selected" : "";
      const dotCls = r.aliveNow ? "dot-live" : "dot-dead";
      let statusTxt = "жив";
      if (!r.aliveNow) {
        if (r.lastDec && (r.lastDec.outcomeCode === 4 || r.lastDec.outcomeCode === 5)) {
          statusTxt = `умер t=${r.lastDec.tick}`;
        } else {
          statusTxt = "не в кадре";
        }
      }
      return `<div class="tracked-row${selCls}" data-aid="${r.aid}">
        <span><span class="dot ${dotCls}"></span>#${r.aid} <span class="muted">L${r.lin >= 0 ? r.lin : "?"}</span></span>
        <span class="muted">${esc(statusTxt)}</span>
      </div>`;
    });

    if (rows.length > maxShow) {
      html.push(`<div class="empty-hint" style="padding:4px">Показаны ${maxShow} из ${rows.length} — уточните поиск</div>`);
    }

    listEl.innerHTML = html.join("");
    for (const el of listEl.querySelectorAll(".tracked-row")) {
      el.addEventListener("click", () => {
        const aid = Number(el.dataset.aid);
        this.selectedAgentId = aid;
        this.callbacks.onSelectAgent(this.selectedSlot, aid);
      });
    }
  }

  _renderDetails(source, frame) {
    const body = this.dom.body;
    const aid = this.selectedAgentId;
    if (aid === null) {
      body.innerHTML = `<div class="empty-hint">Кликните по любому агенту на карте или выберите агента из списка ENG-07 выше.</div>`;
      return;
    }

    const roster = source.roster;
    const meta = source.meta;
    const gCfg = meta.genetics;
    const rIdx = source.findRosterIdxByAgentId(aid);
    const pos = rIdx >= 0 ? source.findAgentPosInFrame(frame, rIdx) : -1;
    const aliveNow = pos >= 0;

    const dec = source.getDecision(frame.tick, aid);
    const hist = source.getDecisionHistory(aid, frame.tick, 4);
    const isTracked = hist.length > 0 || (meta.tracked_agent_ids || []).includes(aid);

    if (rIdx < 0 && !dec) {
      body.innerHTML = `<div class="empty-hint">Агент #${aid} не найден в этом реплее.</div>`;
      return;
    }

    // 1. Identity & State card
    const lid = rIdx >= 0 ? roster.lineageId[rIdx] : "?";
    const pid = rIdx >= 0 ? roster.parentId[rIdx] : -1;
    const gen = rIdx >= 0 ? roster.generation[rIdx] : "?";
    const bTick = rIdx >= 0 ? roster.birthTick[rIdx] : "?";
    const bBiomeIdx = rIdx >= 0 ? roster.birthBiome[rIdx] : -1;
    const biomeNames = meta.map?.biome_names || [];
    const bBiomeName = bBiomeIdx >= 0 ? (biomeNames[bBiomeIdx] || String(bBiomeIdx)) : "?";

    let parentLabel = pid < 0 ? "основатель (-1)" : `#${pid}`;
    if (pid >= 0) {
      const pRidx = source.findRosterIdxByAgentId(pid);
      if (pRidx < 0) parentLabel += " (вне кадров)";
    }

    let gV = 0.5, gS = 0.5, gM = 0.5, gN0 = 0.5, gN1 = 0.5;
    if (rIdx >= 0) {
      gV = roster.genomeQ[0][rIdx] / 65535.0;
      gS = roster.genomeQ[1][rIdx] / 65535.0;
      gM = roster.genomeQ[2][rIdx] / 65535.0;
      gN0 = roster.genomeQ[3][rIdx] / 65535.0;
      gN1 = roster.genomeQ[4][rIdx] / 65535.0;
    }
    const rCont = visionRadiusFromGene(gV, gCfg);
    const eMax = energyMaxFromGene(gS, gCfg);
    const moveBase = moveBaseFromGene(gM, gCfg);
    const harvRate = harvestRateFromGene(gM, gCfg);
    const metCost = metabolismFromGenes(gV, gS, gCfg);

    let stateRows = "";
    if (aliveNow) {
      const ag = frame.agents;
      const e = ag.energy[pos];
      const age = ag.age[pos];
      const ax = ag.x[pos];
      const ay = ag.y[pos];
      const hdg = ag.heading[pos];
      const hdgName = hdg >= 0 && hdg < 8 ? `${DIR_NAMES_8[hdg]} (${hdg})` : "нет";
      const actName = ACTION_NAMES[ag.lastAction[pos]] || String(ag.lastAction[pos]);
      const mx = ag.memX[pos];
      const my = ag.memY[pos];
      const memTxt = mx >= 0 ? `(${mx}, ${my}) F=${ag.memFood[pos].toFixed(2)} @t${ag.memTick[pos]}` : "пусто";
      const compId = source.staticLayers.componentId[ay * source.staticLayers.width + ax];
      const zoneTag = compId > 1 ? `Остров #${compId}` : "Материк";

      stateRows = `
        <span class="kv-k">Статус</span><span class="kv-v"><span class="badge badge-ok">жив (${esc(zoneTag)})</span></span>
        <span class="kv-k">Позиция / Heading</span><span class="kv-v">(${ax}, ${ay}) / ${esc(hdgName)}</span>
        <span class="kv-k">Энергия / E_max</span><span class="kv-v">${e.toFixed(2)} / ${eMax.toFixed(1)} (${((100 * e) / eMax).toFixed(0)}%)</span>
        <span class="kv-k">Возраст</span><span class="kv-v">${age} тик.</span>
        <span class="kv-k">Последнее действие</span><span class="kv-v">${esc(actName)}</span>
        <span class="kv-k">Память</span><span class="kv-v">${esc(memTxt)}</span>
      `;
    } else {
      const lastDec = source.getAgentLastDecisionTick(aid);
      let deadReason = "не в текущем кадре";
      if (lastDec && lastDec.outcomeCode === 4) deadReason = `умер от голода @t${lastDec.tick}`;
      else if (lastDec && lastDec.outcomeCode === 5) deadReason = `умер от старости @t${lastDec.tick}`;
      stateRows = `<span class="kv-k">Статус</span><span class="kv-v"><span class="badge badge-dead">${esc(deadReason)}</span></span>`;
    }

    const identityCard = `
      <div class="info-card">
        <div class="section-title"><span>Агент #${aid}</span><span class="muted">L${lid} · G${gen}</span></div>
        <div class="kv-grid">
          ${stateRows}
          <span class="kv-k">Родитель</span><span class="kv-v">${esc(parentLabel)}</span>
          <span class="kv-k">Рождён</span><span class="kv-v">t=${bTick} (${esc(bBiomeName)})</span>
        </div>
      </div>
    `;

    const genomeCard = `
      <div class="info-card">
        <div class="section-title"><span>Геном (сырой → физический)</span></div>
        <div class="kv-grid">
          <span class="kv-k">vision (g0)</span><span class="kv-v">${gV.toFixed(3)} → R=${rCont.toFixed(2)} кл.</span>
          <span class="kv-k">storage (g1)</span><span class="kv-v">${gS.toFixed(3)} → E_max=${eMax.toFixed(1)}</span>
          <span class="kv-k">mobility (g2)</span><span class="kv-v">${gM.toFixed(3)} → шаг ${moveBase.toFixed(2)} / сбор ${harvRate.toFixed(2)}</span>
          <span class="kv-k">neutral_0 / 1</span><span class="kv-v">${gN0.toFixed(3)} / ${gN1.toFixed(3)}</span>
          <span class="kv-k">Метаболизм</span><span class="kv-v">${metCost.toFixed(3)} ед./тик</span>
        </div>
      </div>
    `;

    // 2. Utility AI (ENG-07) card
    let utilityCard = "";
    if (!isTracked) {
      const cliCmd = `genesis run --config config.yaml --record-replay --track-agents ${aid} --out runs/inspect_${aid}`;
      utilityCard = `
        <div class="info-card">
          <div class="section-title"><span>Utility AI (ENG-07)</span></div>
          <div class="cli-hint-box">
            Агент #${aid} не входил в <code>tracked_agent_ids</code> — пред-тиковые полезности не записывались (пост-тиковые оценки отключены для научной точности).
            <code class="cli-cmd" id="copy-cli-cmd">${esc(cliCmd)}</code>
            <button class="btn btn-sm" id="btn-copy-cli">Копировать CLI-команду</button>
          </div>
        </div>
      `;
    } else if (!dec) {
      utilityCard = `
        <div class="info-card">
          <div class="section-title"><span>Utility AI (ENG-07)</span><span class="muted">t=${frame.tick}</span></div>
          <div class="empty-hint" style="padding:6px">
            На тике ${frame.tick} нет пред-тиковой записи (тик старта или агент ещё не родился / уже умер).
          </div>
          ${this._renderHistoryTable(hist, frame.tick)}
        </div>
      `;
    } else if (dec.outcomeCode === 4 || dec.outcomeCode === 5) {
      const reason = dec.outcomeCode === 4 ? "Голодная смерть (фаза 3)" : "Смерть от старения Гомперца (фаза 3)";
      utilityCard = `
        <div class="info-card">
          <div class="section-title"><span>Utility AI (ENG-07)</span><span class="badge badge-dead">t=${dec.tick}</span></div>
          <div class="kv-grid">
            <span class="kv-k">Исход</span><span class="kv-v">${esc(reason)}</span>
            <span class="kv-k">Энергия до обнуления</span><span class="kv-v">${fmt(dec.energy, 3)} (met≈${metCost.toFixed(3)})</span>
            <span class="kv-k">Возраст / Позиция</span><span class="kv-v">${dec.age} / (${dec.x}, ${dec.y})</span>
            <span class="kv-k">food_c0 / others_c0</span><span class="kv-v">${fmt(dec.foodC0, 2)} / ${dec.othersC0}</span>
          </div>
          ${this._renderHistoryTable(hist, frame.tick)}
        </div>
      `;
    } else {
      const uList = [
        { label: "FORAGE", code: 0, val: dec.uForage, color: "#3fb950" },
        { label: "MOVE", code: 1, val: dec.uMove, color: "#58a6ff" },
        { label: "REPRO", code: 2, val: dec.uReproduce, color: "#d26eff" },
        { label: "REST", code: 3, val: dec.uRest, color: "#8b949e" },
      ];
      const finiteVals = uList.map((u) => u.val).filter(Number.isFinite);
      if (Number.isFinite(dec.scoreC0)) finiteVals.push(dec.scoreC0);
      const maxU = Math.max(0.05, ...finiteVals.map((v) => Math.abs(v)));
      const marginThr = Number.isFinite(dec.scoreC0) ? dec.scoreC0 + (meta.decision?.margin ?? 0.01) : NaN;
      const marginPct = Number.isFinite(marginThr) ? Math.min(100, Math.max(0, (marginThr / maxU) * 100)) : null;

      const barsHtml = uList.map((u) => {
        const ok = Number.isFinite(u.val);
        const pct = ok ? Math.min(100, Math.max(0, (Math.max(0, u.val) / maxU) * 100)) : 0;
        const chosenCls = dec.chosenAction === u.code ? " u-bar-chosen" : "";
        const markHtml = u.code === 1 && marginPct !== null
          ? `<div class="u-bar-margin-mark" style="left:${marginPct.toFixed(1)}%" title="score_c0 + margin"></div>`
          : "";
        return `<div class="u-bar-row">
          <span${dec.chosenAction === u.code ? ' style="color:#fff;font-weight:700"' : ' class="muted"'}>${u.label}</span>
          <div class="u-bar-track${chosenCls}">
            <div class="u-bar-fill" style="width:${pct.toFixed(1)}%;background:${u.color}"></div>
            ${markHtml}
          </div>
          <span style="text-align:right">${ok ? u.val.toFixed(4) : "−∞"}</span>
        </div>`;
      }).join("");

      const reasonTxt = MOVE_REASON_NAMES[dec.moveReason] || String(dec.moveReason);
      const outcomeTxt = OUTCOME_NAMES[dec.outcomeCode] || String(dec.outcomeCode);
      const targetTxt = dec.targetX >= 0 ? `(${dec.targetX}, ${dec.targetY})` : "—";
      const dirTxt = dec.moveDir >= 0 ? `${DIR_NAMES_8[dec.moveDir]} (${dec.moveDir})` : "—";
      const memTxt = dec.memX >= 0 ? `(${dec.memX}, ${dec.memY}) V=${fmt(dec.vMem, 2)}` : "пусто";

      utilityCard = `
        <div class="info-card">
          <div class="section-title"><span>Utility AI (истинный пред-тик, ENG-07)</span><span class="muted">t=${dec.tick}</span></div>
          ${barsHtml}
          <div class="kv-grid" style="margin-top:6px">
            <span class="kv-k">Исход / порядок хода</span><span class="kv-v">${esc(outcomeTxt)} (#${dec.orderIndex})</span>
            <span class="kv-k">Pre-pos / Pre-E</span><span class="kv-v">(${dec.x}, ${dec.y}) / ${fmt(dec.energy, 2)}</span>
            <span class="kv-k">food_c0 / others_c0</span><span class="kv-v">${fmt(dec.foodC0, 2)} / ${dec.othersC0}</span>
            <span class="kv-k">score_c0 / best_score</span><span class="kv-v">${fmt(dec.scoreC0, 4)} / ${fmt(dec.bestTargetScore, 4)}</span>
            <span class="kv-k">MOVE reason / dir</span><span class="kv-v">${esc(reasonTxt)} / ${esc(dirTxt)}</span>
            <span class="kv-k">Цель / Память</span><span class="kv-v">${esc(targetTxt)} / ${esc(memTxt)}</span>
          </div>
          ${this._renderHistoryTable(hist, frame.tick)}
        </div>
      `;
    }

    body.innerHTML = identityCard + genomeCard + utilityCard;

    const copyBtn = body.querySelector("#btn-copy-cli");
    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        const txt = body.querySelector("#copy-cli-cmd")?.textContent || "";
        if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
        copyBtn.textContent = "Скопировано!";
        setTimeout(() => { copyBtn.textContent = "Копировать CLI-команду"; }, 1400);
      });
    }

    for (const tr of body.querySelectorAll("tr[data-tick]")) {
      tr.addEventListener("click", () => {
        this.callbacks.onJumpTick(Number(tr.dataset.tick));
      });
    }
  }

  _renderHistoryTable(hist, curTick) {
    if (!hist || hist.length === 0) return "";
    const rows = hist.map((d) => {
      const cls = d.tick === curTick ? ' class="cur-tick"' : "";
      const out = OUTCOME_NAMES[d.outcomeCode] || "?";
      return `<tr${cls} data-tick="${d.tick}">
        <td>t${d.tick}</td>
        <td>(${d.x},${d.y})</td>
        <td>${fmt(d.energy, 1)}</td>
        <td>${esc(out)}</td>
      </tr>`;
    }).join("");
    return `
      <table class="history-table">
        <thead><tr><th>Тик</th><th>Поз.</th><th>E</th><th>Исход</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }
}
