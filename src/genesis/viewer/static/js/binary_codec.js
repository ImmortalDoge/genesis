/**
 * Zero-copy Little-Endian binary decoders for GNS2 (static), GNR2 (roster),
 * GNF2 (frames), and GND2 (ENG-07 decisions) with strict alignment checks (v0.2).
 */

import { MOVE_REASON_NAMES, OUTCOME_NAMES } from "./datasource.js";

export const FRAME_FLAG_HAS_K_EFF = 1 << 0;
export const FRAME_FLAG_HAS_CLIMATE_MAPS = 1 << 1;
export const FRAME_FLAG_HAS_TRAIL = 1 << 2;

const FLAG_FORAGE_OK = 1 << 0;
const FLAG_MOVE_OK = 1 << 1;
const FLAG_REPRO_OK = 1 << 2;
const FLAG_REST_OK = 1 << 3;
const FLAG_POOL_FULL_BLOCKED = 1 << 4;
const FLAG_SHARE_OK = 1 << 5;

const CHOSEN_NAME_TO_CODE = {
  FORAGE: 0,
  MOVE: 1,
  REPRODUCE: 2,
  REST: 3,
  SHARE: 4,
  DEAD: 255,
};

const OUTCOME_NAME_TO_CODE = Object.fromEntries(OUTCOME_NAMES.map((n, i) => [n, i]));
const REASON_NAME_TO_CODE = Object.fromEntries(MOVE_REASON_NAMES.map((n, i) => [n, i]));

function readMagic(view, offset = 0) {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  );
}

function pad4Len(n) {
  return (4 - (n & 3)) & 3;
}

export function decodeStatic(buffer) {
  if (buffer.byteLength < 16) throw new Error("Truncated GNS2 static header");
  const dv = new DataView(buffer);
  const magic = readMagic(dv, 0);
  if (magic !== "GNS2") throw new Error(`Bad static magic: ${magic}`);
  const version = dv.getUint16(4, true);
  if (version !== 2) throw new Error(`Unsupported GNS2 version: ${version}`);
  const width = dv.getUint32(8, true);
  const height = dv.getUint32(12, true);
  const c = width * height;

  let off = 16;
  const elevation = new Float32Array(buffer, off, c); off += c * 4;
  const temperatureBase = new Float32Array(buffer, off, c); off += c * 4;
  const moisture = new Float32Array(buffer, off, c); off += c * 4;
  const kBase = new Float32Array(buffer, off, c); off += c * 4;
  const rBase = new Float32Array(buffer, off, c); off += c * 4;
  const componentId = new Int16Array(buffer, off, c); off += c * 2;
  const maxDensity = new Uint16Array(buffer, off, c); off += c * 2;
  const biomeId = new Uint8Array(buffer, off, c); off += c;
  const riverMask = new Uint8Array(buffer, off, c); off += c;

  return {
    width,
    height,
    elevation,
    temperatureBase,
    moisture,
    kBase,
    rBase,
    componentId,
    maxDensity,
    biomeId,
    riverMask,
  };
}

export function decodeRoster(buffer) {
  if (buffer.byteLength < 16) throw new Error("Truncated GNR2 roster header");
  const dv = new DataView(buffer);
  const magic = readMagic(dv, 0);
  if (magic !== "GNR2") throw new Error(`Bad roster magic: ${magic}`);
  const version = dv.getUint16(4, true);
  if (version !== 2) throw new Error(`Unsupported GNR2 version: ${version}`);
  const count = dv.getUint32(8, true);

  if (count === 0) {
    return {
      count: 0,
      agentId: new Uint32Array(0),
      lineageId: new Uint32Array(0),
      parentId: new Int32Array(0),
      parentAId: new Int32Array(0),
      parentBId: new Int32Array(0),
      birthTick: new Uint32Array(0),
      generation: new Uint32Array(0),
      birthX: new Int16Array(0),
      birthY: new Int16Array(0),
      genomeQ: Array.from({ length: 7 }, () => new Uint16Array(0)),
      inbreedingFQ: new Uint16Array(0),
      birthBiome: new Uint8Array(0),
      sex: new Uint8Array(0),
      nHom: new Uint8Array(0),
      nHet: new Uint8Array(0),
    };
  }

  let off = 16;
  const agentId = new Uint32Array(buffer, off, count); off += count * 4;
  const lineageId = new Uint32Array(buffer, off, count); off += count * 4;
  const parentAId = new Int32Array(buffer, off, count); off += count * 4;
  const parentBId = new Int32Array(buffer, off, count); off += count * 4;
  const birthTick = new Uint32Array(buffer, off, count); off += count * 4;
  const generation = new Uint32Array(buffer, off, count); off += count * 4;
  const birthX = new Int16Array(buffer, off, count); off += count * 2;
  const birthY = new Int16Array(buffer, off, count); off += count * 2;
  const genomeQ = [];
  for (let k = 0; k < 7; k++) {
    genomeQ.push(new Uint16Array(buffer, off, count));
    off += count * 2;
  }
  const inbreedingFQ = new Uint16Array(buffer, off, count); off += count * 2;
  const birthBiome = new Uint8Array(buffer, off, count); off += count;
  const sex = new Uint8Array(buffer, off, count); off += count;
  const nHom = new Uint8Array(buffer, off, count); off += count;
  const nHet = new Uint8Array(buffer, off, count); off += count;

  return {
    count,
    agentId,
    lineageId,
    parentId: parentAId,
    parentAId,
    parentBId,
    birthTick,
    generation,
    birthX,
    birthY,
    genomeQ,
    inbreedingFQ,
    birthBiome,
    sex,
    nHom,
    nHet,
  };
}

export function decodeFramesIndex(buffer) {
  if (buffer.byteLength < 28) throw new Error("Truncated GNF2 frames header");
  const dv = new DataView(buffer);
  const magic = readMagic(dv, 0);
  if (magic !== "GNF2") throw new Error(`Bad frames magic: ${magic}`);
  const version = dv.getUint16(4, true);
  if (version !== 2) throw new Error(`Unsupported GNF2 version: ${version}`);
  const nFrames = dv.getUint32(8, true);
  const width = dv.getUint32(12, true);
  const height = dv.getUint32(16, true);
  const foodScale = dv.getFloat32(20, true);
  const trailScale = dv.getFloat32(24, true);

  let off = 28;
  const frameTicks = new Int32Array(buffer, off, nFrames); off += nFrames * 4;
  const frameOffsets = new Uint32Array(buffer, off, nFrames); off += nFrames * 4;

  return {
    buffer,
    dv,
    nFrames,
    width,
    height,
    foodScale,
    trailScale,
    frameTicks,
    frameOffsets,
  };
}

export function decodeSingleFrame(framesIndex, frameIdx) {
  const { buffer, dv, width, height, foodScale, trailScale, frameOffsets } = framesIndex;
  const foff = frameOffsets[frameIdx];
  const tick = dv.getInt32(foff, true);
  const nAlive = dv.getUint32(foff + 4, true);
  const frameFlags = dv.getUint16(foff + 8, true);
  const activeEventMask = dv.getUint16(foff + 10, true);
  const seasonST = dv.getFloat32(foff + 12, true);

  const c = width * height;
  let pos = foff + 16;

  const foodQ = new Uint16Array(buffer, pos, c); pos += c * 2;
  let kEffQ = null;
  if (frameFlags & FRAME_FLAG_HAS_K_EFF) {
    kEffQ = new Uint16Array(buffer, pos, c); pos += c * 2;
  }
  let deltaTQ = null;
  let mRClimQ = null;
  if (frameFlags & FRAME_FLAG_HAS_CLIMATE_MAPS) {
    deltaTQ = new Int16Array(buffer, pos, c); pos += c * 2;
    mRClimQ = new Uint16Array(buffer, pos, c); pos += c * 2;
  }
  let trailQ = null;
  if (frameFlags & FRAME_FLAG_HAS_TRAIL) {
    trailQ = new Uint16Array(buffer, pos, c); pos += c * 2;
  }
  pos += pad4Len(pos - foff);

  let agents;
  if (nAlive === 0) {
    agents = {
      count: 0,
      rosterIdx: new Uint32Array(0),
      energy: new Float32Array(0),
      memFood: new Float32Array(0),
      memTick: new Int32Array(0),
      x: new Int16Array(0),
      y: new Int16Array(0),
      age: new Uint16Array(0),
      memX: new Int16Array(0),
      memY: new Int16Array(0),
      lastAction: new Uint8Array(0),
      heading: new Int8Array(0),
    };
  } else {
    const rosterIdx = new Uint32Array(buffer, pos, nAlive); pos += nAlive * 4;
    const energy = new Float32Array(buffer, pos, nAlive); pos += nAlive * 4;
    const memFood = new Float32Array(buffer, pos, nAlive); pos += nAlive * 4;
    const memTick = new Int32Array(buffer, pos, nAlive); pos += nAlive * 4;
    const x = new Int16Array(buffer, pos, nAlive); pos += nAlive * 2;
    const y = new Int16Array(buffer, pos, nAlive); pos += nAlive * 2;
    const age = new Uint16Array(buffer, pos, nAlive); pos += nAlive * 2;
    const memX = new Int16Array(buffer, pos, nAlive); pos += nAlive * 2;
    const memY = new Int16Array(buffer, pos, nAlive); pos += nAlive * 2;
    const lastAction = new Uint8Array(buffer, pos, nAlive); pos += nAlive;
    const heading = new Int8Array(buffer, pos, nAlive); pos += nAlive;
    agents = {
      count: nAlive,
      rosterIdx,
      energy,
      memFood,
      memTick,
      x,
      y,
      age,
      memX,
      memY,
      lastAction,
      heading,
    };
  }

  return {
    frameIdx,
    tick,
    nAlive,
    frameFlags,
    activeEventMask,
    seasonST,
    foodScale,
    trailScale,
    foodQ,
    kEffQ,
    deltaTQ,
    mRClimQ,
    trailQ,
    agents,
  };
}

function extDtypeItemsize(dt) {
  if (dt === "f4" || dt === "i4") return 4;
  if (dt === "u2") return 2;
  if (dt === "u1") return 1;
  throw new Error(`Unsupported GNE1 dtype: ${dt}`);
}

function makeExtTypedArray(buffer, offset, count, dt) {
  if (dt === "f4") return new Float32Array(buffer, offset, count);
  if (dt === "u1") return new Uint8Array(buffer, offset, count);
  if (dt === "i4") return new Int32Array(buffer, offset, count);
  if (dt === "u2") return new Uint16Array(buffer, offset, count);
  throw new Error(`Unsupported GNE1 dtype: ${dt}`);
}

/**
 * Decode GNE1 sidecar extension overlay index (zero-copy over ArrayBuffer).
 */
export function decodeExtReplayIndex(buffer) {
  if (buffer.byteLength < 28) throw new Error("Truncated GNE1 ext_replay header");
  const dv = new DataView(buffer);
  const magic = readMagic(dv, 0);
  if (magic !== "GNE1") throw new Error(`Bad ext_replay magic: ${magic}`);
  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error(`Unsupported GNE1 version: ${version}`);
  const nFrames = dv.getUint32(8, true);
  const width = dv.getUint32(12, true);
  const height = dv.getUint32(16, true);
  const catalogLen = dv.getUint32(20, true);

  let off = 28;
  const catPadded = catalogLen + pad4Len(catalogLen);
  if (off + catPadded > buffer.byteLength) {
    throw new Error("Truncated GNE1 catalog JSON");
  }
  const catBytes = new Uint8Array(buffer, off, catalogLen);
  const catalog = JSON.parse(new TextDecoder("utf-8").decode(catBytes));
  off += catPadded;

  if (off + nFrames * 8 > buffer.byteLength) {
    throw new Error("Truncated GNE1 frame index table");
  }
  const frameTicks = new Int32Array(buffer, off, nFrames);
  off += nFrames * 4;
  const frameOffsets = new Uint32Array(buffer, off, nFrames);

  return {
    buffer,
    nFrames,
    width,
    height,
    catalog: {
      grids: catalog.grids || [],
      agents: catalog.agents || [],
    },
    frameTicks,
    frameOffsets,
  };
}

export function decodeExtFrame(extIndex, frameIdx) {
  if (!extIndex || frameIdx < 0 || frameIdx >= extIndex.nFrames) return null;
  const { buffer, width, height, catalog, frameOffsets } = extIndex;
  const c = width * height;
  const dv = new DataView(buffer);
  let pos = frameOffsets[frameIdx];
  if (pos % 4 !== 0 || pos + 8 > buffer.byteLength) {
    throw new Error(`Invalid GNE1 frame offset ${pos} for frame ${frameIdx}`);
  }

  const tick = dv.getInt32(pos, true);
  const nAlive = dv.getUint32(pos + 4, true);
  pos += 8;

  const grids = {};
  for (const spec of catalog.grids) {
    const itemsize = extDtypeItemsize(spec.dtype);
    const nb = c * itemsize;
    if (pos + nb > buffer.byteLength) {
      throw new Error(`Truncated GNE1 grid layer ${spec.name} at frame ${frameIdx}`);
    }
    grids[spec.name] = makeExtTypedArray(buffer, pos, c, spec.dtype);
    pos += nb + pad4Len(nb);
  }

  const agents = {};
  for (const spec of catalog.agents) {
    if (nAlive === 0) {
      agents[spec.name] = makeExtTypedArray(new ArrayBuffer(0), 0, 0, spec.dtype);
      continue;
    }
    const itemsize = extDtypeItemsize(spec.dtype);
    const nb = nAlive * itemsize;
    if (pos + nb > buffer.byteLength) {
      throw new Error(`Truncated GNE1 agent layer ${spec.name} at frame ${frameIdx}`);
    }
    agents[spec.name] = makeExtTypedArray(buffer, pos, nAlive, spec.dtype);
    pos += nb + pad4Len(nb);
  }

  return { tick, nAlive, grids, agents };
}

export function emptyDecisions() {
  return {
    count: 0,
    tick: new Int32Array(0),
    agentId: new Uint32Array(0),
    orderIndex: new Int32Array(0),
    energy: new Float32Array(0),
    foodC0: new Float32Array(0),
    scoreC0: new Float32Array(0),
    uForage: new Float32Array(0),
    uMove: new Float32Array(0),
    uReproduce: new Float32Array(0),
    uShare: new Float32Array(0),
    uRest: new Float32Array(0),
    bestTargetScore: new Float32Array(0),
    vMem: new Float32Array(0),
    shareTargetId: new Int32Array(0),
    x: new Int16Array(0),
    y: new Int16Array(0),
    age: new Uint16Array(0),
    targetX: new Int16Array(0),
    targetY: new Int16Array(0),
    memX: new Int16Array(0),
    memY: new Int16Array(0),
    othersC0: new Uint8Array(0),
    chosenAction: new Uint8Array(0),
    outcomeCode: new Uint8Array(0),
    moveDir: new Int8Array(0),
    moveReason: new Uint8Array(0),
    heading: new Int8Array(0),
    flags: new Uint8Array(0),
  };
}

export function decodeDecisionsBin(buffer) {
  if (buffer.byteLength < 16) throw new Error("Truncated GND2 decisions header");
  const dv = new DataView(buffer);
  const magic = readMagic(dv, 0);
  if (magic !== "GND2") throw new Error(`Bad decisions magic: ${magic}`);
  const version = dv.getUint16(4, true);
  if (version !== 2) throw new Error(`Unsupported GND2 version: ${version}`);
  const n = dv.getUint32(8, true);
  if (n === 0) return emptyDecisions();

  let off = 16;
  const tick = new Int32Array(buffer, off, n); off += n * 4;
  const agentId = new Uint32Array(buffer, off, n); off += n * 4;
  const orderIndex = new Int32Array(buffer, off, n); off += n * 4;
  const energy = new Float32Array(buffer, off, n); off += n * 4;
  const foodC0 = new Float32Array(buffer, off, n); off += n * 4;
  const scoreC0 = new Float32Array(buffer, off, n); off += n * 4;
  const uForage = new Float32Array(buffer, off, n); off += n * 4;
  const uMove = new Float32Array(buffer, off, n); off += n * 4;
  const uReproduce = new Float32Array(buffer, off, n); off += n * 4;
  const uShare = new Float32Array(buffer, off, n); off += n * 4;
  const uRest = new Float32Array(buffer, off, n); off += n * 4;
  const bestTargetScore = new Float32Array(buffer, off, n); off += n * 4;
  const vMem = new Float32Array(buffer, off, n); off += n * 4;
  const shareTargetId = new Int32Array(buffer, off, n); off += n * 4;

  const x = new Int16Array(buffer, off, n); off += n * 2;
  const y = new Int16Array(buffer, off, n); off += n * 2;
  const age = new Uint16Array(buffer, off, n); off += n * 2;
  const targetX = new Int16Array(buffer, off, n); off += n * 2;
  const targetY = new Int16Array(buffer, off, n); off += n * 2;
  const memX = new Int16Array(buffer, off, n); off += n * 2;
  const memY = new Int16Array(buffer, off, n); off += n * 2;

  const othersC0 = new Uint8Array(buffer, off, n); off += n;
  const chosenAction = new Uint8Array(buffer, off, n); off += n;
  const outcomeCode = new Uint8Array(buffer, off, n); off += n;
  const moveDir = new Int8Array(buffer, off, n); off += n;
  const moveReason = new Uint8Array(buffer, off, n); off += n;
  const heading = new Int8Array(buffer, off, n); off += n;
  const flags = new Uint8Array(buffer, off, n); off += n;

  return {
    count: n,
    tick,
    agentId,
    orderIndex,
    energy,
    foodC0,
    scoreC0,
    uForage,
    uMove,
    uReproduce,
    uShare,
    uRest,
    bestTargetScore,
    vMem,
    shareTargetId,
    x,
    y,
    age,
    targetX,
    targetY,
    memX,
    memY,
    othersC0,
    chosenAction,
    outcomeCode,
    moveDir,
    moveReason,
    heading,
    flags,
  };
}

export function decodeDecisionsJsonl(text) {
  const lines = text.split("\n").map((s) => s.trim()).filter(Boolean);
  const n = lines.length;
  if (n === 0) return emptyDecisions();

  const out = {
    count: n,
    tick: new Int32Array(n),
    agentId: new Uint32Array(n),
    orderIndex: new Int32Array(n),
    energy: new Float32Array(n),
    foodC0: new Float32Array(n),
    scoreC0: new Float32Array(n),
    uForage: new Float32Array(n),
    uMove: new Float32Array(n),
    uReproduce: new Float32Array(n),
    uShare: new Float32Array(n),
    uRest: new Float32Array(n),
    bestTargetScore: new Float32Array(n),
    vMem: new Float32Array(n),
    shareTargetId: new Int32Array(n),
    x: new Int16Array(n),
    y: new Int16Array(n),
    age: new Uint16Array(n),
    targetX: new Int16Array(n),
    targetY: new Int16Array(n),
    memX: new Int16Array(n),
    memY: new Int16Array(n),
    othersC0: new Uint8Array(n),
    chosenAction: new Uint8Array(n),
    outcomeCode: new Uint8Array(n),
    moveDir: new Int8Array(n),
    moveReason: new Uint8Array(n),
    heading: new Int8Array(n),
    flags: new Uint8Array(n),
  };

  for (let i = 0; i < n; i++) {
    const r = JSON.parse(lines[i]);
    out.tick[i] = r.tick;
    out.agentId[i] = r.agent_id;
    out.orderIndex[i] = r.order_index;
    out.energy[i] = r.energy === null ? NaN : r.energy;
    out.foodC0[i] = r.food_c0 === null ? NaN : r.food_c0;
    out.scoreC0[i] = r.score_c0 === null ? NaN : r.score_c0;
    out.uForage[i] = r.u_forage === null ? NaN : r.u_forage;
    out.uMove[i] = r.u_move === null ? NaN : r.u_move;
    out.uReproduce[i] = r.u_reproduce === null ? NaN : r.u_reproduce;
    out.uShare[i] = r.u_share === null || r.u_share === undefined ? NaN : r.u_share;
    out.uRest[i] = r.u_rest === null ? NaN : r.u_rest;
    out.bestTargetScore[i] = r.best_target_score === null ? NaN : r.best_target_score;
    out.vMem[i] = r.v_mem === null ? NaN : r.v_mem;
    out.shareTargetId[i] = r.share_target_id ?? -1;
    out.x[i] = r.x;
    out.y[i] = r.y;
    out.age[i] = Math.min(r.age, 65535);
    out.targetX[i] = r.target_x;
    out.targetY[i] = r.target_y;
    out.memX[i] = r.mem_x;
    out.memY[i] = r.mem_y;
    out.othersC0[i] = Math.min(r.others_c0, 255);
    out.chosenAction[i] = CHOSEN_NAME_TO_CODE[r.chosen_action] ?? 255;
    out.outcomeCode[i] = OUTCOME_NAME_TO_CODE[r.outcome] ?? 3;
    out.moveDir[i] = r.move_dir;
    out.moveReason[i] = REASON_NAME_TO_CODE[r.move_reason] ?? 0;
    out.heading[i] = r.heading;
    let fl = 0;
    if (r.u_forage !== null) fl |= FLAG_FORAGE_OK;
    if (r.u_move !== null) fl |= FLAG_MOVE_OK;
    if (r.u_reproduce !== null) fl |= FLAG_REPRO_OK;
    if (r.u_share !== null && r.u_share !== undefined) fl |= FLAG_SHARE_OK;
    if (r.u_rest !== null) fl |= FLAG_REST_OK;
    if (r.pool_full_blocked) fl |= FLAG_POOL_FULL_BLOCKED;
    out.flags[i] = fl;
  }
  return out;
}
