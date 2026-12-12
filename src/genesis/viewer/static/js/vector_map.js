/**
 * True Vector Polygon & Contour Map Engine (Marching Squares + Chaikin smoothing + Path2D + Spline Rivers).
 * Built once per loaded StaticLayers and rendered in screen space via Canvas transforms (crisp at any zoom!).
 */

import {
  DEFAULT_BIOME_RGB,
  rampCoolwarm,
  rampMoisture,
  rampTerrain,
  rampWaterDepth,
  rgbToCss,
} from "./colormaps.js";

function clamp01(t) {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

/**
 * 3x3 Gaussian-like smoothing kernel [1,2,1; 2,4,2; 1,2,1]/16 over a WxH scalar array.
 * Gives organic, non-staircased boundaries while staying within <0.25 cell of discrete tiles.
 */
function smoothField(src, w, h, passes = 1) {
  let cur = src;
  for (let p = 0; p < passes; p++) {
    const nxt = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y < h - 1 ? y + 1 : h - 1;
      const r0 = ym * w;
      const r1 = y * w;
      const r2 = yp * w;
      for (let x = 0; x < w; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < w - 1 ? x + 1 : w - 1;
        nxt[r1 + x] =
          (cur[r0 + xm] + 2 * cur[r0 + x] + cur[r0 + xp] +
           2 * cur[r1 + xm] + 4 * cur[r1 + x] + 2 * cur[r1 + xp] +
           cur[r2 + xm] + 2 * cur[r2 + x] + cur[r2 + xp]) * 0.0625;
      }
    }
    cur = nxt;
  }
  return cur;
}

function buildMaskField(w, h, predicate) {
  const arr = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    arr[i] = predicate(i) ? 1.0 : 0.0;
  }
  return arr;
}

/**
 * Extract closed directed rings via Marching Squares for `field >= thr`.
 * Uses a padded (W+2)x(H+2) dual grid whose border lies flush on [0, W] x [0, H] so regions
 * touching map boundaries close cleanly along the map frame with zero margin gap.
 */
export function extractIsoRings(field, w, h, thr, { closedBoundary = true } = {}) {
  const pw = w + 2;
  const ph = h + 2;
  const pad = new Float32Array(pw * ph);
  const borderVal = closedBoundary ? thr - 1e-4 : thr - 1e-4;

  // Fill border flush-below threshold
  for (let gx = 0; gx < pw; gx++) {
    pad[gx] = borderVal;
    pad[(ph - 1) * pw + gx] = borderVal;
  }
  for (let gy = 0; gy < ph; gy++) {
    pad[gy * pw] = borderVal;
    pad[gy * pw + (pw - 1)] = borderVal;
  }
  for (let y = 0; y < h; y++) {
    const srcOff = y * w;
    const dstOff = (y + 1) * pw + 1;
    for (let x = 0; x < w; x++) {
      pad[dstOff + x] = field[srcOff + x];
    }
  }

  // Coordinate lookup: border indices 0 and W+1 sit flush on 0.0 and W; interior i sits at i - 0.5
  const xs = new Float32Array(pw);
  xs[0] = 0.0;
  for (let gx = 1; gx <= w; gx++) xs[gx] = gx - 0.5;
  xs[w + 1] = w;

  const ys = new Float32Array(ph);
  ys[0] = 0.0;
  for (let gy = 1; gy <= h; gy++) ys[gy] = gy - 0.5;
  ys[h + 1] = h;

  const interp = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-12) return 0.5;
    const t = (thr - a) / d;
    return t < 0.0005 ? 0.0005 : t > 0.9995 ? 0.9995 : t;
  };

  // Directed segments map: startKey -> list of [x1, y1, endKey]
  const adj = new Map();
  const keyOf = (x, y) => `${Math.round(x * 1024)},${Math.round(y * 1024)}`;

  const addSeg = (p0, p1) => {
    const k0 = keyOf(p0[0], p0[1]);
    const k1 = keyOf(p1[0], p1[1]);
    if (k0 === k1) return;
    let bucket = adj.get(k0);
    if (!bucket) {
      bucket = [];
      adj.set(k0, bucket);
    }
    bucket.push([p0[0], p0[1], p1[0], p1[1], k1]);
  };

  for (let gy = 0; gy < ph - 1; gy++) {
    const y0 = ys[gy];
    const y1 = ys[gy + 1];
    const row0 = gy * pw;
    const row1 = (gy + 1) * pw;
    for (let gx = 0; gx < pw - 1; gx++) {
      const vTL = pad[row0 + gx];
      const vTR = pad[row0 + gx + 1];
      const vBR = pad[row1 + gx + 1];
      const vBL = pad[row1 + gx];

      const code =
        (vTL >= thr ? 8 : 0) |
        (vTR >= thr ? 4 : 0) |
        (vBR >= thr ? 2 : 0) |
        (vBL >= thr ? 1 : 0);
      if (code === 0 || code === 15) continue;

      const x0 = xs[gx];
      const x1 = xs[gx + 1];
      const ptT = () => [x0 + interp(vTL, vTR) * (x1 - x0), y0];
      const ptR = () => [x1, y0 + interp(vTR, vBR) * (y1 - y0)];
      const ptB = () => [x0 + interp(vBL, vBR) * (x1 - x0), y1];
      const ptL = () => [x0, y0 + interp(vTL, vBL) * (y1 - y0)];

      switch (code) {
        case 1: addSeg(ptL(), ptB()); break;
        case 2: addSeg(ptB(), ptR()); break;
        case 3: addSeg(ptL(), ptR()); break;
        case 4: addSeg(ptR(), ptT()); break;
        case 5: {
          const vc = 0.25 * (vTL + vTR + vBR + vBL);
          if (vc >= thr) { addSeg(ptL(), ptT()); addSeg(ptR(), ptB()); }
          else { addSeg(ptR(), ptT()); addSeg(ptL(), ptB()); }
          break;
        }
        case 6: addSeg(ptB(), ptT()); break;
        case 7: addSeg(ptL(), ptT()); break;
        case 8: addSeg(ptT(), ptL()); break;
        case 9: addSeg(ptT(), ptB()); break;
        case 10: {
          const vc = 0.25 * (vTL + vTR + vBR + vBL);
          if (vc >= thr) { addSeg(ptT(), ptR()); addSeg(ptB(), ptL()); }
          else { addSeg(ptT(), ptL()); addSeg(ptB(), ptR()); }
          break;
        }
        case 11: addSeg(ptT(), ptR()); break;
        case 12: addSeg(ptR(), ptL()); break;
        case 13: addSeg(ptR(), ptB()); break;
        case 14: addSeg(ptB(), ptL()); break;
      }
    }
  }

  // Chain segments into closed rings
  const rings = [];
  for (const [startKey, bucket] of adj.entries()) {
    while (bucket.length > 0) {
      const first = bucket.pop();
      const ring = [[first[0], first[1]], [first[2], first[3]]];
      let curKey = first[4];
      let guard = 0;
      const maxSteps = w * h * 8 + 1024;
      while (curKey !== startKey && guard++ < maxSteps) {
        const nextBucket = adj.get(curKey);
        if (!nextBucket || nextBucket.length === 0) break;
        const seg = nextBucket.pop();
        ring.push([seg[2], seg[3]]);
        curKey = seg[4];
      }
      if (ring.length >= 4) {
        // Drop duplicate closing point (Path2D closePath handles closure)
        ring.pop();
        rings.push(ring);
      }
    }
  }
  return rings;
}

/**
 * Chaikin corner-cutting smoothing for closed rings, preserving points pinned on the map boundary.
 */
function smoothClosedRing(ring, w, h, passes = 2) {
  let pts = ring;
  const eps = 0.02;
  const isBorder = (p) => p[0] <= eps || p[0] >= w - eps || p[1] <= eps || p[1] >= h - eps;

  for (let pass = 0; pass < passes; pass++) {
    const n = pts.length;
    if (n < 3) break;
    const out = [];
    for (let i = 0; i < n; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      if (isBorder(a) && isBorder(b)) {
        out.push(a);
        continue;
      }
      const qx = 0.75 * a[0] + 0.25 * b[0];
      const qy = 0.75 * a[1] + 0.25 * b[1];
      const rx = 0.25 * a[0] + 0.75 * b[0];
      const ry = 0.25 * a[1] + 0.75 * b[1];
      out.push([
        Math.max(0, Math.min(w, qx)),
        Math.max(0, Math.min(h, qy)),
      ]);
      out.push([
        Math.max(0, Math.min(w, rx)),
        Math.max(0, Math.min(h, ry)),
      ]);
    }
    pts = out;
  }
  return pts;
}

function ringsToPath2D(rings, w, h, smoothPasses = 2) {
  const path = new Path2D();
  for (const rawRing of rings) {
    const ring = smoothPasses > 0 ? smoothClosedRing(rawRing, w, h, smoothPasses) : rawRing;
    if (ring.length < 3) continue;
    path.moveTo(ring[0][0], ring[0][1]);
    for (let i = 1; i < ring.length; i++) {
      path.lineTo(ring[i][0], ring[i][1]);
    }
    path.closePath();
  }
  return path;
}

/**
 * Extract open topographic contour lines (excluding outer frame closure edges) for crisp atlas strokes.
 */
function extractContourStrokePath(field, w, h, levels) {
  const path = new Path2D();
  const eps = 0.05;
  const isBorder = (p) => p[0] <= eps || p[0] >= w - eps || p[1] <= eps || p[1] >= h - eps;

  for (const thr of levels) {
    const rings = extractIsoRings(field, w, h, thr);
    for (const rawRing of rings) {
      const ring = smoothClosedRing(rawRing, w, h, 2);
      const n = ring.length;
      if (n < 3) continue;
      let drawing = false;
      for (let i = 0; i <= n; i++) {
        const p = ring[i % n];
        if (isBorder(p)) {
          drawing = false;
          continue;
        }
        if (!drawing) {
          path.moveTo(p[0], p[1]);
          drawing = true;
        } else {
          path.lineTo(p[0], p[1]);
        }
      }
    }
  }
  return path;
}

/**
 * Trace river_mask cells into continuous, cycle-free downhill river trees (BFS from mouths/sinks),
 * compute upstream flow accumulation per vertex, smooth into organic splines, and render with
 * progressive headwater->mouth width tapering.
 */
function buildVectorRivers(st) {
  const w = st.width;
  const h = st.height;
  const rm = st.riverMask;
  const elev = st.elevation;
  const bid = st.biomeId;
  if (!rm) return [];

  const total = w * h;
  const riverCells = [];
  for (let i = 0; i < total; i++) {
    if (rm[i]) riverCells.push(i);
  }
  if (riverCells.length === 0) return [];

  const dirs8 = [
    [0, -1], [1, -1], [1, 0], [1, 1],
    [0, 1], [-1, 1], [-1, 0], [-1, -1],
  ];

  // 1. Find connected components of river cells (8-connected)
  const compOf = new Int32Array(total).fill(-1);
  const comps = [];
  for (const start of riverCells) {
    if (compOf[start] >= 0) continue;
    const cid = comps.length;
    const members = [];
    const q = [start];
    compOf[start] = cid;
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      members.push(u);
      const ux = u % w;
      const uy = (u - ux) / w;
      for (const [dx, dy] of dirs8) {
        const nx = ux + dx;
        const ny = uy + dy;
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const v = ny * w + nx;
        if (rm[v] && compOf[v] < 0) {
          compOf[v] = cid;
          q.push(v);
        }
      }
    }
    comps.push(members);
  }

  // 2. For each river component, build a guaranteed-connected downstream tree rooted at true sink(s)
  //    (river cells touching water or map edge, else lowest-elevation cell in the component).
  const nextCell = new Int32Array(total).fill(-1);
  const mouthWaterCell = new Int32Array(total).fill(-1); // adjacent water tile for smooth shoreline entry
  const flowAccum = new Float32Array(total);
  const children = new Map();

  for (const members of comps) {
    // Skip isolated 1-cell speck that doesn't touch water (prevents stubby dots)
    if (members.length === 1) {
      const u = members[0];
      const ux = u % w;
      const uy = (u - ux) / w;
      let touchesWater = false;
      for (const [dx, dy] of dirs8) {
        const nx = ux + dx;
        const ny = uy + dy;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && bid[ny * w + nx] === 6) {
          touchesWater = true;
          break;
        }
      }
      if (!touchesWater) continue;
    }

    // Identify sink candidates: cells adjacent to water (highest priority), else map edge, else min elevation
    const waterSinks = [];
    let minElevCell = members[0];
    for (const u of members) {
      if (elev[u] < elev[minElevCell]) minElevCell = u;
      const ux = u % w;
      const uy = (u - ux) / w;
      let bestW = -1;
      for (const [dx, dy] of dirs8) {
        const nx = ux + dx;
        const ny = uy + dy;
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const ni = ny * w + nx;
        if (bid[ni] === 6) {
          if (bestW < 0 || elev[ni] < elev[bestW]) bestW = ni;
        }
      }
      if (bestW >= 0) {
        mouthWaterCell[u] = bestW;
        waterSinks.push(u);
      }
    }

    // Pick roots: lowest cell(s) touching water (or map edge / lowest cell overall)
    let roots;
    if (waterSinks.length > 0) {
      waterSinks.sort((a, b) => elev[a] - elev[b]);
      roots = [waterSinks[0]];
      // Also allow distinct distant water outlets (> 6 cells away) on large looping deltas
      for (let i = 1; i < waterSinks.length; i++) {
        const s = waterSinks[i];
        const sx = s % w, sy = (s - sx) / w;
        const far = roots.every((r) => {
          const rx = r % w, ry = (r - rx) / w;
          return (sx - rx) * (sx - rx) + (sy - ry) * (sy - ry) > 36;
        });
        if (far) roots.push(s);
      }
    } else {
      const edgeCells = members.filter((u) => {
        const ux = u % w, uy = (u - ux) / w;
        return ux === 0 || ux === w - 1 || uy === 0 || uy === h - 1;
      });
      if (edgeCells.length > 0) {
        edgeCells.sort((a, b) => elev[a] - elev[b]);
        roots = [edgeCells[0]];
      } else {
        roots = [minElevCell];
      }
    }

    // Priority-BFS upstream from roots (expand lowest elevation first -> natural downhill flow tree!)
    const inTree = new Set(roots);
    const frontier = [...roots];
    const bfsOrder = [...roots];

    while (frontier.length > 0) {
      // Pop lowest-elevation node from frontier
      let bestIdx = 0;
      for (let i = 1; i < frontier.length; i++) {
        if (elev[frontier[i]] < elev[frontier[bestIdx]]) bestIdx = i;
      }
      const u = frontier.splice(bestIdx, 1)[0];
      const ux = u % w;
      const uy = (u - ux) / w;

      for (const [dx, dy] of dirs8) {
        const nx = ux + dx;
        const ny = uy + dy;
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const v = ny * w + nx;
        if (!rm[v] || inTree.has(v)) continue;
        inTree.add(v);
        nextCell[v] = u;
        let ch = children.get(u);
        if (!ch) { ch = []; children.set(u, ch); }
        ch.push(v);
        frontier.push(v);
        bfsOrder.push(v);
      }
    }

    // Bottom-up upstream accumulation along the tree
    for (let i = bfsOrder.length - 1; i >= 0; i--) {
      const u = bfsOrder[i];
      let acc = 1.0;
      const ch = children.get(u);
      if (ch) {
        for (const cNode of ch) acc += flowAccum[cNode];
      }
      flowAccum[u] = acc;
    }
  }

  // 3. Decompose river trees into smooth main-stem-first polylines (heavy-path decomposition)
  //    so main rivers run continuously from headwater to lake/sea without breaks!
  const visitedEdge = new Set();
  const polylines = []; // Array<{ pts: [x,y][], flows: number[], endsInWater: boolean }>

  // Find all leaves (cells with no upstream children) and trace longest/highest-flow stems first
  const leaves = riverCells.filter((u) => flowAccum[u] > 0 && !(children.get(u)?.length));
  // Compute distance/flow score to prioritize main stems
  leaves.sort((a, b) => elev[b] - elev[a]);

  // Precompute D8 steepest-descent pointer on land so we can reconstruct thin mountain headwater
  // creeks upstream of river_mask (which only starts at the 95.5% flow_accum quantile on lower valleys).
  const d8Down = new Int32Array(total).fill(-1);
  const d8Upstream = new Map();
  for (let i = 0; i < total; i++) {
    if (bid[i] === 6) continue;
    const x = i % w;
    const y = (i - x) / w;
    let bestN = -1;
    let bestE = elev[i];
    for (const [dx, dy] of dirs8) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const ni = ny * w + nx;
      if (elev[ni] < bestE) {
        bestE = elev[ni];
        bestN = ni;
      }
    }
    if (bestN >= 0) {
      d8Down[i] = bestN;
      let up = d8Upstream.get(bestN);
      if (!up) { up = []; d8Upstream.set(bestN, up); }
      up.push(i);
    }
  }

  // Compute max reachable elevation uphill from each cell (memoized) to trace true mountain source
  const maxUpElev = new Float32Array(total).fill(-1);
  const bestUpChild = new Int32Array(total).fill(-1);
  const computeUpPeak = (u, depth = 0) => {
    if (maxUpElev[u] >= 0) return maxUpElev[u];
    let bestPeak = elev[u];
    let bestNext = -1;
    if (depth < 18) {
      const ups = d8Upstream.get(u);
      if (ups) {
        for (const v of ups) {
          if (rm[v] || bid[v] === 6) continue;
          const p = computeUpPeak(v, depth + 1);
          if (p > bestPeak) {
            bestPeak = p;
            bestNext = v;
          }
        }
      }
    }
    maxUpElev[u] = bestPeak;
    bestUpChild[u] = bestNext;
    return bestPeak;
  };

  // Better: decompose top-down from each root, always continuing along heaviest upstream child!
  const rootsAll = riverCells.filter((u) => flowAccum[u] > 0 && nextCell[u] < 0);
  const usedHeadwater = new Uint8Array(total);

  const traceStemDownstream = (startNode, parentDownstream) => {
    // Walk upstream along heaviest child to find the headwater of this branch
    const chain = [];
    let cur = startNode;
    while (cur >= 0) {
      chain.push(cur);
      const ch = children.get(cur);
      if (!ch || ch.length === 0) break;
      // Pick heaviest child (largest flowAccum) to stay on the main stem
      let heavy = ch[0];
      for (let i = 1; i < ch.length; i++) {
        if (flowAccum[ch[i]] > flowAccum[heavy]) heavy = ch[i];
      }
      // Queue side tributaries recursively
      for (const side of ch) {
        if (side !== heavy) {
          traceStemDownstream(side, cur);
        }
      }
      cur = heavy;
    }
    // Reverse so chain goes headwater -> downstream
    chain.reverse();
    if (parentDownstream >= 0) {
      chain.push(parentDownstream);
    }

    // Drop tiny 1-cell side spurs (noise twigs sticking off main rivers)
    if (parentDownstream >= 0 && chain.length <= 2) return;

    // Extend headwater uphill along the true D8 drainage basin into mountain/highland slopes
    const headwaterTail = [];
    if (chain.length >= 2) {
      let hu = chain[0];
      computeUpPeak(hu, 0);
      let steps = 0;
      while (steps++ < 14) {
        const upNext = bestUpChild[hu];
        if (upNext < 0 || usedHeadwater[upNext] || rm[upNext] || bid[upNext] === 6) break;
        usedHeadwater[upNext] = 1;
        headwaterTail.push(upNext);
        hu = upNext;
        // Stop cleanly once creek reaches high mountain ridge (barrier peak)
        if (bid[hu] === 0 && elev[hu] >= 0.90) break;
      }
    }

    const pts = [];
    const flows = [];
    // Prepend delicate uphill mountain creek (flow tapers smoothly from 0.15 -> 0.9)
    if (headwaterTail.length > 0) {
      headwaterTail.reverse();
      const hn = headwaterTail.length;
      for (let i = 0; i < hn; i++) {
        const u = headwaterTail[i];
        const ux = u % w;
        const uy = (u - ux) / w;
        pts.push([ux + 0.5, uy + 0.5]);
        flows.push(0.15 + 0.75 * ((i + 1) / (hn + 1)));
      }
    }

    for (const u of chain) {
      const ux = u % w;
      const uy = (u - ux) / w;
      pts.push([ux + 0.5, uy + 0.5]);
      flows.push(flowAccum[u]);
    }

    // Extend cleanly into adjacent water tile center (clipped at exact vector shoreline!)
    let endsInWater = false;
    if (parentDownstream < 0) {
      const lastU = chain[chain.length - 1];
      const wCell = mouthWaterCell[lastU];
      if (wCell >= 0) {
        const wx = wCell % w;
        const wy = (wCell - wx) / w;
        pts.push([wx + 0.5, wy + 0.5]);
        flows.push(flowAccum[lastU] * 1.35); // gentle estuary widening at lake/sea mouth
        endsInWater = true;
      } else {
        // Extend to map border if river exits map edge
        const lx = lastU % w;
        const ly = (lastU - lx) / w;
        if (lx === 0) { pts.push([0, ly + 0.5]); flows.push(flowAccum[lastU]); }
        else if (lx === w - 1) { pts.push([w, ly + 0.5]); flows.push(flowAccum[lastU]); }
        else if (ly === 0) { pts.push([lx + 0.5, 0]); flows.push(flowAccum[lastU]); }
        else if (ly === h - 1) { pts.push([lx + 0.5, h]); flows.push(flowAccum[lastU]); }
      }
    }

    if (pts.length < 2) return;

    // 3 passes of Chaikin corner-cutting on both coordinates AND flow weights for silky meandering curves
    let sPts = pts;
    let sFlows = flows;
    for (let pass = 0; pass < 3; pass++) {
      if (sPts.length < 3) break;
      const nPts = [sPts[0]];
      const nFlows = [sFlows[0]];
      for (let i = 0; i < sPts.length - 1; i++) {
        const a = sPts[i], b = sPts[i + 1];
        const fa = sFlows[i], fb = sFlows[i + 1];
        nPts.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
        nFlows.push(0.75 * fa + 0.25 * fb);
        nPts.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
        nFlows.push(0.25 * fa + 0.75 * fb);
      }
      nPts.push(sPts[sPts.length - 1]);
      nFlows.push(sFlows[sFlows.length - 1]);
      sPts = nPts;
      sFlows = nFlows;
    }

    polylines.push({ pts: sPts, flows: sFlows, endsInWater });
  };

  for (const r of rootsAll) {
    traceStemDownstream(r, -1);
  }
  void leaves;
  void visitedEdge;

  return polylines;
}

/**
 * Cached pre-compiled VectorMapGeometry built once per StaticLayers.
 */
export class VectorMapGeometry {
  constructor(st, meta) {
    this.width = st.width;
    this.height = st.height;
    const w = st.width;
    const h = st.height;
    const c = w * h;
    const eSea = Math.max(0.04, Number(meta.map?.e_sea ?? 0.12));
    const eBarrier = Number(meta.map?.e_barrier ?? 0.88);

    // Detect whether map actually has water cells (procedural/hybrid vs presets)
    let waterCount = 0;
    for (let i = 0; i < c; i++) {
      if (st.biomeId[i] === 6) waterCount++;
    }
    this.hasWater = waterCount > 0;

    // 1. Landmass Path2D (biome != 6) + Bathymetric depth rings
    if (this.hasWater) {
      const landField = smoothField(buildMaskField(w, h, (i) => st.biomeId[i] !== 6), w, h, 1);
      this.landPath = ringsToPath2D(extractIsoRings(landField, w, h, 0.5), w, h, 2);
      // Bathymetric nested water bands from continuous elevation
      const elevSmooth = smoothField(st.elevation, w, h, 1);
      this.bathymetry = [
        { color: rgbToCss(rampWaterDepth(0.38)), path: ringsToPath2D(extractIsoRings(elevSmooth, w, h, eSea * 0.35), w, h, 2) },
        { color: rgbToCss(rampWaterDepth(0.70)), path: ringsToPath2D(extractIsoRings(elevSmooth, w, h, eSea * 0.68), w, h, 2) },
        { color: rgbToCss(rampWaterDepth(0.95)), path: ringsToPath2D(extractIsoRings(elevSmooth, w, h, eSea * 0.90), w, h, 2) },
      ];
    } else {
      const full = new Path2D();
      full.rect(0, 0, w, h);
      this.landPath = full;
      this.bathymetry = [];
    }

    // 2. Watertight biome vector polygons (painter's order over plains landmass base)
    // river_oasis uses a 2-step soft feathered valley blend so floodplains merge naturally
    // into surrounding plains/forest instead of looking like harsh bright blobs.
    const biomeOrder = [
      { id: 1, color: rgbToCss(DEFAULT_BIOME_RGB[1]), alpha: 1.0, thr: 0.48, blur: 1 }, // arid
      { id: 2, color: rgbToCss(DEFAULT_BIOME_RGB[2]), alpha: 1.0, thr: 0.48, blur: 1 }, // highlands
      { id: 4, color: rgbToCss(DEFAULT_BIOME_RGB[4]), alpha: 1.0, thr: 0.48, blur: 1 }, // forest_fertile
      { id: 5, color: rgbToCss(DEFAULT_BIOME_RGB[5]), alpha: 0.45, thr: 0.28, blur: 2 }, // river_oasis outer soft meadow
      { id: 5, color: rgbToCss(DEFAULT_BIOME_RGB[5]), alpha: 0.78, thr: 0.56, blur: 1 }, // river_oasis inner fertile core
      { id: 0, color: rgbToCss(DEFAULT_BIOME_RGB[0]), alpha: 1.0, thr: 0.48, blur: 1 }, // barrier (mountain rock)
    ];

    this.biomePolygons = [];
    const presence = new Uint8Array(7);
    for (let i = 0; i < c; i++) presence[st.biomeId[i]] = 1;
    const smoothCache = new Map();

    for (const b of biomeOrder) {
      if (!presence[b.id]) continue;
      const cacheKey = `${b.id}_${b.blur}`;
      let fld = smoothCache.get(cacheKey);
      if (!fld) {
        fld = smoothField(buildMaskField(w, h, (i) => st.biomeId[i] === b.id), w, h, b.blur);
        smoothCache.set(cacheKey, fld);
      }
      const path = ringsToPath2D(extractIsoRings(fld, w, h, b.thr), w, h, 2);
      this.biomePolygons.push({ id: b.id, color: b.color, alpha: b.alpha, path });
    }

    // Subtle alpine ridge & snow peak sub-polygons inside barrier
    this.barrierPath = this.biomePolygons.find((b) => b.id === 0)?.path || null;
    this.peakHighlightPath = null;
    if (this.barrierPath) {
      const peakFld = smoothField(st.elevation, w, h, 1);
      const peakRings = extractIsoRings(peakFld, w, h, Math.min(0.96, eBarrier + 0.06));
      if (peakRings.length > 0) {
        this.peakHighlightPath = ringsToPath2D(peakRings, w, h, 2);
      }
    }

    // 3. Topographic elevation bands (for `elevation` layer) & vector contour lines
    const elevSmooth = smoothField(st.elevation, w, h, 1);
    const elevStops = [0.08, 0.16, 0.28, 0.42, 0.56, 0.70, 0.82, 0.91];
    this.elevationBands = elevStops.map((thr) => ({
      color: rgbToCss(rampTerrain(thr)),
      path: ringsToPath2D(extractIsoRings(elevSmooth, w, h, thr), w, h, 2),
    }));
    this.contourStrokePath = extractContourStrokePath(elevSmooth, w, h, [0.24, 0.40, 0.56, 0.72, 0.85, 0.93]);

    // 4. Moisture iso-bands (for `moisture` layer)
    const moistSmooth = smoothField(st.moisture, w, h, 1);
    const moistStops = [0.18, 0.32, 0.46, 0.60, 0.74, 0.88];
    this.moistureBands = moistStops.map((thr) => ({
      color: rgbToCss(rampMoisture(thr)),
      path: ringsToPath2D(extractIsoRings(moistSmooth, w, h, thr), w, h, 2),
    }));

    // 5. Base temperature iso-bands (for `temperature` layer when delta_t == 0)
    const tSmooth = smoothField(st.temperatureBase, w, h, 1);
    let tMin = Infinity;
    let tMax = -Infinity;
    for (let i = 0; i < c; i++) {
      if (tSmooth[i] < tMin) tMin = tSmooth[i];
      if (tSmooth[i] > tMax) tMax = tSmooth[i];
    }
    if (tMax - tMin < 1.0) { tMin -= 5; tMax += 5; }
    this.tMin = tMin;
    this.tMax = tMax;
    const nTBands = 8;
    this.tempBands = [];
    for (let k = 1; k < nTBands; k++) {
      const frac = k / nTBands;
      const thr = tMin + frac * (tMax - tMin);
      this.tempBands.push({
        color: rgbToCss(rampCoolwarm(frac)),
        path: ringsToPath2D(extractIsoRings(tSmooth, w, h, thr), w, h, 2),
      });
    }

    // 6. Smooth spline rivers
    this.rivers = buildVectorRivers(st);

    // 7. Smooth grayscale hillshade canvas (for optional 3D relief shading clipped to vector land)
    this.hillshadeCanvas = this._buildHillshadeCanvas(st);
  }

  _buildHillshadeCanvas(st) {
    const w = st.width;
    const h = st.height;
    const elev = st.elevation;
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    const img = ctx.createImageData(w, h);
    const d = img.data;
    const lx = -0.64, ly = -0.64, lz = 0.42;
    const zScale = 3.4;

    for (let y = 0; y < h; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y < h - 1 ? y + 1 : h - 1;
      for (let x = 0; x < w; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < w - 1 ? x + 1 : w - 1;
        const dzdx = (elev[y * w + xp] - elev[y * w + xm]) * 0.5 * zScale;
        const dzdy = (elev[yp * w + x] - elev[ym * w + x]) * 0.5 * zScale;
        const nx = -dzdx, ny = -dzdy, nz = 1.0;
        const inv = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
        const dot = (nx * lx + ny * ly + nz * lz) * inv;
        const gray = Math.round(clamp01(0.5 + (dot - lz) * 0.95) * 255);
        const p = (y * w + x) * 4;
        d[p] = gray;
        d[p + 1] = gray;
        d[p + 2] = gray;
        d[p + 3] = 90;
      }
    }
    ctx.putImageData(img, 0, 0);
    return off;
  }

  /**
   * Render vector terrain layer directly in transformed grid space [0, W] x [0, H].
   * Caller has already applied ctx.translate(originX, originY); ctx.scale(cellPx, cellPx).
   */
  renderVectorTerrain(ctx, layer, { reliefShade = true, cellPx = 8 } = {}) {
    const w = this.width;
    const h = this.height;
    const invPx = 1.0 / Math.max(1.0, cellPx);

    if (layer === "biomes") {
      // Base ocean or plains
      ctx.fillStyle = this.hasWater ? rgbToCss(rampWaterDepth(0.05)) : rgbToCss(DEFAULT_BIOME_RGB[3]);
      ctx.fillRect(0, 0, w, h);

      // Bathymetric depth polygons
      if (this.hasWater && reliefShade) {
        for (const band of this.bathymetry) {
          ctx.fillStyle = band.color;
          ctx.fill(band.path, "evenodd");
        }
      }

      // Clip land biome polygons cleanly inside vector landmass silhouette
      ctx.save();
      ctx.clip(this.landPath, "evenodd");

      ctx.fillStyle = rgbToCss(DEFAULT_BIOME_RGB[3]); // plains base
      ctx.fillRect(0, 0, w, h);

      for (const bp of this.biomePolygons) {
        ctx.save();
        if (bp.alpha < 1.0) ctx.globalAlpha = bp.alpha;
        ctx.fillStyle = bp.color;
        ctx.fill(bp.path, "evenodd");
        ctx.restore();
      }
      if (this.peakHighlightPath && reliefShade) {
        ctx.fillStyle = "rgba(180, 190, 206, 0.35)";
        ctx.fill(this.peakHighlightPath, "evenodd");
      }

      // Smooth 3D hillshade + crisp hairline topographic contours
      if (reliefShade) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.globalCompositeOperation = "overlay";
        ctx.drawImage(this.hillshadeCanvas, 0, 0, w, h);
        ctx.restore();

        ctx.strokeStyle = "rgba(15, 22, 32, 0.18)";
        ctx.lineWidth = Math.max(0.6, 0.85) * invPx;
        ctx.stroke(this.contourStrokePath);
      }
      ctx.restore();

      // Crisp vector shoreline stroke around continents & islands
      if (this.hasWater) {
        ctx.strokeStyle = "rgba(18, 48, 86, 0.70)";
        ctx.lineWidth = Math.max(0.9, 1.3) * invPx;
        ctx.stroke(this.landPath);
      }

      // Smooth tapered spline rivers clipped strictly to landmass so mouths merge seamlessly into lakes/seas!
      ctx.save();
      ctx.clip(this.landPath, "evenodd");
      this._strokeRivers(ctx, invPx, cellPx);
      ctx.restore();
      return true;
    }

    if (layer === "elevation") {
      ctx.fillStyle = rgbToCss(rampTerrain(0.0));
      ctx.fillRect(0, 0, w, h);
      for (const band of this.elevationBands) {
        ctx.fillStyle = band.color;
        ctx.fill(band.path, "evenodd");
      }
      ctx.strokeStyle = "rgba(15, 22, 32, 0.28)";
      ctx.lineWidth = 0.85 * invPx;
      ctx.stroke(this.contourStrokePath);
      if (this.hasWater) {
        ctx.strokeStyle = "rgba(14, 42, 78, 0.85)";
        ctx.lineWidth = 1.4 * invPx;
        ctx.stroke(this.landPath);
      }
      return true;
    }

    if (layer === "moisture") {
      ctx.fillStyle = this.hasWater ? rgbToCss(rampWaterDepth(0.1)) : rgbToCss(rampMoisture(0.05));
      ctx.fillRect(0, 0, w, h);
      ctx.save();
      ctx.clip(this.landPath, "evenodd");
      ctx.fillStyle = rgbToCss(rampMoisture(0.05));
      ctx.fillRect(0, 0, w, h);
      for (const band of this.moistureBands) {
        ctx.fillStyle = band.color;
        ctx.fill(band.path, "evenodd");
      }
      ctx.restore();
      if (this.hasWater) {
        ctx.strokeStyle = "rgba(14, 42, 78, 0.8)";
        ctx.lineWidth = 1.3 * invPx;
        ctx.stroke(this.landPath);
      }
      ctx.save();
      ctx.clip(this.landPath, "evenodd");
      this._strokeRivers(ctx, invPx, cellPx, "#3ad6f5");
      ctx.restore();
      return true;
    }

    if (layer === "temperature") {
      ctx.fillStyle = rgbToCss(rampCoolwarm(0.0));
      ctx.fillRect(0, 0, w, h);
      for (const band of this.tempBands) {
        ctx.fillStyle = band.color;
        ctx.fill(band.path, "evenodd");
      }
      if (this.hasWater) {
        ctx.strokeStyle = "rgba(15, 22, 32, 0.55)";
        ctx.lineWidth = 1.2 * invPx;
        ctx.stroke(this.landPath);
      }
      return true;
    }

    // Dynamic per-tick layers (food_ratio, food_raw, climate_mr, climate_dt) handled by caller
    return false;
  }

  _strokeRivers(ctx, invPx, cellPx, color = "#4294d0") {
    if (this.rivers.length === 0) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Width tapers naturally from hairline mountain headwater creek (f<1) to wider river mouth
    const creekW = Math.max(0.45, Math.min(cellPx * 0.065, 1.15)) * invPx;
    const minW = Math.max(0.85, Math.min(cellPx * 0.12, 1.9)) * invPx;
    const maxW = Math.max(1.9, Math.min(cellPx * 0.34, 5.2)) * invPx;

    const widthForFlow = (f) => {
      if (f < 1.0) {
        return creekW + (minW - creekW) * Math.max(0, f);
      }
      const t = Math.min(1.0, Math.sqrt(Math.max(0, f - 1.0)) / 5.5);
      return minW + (maxW - minW) * t;
    };

    // Pass 1: subtle soft riverbank shadow (no harsh outline at lake mouth)
    ctx.strokeStyle = "rgba(24, 62, 86, 0.28)";
    for (const r of this.rivers) {
      const pts = r.pts;
      const fl = r.flows;
      for (let i = 0; i < pts.length - 1; i++) {
        const wSeg = widthForFlow(0.5 * (fl[i] + fl[i + 1]));
        ctx.lineWidth = wSeg * 1.45;
        ctx.beginPath();
        ctx.moveTo(pts[i][0], pts[i][1]);
        ctx.lineTo(pts[i + 1][0], pts[i + 1][1]);
        ctx.stroke();
      }
    }

    // Pass 2: river water matching coastal lake shallow color (#4294d0) for seamless mouth transition
    ctx.strokeStyle = color;
    for (const r of this.rivers) {
      const pts = r.pts;
      const fl = r.flows;
      for (let i = 0; i < pts.length - 1; i++) {
        const wSeg = widthForFlow(0.5 * (fl[i] + fl[i + 1]));
        ctx.lineWidth = wSeg;
        ctx.beginPath();
        ctx.moveTo(pts[i][0], pts[i][1]);
        ctx.lineTo(pts[i + 1][0], pts[i + 1][1]);
        ctx.stroke();
      }
    }

    ctx.restore();
  }
}
