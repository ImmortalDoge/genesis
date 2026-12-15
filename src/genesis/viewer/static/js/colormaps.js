/**
 * Color ramps and categorical palettes (matching BIOME_RGB in src/genesis/worldgen/preview.py).
 */

export const DEFAULT_BIOME_RGB = [
  [78, 78, 86],     // 0: barrier (mountain rock)
  [216, 192, 140],  // 1: arid (warm desert sand)
  [156, 140, 122],  // 2: highlands (alpine brown)
  [188, 198, 134],  // 3: plains (warm steppe/savanna)
  [74, 128, 76],    // 4: forest_fertile (deep pine/forest green)
  [116, 168, 92],   // 5: river_oasis (fertile floodplain meadow)
  [34, 92, 168],    // 6: water (deep sea/lake)
];

const STOPS_WATER_DEPTH = [
  [16, 50, 112],    // abyssal / deep ocean (elevation -> 0)
  [30, 86, 160],    // mid sea
  [66, 148, 208],   // shallow coast / inland lake (elevation -> e_sea)
];

export const ACTION_COLORS = {
  0: "#3fb950",   // FORAGE
  1: "#58a6ff",   // MOVE
  2: "#d26eff",   // REPRODUCE
  3: "#8b949e",   // REST
  4: "#f778ba",   // SHARE
  255: "#f0f6fc", // NONE
};

export const INF_STATE_COLORS = {
  0: "#3fb950",   // SUSCEPTIBLE
  1: "#ff3b5c",   // ACTIVE
  2: "#d29922",   // LATENT
};

export const MHC_HET_COLORS = {
  0: "#58a6ff",   // Homozygous MHC
  1: "#f0883e",   // Heterozygous MHC
};

export const CHRONICLE_COLORS = {
  event_start: "#f0883e",
  event_end: "#58a6ff",
  population_drop: "#f85149",
  lineages_extinct: "#bc8cff",
  pool_capacity_full: "#d29922",
  world_extinct: "#ff2e4c",
};

function clamp01(t) {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function interpStops(stops, t) {
  const x = clamp01(t);
  const n = stops.length - 1;
  const scaled = x * n;
  const i = Math.min(n - 1, Math.floor(scaled));
  const frac = scaled - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

const STOPS_FOOD = [
  [36, 30, 24],
  [92, 78, 42],
  [96, 148, 56],
  [44, 194, 92],
  [98, 240, 140],
];

const STOPS_TERRAIN = [
  [26, 72, 140],
  [56, 142, 186],
  [120, 184, 108],
  [214, 200, 134],
  [158, 120, 86],
  [230, 232, 238],
];

const STOPS_COOLWARM = [
  [48, 92, 204],
  [124, 174, 244],
  [226, 226, 226],
  [244, 150, 106],
  [196, 42, 46],
];

const STOPS_MOISTURE = [
  [238, 228, 170],
  [152, 212, 166],
  [66, 172, 184],
  [36, 114, 172],
  [18, 58, 128],
];

const STOPS_RDYLGN = [
  [184, 34, 42],
  [238, 124, 72],
  [242, 232, 152],
  [118, 198, 104],
  [26, 138, 68],
];

const STOPS_DIFF = [
  [210, 48, 56],
  [244, 148, 136],
  [238, 240, 244],
  [116, 188, 244],
  [28, 116, 216],
];

const STOPS_VIRIDIS = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

const STOPS_TRAIL = [
  [22, 26, 36],
  [78, 52, 92],
  [168, 76, 114],
  [236, 146, 72],
  [255, 232, 128],
];

const STOPS_VIRION = [
  [18, 22, 30],
  [72, 20, 88],
  [164, 34, 126],
  [238, 66, 102],
  [255, 210, 120],
];

export function rampFood(t) { return interpStops(STOPS_FOOD, t); }
export function rampTrail(t) { return interpStops(STOPS_TRAIL, t); }
export function rampVirion(t) { return interpStops(STOPS_VIRION, t); }
export function rampTerrain(t) { return interpStops(STOPS_TERRAIN, t); }
export function rampCoolwarm(t) { return interpStops(STOPS_COOLWARM, t); }
export function rampMoisture(t) { return interpStops(STOPS_MOISTURE, t); }
export function rampRdYlGn(t) { return interpStops(STOPS_RDYLGN, t); }
export function rampDiff(t) { return interpStops(STOPS_DIFF, t); }
export function rampViridis(t) { return interpStops(STOPS_VIRIDIS, t); }
export function rampWaterDepth(t) { return interpStops(STOPS_WATER_DEPTH, t); }

export function rgbToCss(rgb) {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

export function lineageColor(lineageId) {
  // Golden-angle hue distribution for high contrast among neighboring founder IDs
  const hue = (lineageId * 137.508) % 360;
  const sat = 72 + ((lineageId * 17) % 18);
  const lit = 54 + ((lineageId * 29) % 14);
  return `hsl(${hue.toFixed(1)},${sat}%,${lit}%)`;
}

export function energyColor(frac) {
  const t = clamp01(frac);
  if (t < 0.5) {
    const k = t * 2;
    return `rgb(${245},${Math.round(65 + 165 * k)},${55})`;
  }
  const k = (t - 0.5) * 2;
  return `rgb(${Math.round(245 - 185 * k)},${Math.round(230 - 30 * k)},${Math.round(55 + 45 * k)})`;
}

export function geneRampCss(val01) {
  return rgbToCss(rampViridis(val01));
}
