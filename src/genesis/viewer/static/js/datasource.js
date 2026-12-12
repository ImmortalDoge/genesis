/**
 * Abstract SimulationDataSource contract (decoupled from WorldCanvasRenderer for v0.3 Live WebSocket)
 * and phenotype physical-unit conversion helpers matching src/genesis/core/genetics.py.
 */

export const ACTION_FORAGE = 0;
export const ACTION_MOVE = 1;
export const ACTION_REPRODUCE = 2;
export const ACTION_REST = 3;
export const ACTION_NONE = 255;

export const ACTION_NAMES = {
  [ACTION_FORAGE]: "FORAGE",
  [ACTION_MOVE]: "MOVE",
  [ACTION_REPRODUCE]: "REPRODUCE",
  [ACTION_REST]: "REST",
  [ACTION_NONE]: "NONE",
};

export const OUTCOME_NAMES = [
  "FORAGE",
  "MOVE",
  "REPRODUCE",
  "REST",
  "DIED_STARVATION",
  "DIED_AGE",
  "REPRO_FALLBACK_REST",
];

export const MOVE_REASON_NAMES = [
  "none",
  "visible_target",
  "memory_target",
  "explore_heading",
  "explore_random",
];

export const DIR_NAMES_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

export function visionRadiusFromGene(g, genetics) {
  return genetics.r_min + genetics.r_span * g;
}

export function energyMaxFromGene(g, genetics) {
  return genetics.e_max_min + genetics.e_max_span * g;
}

export function moveBaseFromGene(g, genetics) {
  return genetics.move_base_max - genetics.move_base_span * g;
}

export function harvestRateFromGene(g, genetics) {
  return genetics.harvest_max - genetics.harvest_span * g;
}

export function metabolismFromGenes(gVision, gStorage, genetics) {
  const r = visionRadiusFromGene(gVision, genetics);
  const eMax = energyMaxFromGene(gStorage, genetics);
  return genetics.m0 + genetics.c_v * Math.pow(r, 1.5) + genetics.c_s * eMax;
}

/**
 * Base interface implemented by ReplayDataSource (v0.1c) and future LiveWebSocketDataSource (v0.3).
 */
export class SimulationDataSource {
  get meta() { throw new Error("Not implemented"); }
  get staticLayers() { throw new Error("Not implemented"); }
  get roster() { throw new Error("Not implemented"); }
  get frameCount() { throw new Error("Not implemented"); }
  get metrics() { throw new Error("Not implemented"); }
  get chronicle() { throw new Error("Not implemented"); }

  getTickAt(_frameIdx) { throw new Error("Not implemented"); }
  findFrameByTick(_tick) { throw new Error("Not implemented"); }
  getFrame(_frameIdx) { throw new Error("Not implemented"); }
  getDecision(_tick, _agentId) { throw new Error("Not implemented"); }
  getDecisionHistory(_agentId, _centerTick, _radius) { throw new Error("Not implemented"); }
  getTrajectory(_agentId, _upToFrameIdx, _maxPoints) { throw new Error("Not implemented"); }
  onDataUpdate(_cb) { return () => {}; }
}
