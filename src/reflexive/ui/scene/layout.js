// The floor plan. On screen, x runs to the lower right and z to the lower left.
//
//                      market  /\  tasks, answers
//                             /  \
//                      league \  / model
//                              \/  gates

export const RING = [[-9, -8], [21, -8], [21, 15], [-9, 15]];

export const MARKET = { x: -16.6, z: -9, depth: 6, length: 27 };
export const LANES = { back: -20, depth: 10.4, past: -9, now: 6.4, end: 10.2, answers: 11.8, width: 10 };
export const MODEL = { x: 21, z: 5, side: 4.2, height: 10.4 };
export const GATES = { z: 15, first: 16.2, gap: 2.3 };
export const LEAGUE = { x: 1.4, end: -8, z: 17.4 };

/** The two things that are drawn in 3D: the whole loop, and one year of prices. */
export const VIEWS = {
  loop: { x: 1.7, y: 0.5, z: 0, width: 58.5, height: 33 },
  calendar: { x: -13, y: 0.6, z: 4.6, width: 27, height: 17 },
};
