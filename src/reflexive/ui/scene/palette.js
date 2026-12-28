import { Color } from "three";

// From dark ember to cream, through the ambers of the cost calendar in the Agentic Software Factory.
const TONES = [
  "#150b06", "#2a1409", "#43200c", "#5f2d0e", "#7d3d10", "#9c4f12", "#bc6416", "#d97b1f",
  "#f0942f", "#fba946", "#ffbd66", "#ffce8a", "#ffdeae", "#ffecd0", "#fff6e8",
];

const known = new Map();

/** A colour in linear light, as [r, g, b]. */
export function linear(hex) {
  if (!known.has(hex)) known.set(hex, new Color(hex).toArray());
  return known.get(hex);
}

/** Tone for a share between 0 (black) and 1 (cream). */
export const tone = (share) => TONES[Math.round(Math.min(1, Math.max(0, share)) * (TONES.length - 1))];

export const BACKGROUND = "#050506";
export const INK = "#f1f2f4";
export const AMBER = "#ffbd66";
export const STONE = "#23252b"; // frozen parts of the model, unlit gates
export const SLATE = "#5b6270"; // staying out of the market
export const FROZEN = "#5a86c9"; // the first champion, never trained again; same blue as in the charts
export const LOSS = "#7d2230";
export const PASS = "#4ade80";
export const FAIL = "#ff6b78";
