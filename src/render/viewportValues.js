/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import { lift } from "../lang/lift.js";

// viewportValues.js: the properties of a viewport, and the values of those
// that need no GPU. Everything else is computed by ViewportProgram.js.

/** Lights of a viewport. The first is `lightDir` and `diffuseColor`; the rest add a number. */
export const MAX_LIGHTS = 4;
export const LIGHTS = Object.freeze(Array.from({ length: MAX_LIGHTS }, (_, i) => {
   const n = i ? i + 1 : "";
   return Object.freeze({ direction: `lightDir${n}`, color: `diffuseColor${n}` });
}));

/** Property → where its value lives in a viewport's spec. The order is the shader's. */
export const VIEWPORT_VALUES = Object.freeze([
   ["position", "camera", "eye"],
   ["target", "camera", "target"],
   ["up", "camera", "up"],
   ["projection", "camera", "projection"],
   ["background", "shading", "background"],
   ["ambientColor", "shading", "ambientColor"],
   ...LIGHTS.flatMap(({ direction, color }) => [[direction, "shading", direction], [color, "shading", color]]),
]);

/** The values expressions read, ^cam.position: the first of VIEWPORT_VALUES, in its order. */
export const POSE_VALUES = Object.freeze(["position", "target", "up", "projection"]);

/** WGSL: one of POSE_VALUES of the viewport with this key, see ViewportPose.js. */
export const poseValueWGSL = (key, prop) => `textureLoad(${key}Tex, vec2<i32>(${POSE_VALUES.indexOf(prop)}, 0), 0).rgb`;

/** The rows of `arr(a, b, …)`; any other value is one row, and so is none. */
export function lightRows(ast) {
   return ast?.type === "call" && ast.name === "arr" ? ast.args : [ast ?? null];
}

/** The ASTs of `light` and `light_direction`, one property for each light. */
export function expandLights(asts) {
   const colors = lightRows(asts.diffuseColor);
   const directions = lightRows(asts.lightDir);
   const count = Math.max(colors.length, directions.length);
   const row = (rows, i) => rows.length === 1 ? rows[0] : rows[i];
   const out = { ...asts };
   LIGHTS.forEach(({ direction, color }, i) => {
      out[color] = i < count ? row(colors, i) : null;
      out[direction] = i < count ? row(directions, i) : null;
   });
   return out;
}

/** True for numbers, uniforms, and vectors and negations of those. */
export function isPlainValue(node) {
   switch (node?.type) {
      case "scalar": return true;
      case "identifier": return node.name.startsWith("$");
      case "unary": return isPlainValue(node.operand);
      case "vector": return Array.isArray(node.elements) && !node.swizzle && node.elements.every(isPlainValue);
      default: return false;
   }
}

export function readsUniform(node) {
   if (node?.type === "identifier") return true;
   if (node?.type === "unary") return readsUniform(node.operand);
   return node?.type === "vector" && node.elements.some(readsUniform);
}

/** A plain value as [x, y, z], by the rules of every expression. Null if a uniform is unknown. */
export function plainValue(node, getUniform) {
   if (node.type === "scalar") {
      const n = parseFloat(node.value);
      return Number.isFinite(n) ? [n, n, n] : null;
   }
   if (node.type === "unary") return plainValue(node.operand, getUniform)?.map((n) => -n) ?? null;
   if (node.type === "vector") {
      const parts = node.elements.map((el) => plainValue(el, getUniform)?.[0]);
      return parts.length <= 3 && parts.every(Number.isFinite) ? lift(parts) : null;
   }
   const value = getUniform(node.name.slice(1));
   if (!Array.isArray(value)) return null;
   const s = node.swizzle || "xyz";
   const out = [0, 1, 2].map((i) => Number(value["xyz".indexOf(s[i] ?? s.at(-1))]));
   return out.every(Number.isFinite) ? out : null;
}
