/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// viewportValues.js: the properties of a viewport, and the values of those
// that need no GPU. Everything else is computed by ViewportProgram.js.

/** Property → where its value lives in a viewport's spec. The order is the shader's. */
export const VIEWPORT_VALUES = Object.freeze([
   ["position", "camera", "eye"],
   ["target", "camera", "target"],
   ["up", "camera", "up"],
   ["projection", "camera", "projection"],
   ["background", "shading", "background"],
   ["lightDir", "shading", "lightDir"],
   ["ambientColor", "shading", "ambientColor"],
   ["diffuseColor", "shading", "diffuseColor"],
]);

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
      const [x, y, z] = node.elements.map((el) => plainValue(el, getUniform)?.[0]);
      const out = node.elements.length === 1 ? [x, x, x] : [x, y, z ?? (node.elements.length === 2 ? 0 : z)];
      return out.every(Number.isFinite) ? out : null;
   }
   const value = getUniform(node.name.slice(1));
   if (!Array.isArray(value)) return null;
   const s = node.swizzle || "xyz";
   const out = [0, 1, 2].map((i) => Number(value["xyz".indexOf(s[i] ?? s.at(-1))]));
   return out.every(Number.isFinite) ? out : null;
}
