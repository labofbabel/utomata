/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Every value is three numbers. A shorter one repeats its last:
//   a, (a)  → (a, a, a)
//   (a, b)  → (a, b, b)
// A `dim` is the one exception: a missing axis is 1 cell.

/** One to three parts as three. */
export const lift = ([x, y = x, z = y]) => [x, y, z];

/** The WGSL vector of one to three scalar expressions, each written once if there are two or three. */
export function liftWGSL(parts, type) {
   if (parts.length === 2) return `vec2<${type}>(${parts.join(", ")}).xyy`;
   return `vec3<${type}>(${lift(parts).join(", ")})`;
}

const F32_MAX = 3.4028234663852886e38;

/** A finite number as a WGSL float: 2 → 2.0, 1e21 → 1e+21. One too large for the GPU is the largest it has. */
export function floatWGSL(value) {
   const text = String(Math.min(F32_MAX, Math.max(-F32_MAX, Number(value))));
   return /[.e]/.test(text) ? text : `${text}.0`;
}
