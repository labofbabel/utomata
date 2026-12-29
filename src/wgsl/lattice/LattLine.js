/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattLine.js
// =============================================================================
// "LINE" lattice geometry: points one unit apart on the x axis, blended
// between the 2 neighbours. The coordinate's y and z are ignored.
//
// Descriptor contract: see LattRect.js.
// =============================================================================

export const LATT_LINE = Object.freeze({
   name: "LINE",
   axes: 1,

   near: [[0, 0], [-1, 0], [1, 0]],

   emitScaffold({ fnName, sig, prelude, blend, at }) {
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  let T = ${blend("Pf")};

  return mix(${at(0, 0)}, ${at(1, 0)}, T.x);
}`.trim();
   },
});
