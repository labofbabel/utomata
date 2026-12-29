/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattCube.js
// =============================================================================
// "CUBE" lattice geometry: 3D trilinear interpolation over the 8 corners of
// the containing lattice cell. The z lane of the lattice coordinate is live.
//
// NOTE: this is 3D *noise*, not 3D *fields* — the lattice samples coordinate
// space, and the coord expression is an arbitrary vec3. On a 2D field,
//   LATT.CUBE[(C.x, C.y, step * 0.01) * 8]{ ... }
// gives animated volumetric noise today, with z driven by time, a uniform,
// another field's value, or anything else.
//
// Descriptor contract: see LattRect.js.
// =============================================================================

export const LATT_CUBE = Object.freeze({
   name: "CUBE",
   axes: 3,

   near: [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y])),

   emitScaffold({ fnName, sig, prelude, blend, at }) {
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  let T = ${blend("Pf")};

  let V000 = ${at(0, 0, 0)};
  let V100 = ${at(1, 0, 0)};
  let V010 = ${at(0, 1, 0)};
  let V110 = ${at(1, 1, 0)};
  let V001 = ${at(0, 0, 1)};
  let V101 = ${at(1, 0, 1)};
  let V011 = ${at(0, 1, 1)};
  let V111 = ${at(1, 1, 1)};

  let VX00 = mix(V000, V100, T.x);
  let VX10 = mix(V010, V110, T.x);
  let VX01 = mix(V001, V101, T.x);
  let VX11 = mix(V011, V111, T.x);

  let VY0 = mix(VX00, VX10, T.y);
  let VY1 = mix(VX01, VX11, T.y);

  return mix(VY0, VY1, T.z);
}`.trim();
   },
});
