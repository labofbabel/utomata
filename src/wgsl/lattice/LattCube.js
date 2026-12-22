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
// Descriptor contract: see LattRect.js. Same body/rand ownership rules; the
// only difference is corner enumeration (8 points via _latt_rand_vec3_3d)
// and the trilinear mix tree. blendExpr is componentwise in `Pf`, so the
// same expression that produced a vec2 fade in RECT produces a vec3 here.
// =============================================================================

export const LATT_CUBE = Object.freeze({
   name: "CUBE",

   // Host emits the _latt_rand_*_3d helpers only when a CUBE instance is
   // present, keeping RECT-only kernels byte-identical to their pre-CUBE
   // form.
   needsRand3D: true,

   emitScaffold({ fnName, sig, prelude, blendExpr, bodyCall }) {
      const corner = (dx, dy, dz) => {
         const p = `vec3<f32>(Pi.x + ${dx}.0, Pi.y + ${dy}.0, Pi.z + ${dz}.0)`;
         const r = `_latt_rand_vec3_3d(vec3<i32>(i32(Pi.x) + ${dx}, i32(Pi.y) + ${dy}, i32(Pi.z) + ${dz}))`;
         return bodyCall(p, r);
      };

      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}

  let Pi = floor(lattCoord);
  let Pf = fract(lattCoord);
  let T = ${blendExpr};

  let V000 = ${corner(0, 0, 0)};
  let V100 = ${corner(1, 0, 0)};
  let V010 = ${corner(0, 1, 0)};
  let V110 = ${corner(1, 1, 0)};
  let V001 = ${corner(0, 0, 1)};
  let V101 = ${corner(1, 0, 1)};
  let V011 = ${corner(0, 1, 1)};
  let V111 = ${corner(1, 1, 1)};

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
