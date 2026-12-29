/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattRect.js
// =============================================================================
// "RECT" lattice geometry: 2D bilinear interpolation over the 4 corners of
// the containing lattice cell. The original (and reference) LATT geometry.
//
// GEOMETRY DESCRIPTOR CONTRACT (defined by this file + LattCube.js; the
// registry in LatticeGeometries.js enforces the shape):
//
//   name          : internal geometry name — must match a value in the
//                   lexicon's UTO.grammar.lattice.tags.geometry. The lexicon
//                   stays the single authority on what is *authorable*;
//                   this registry is the authority on what is *lowerable*.
//   emitScaffold  : ({ fnName, sig, prelude, blendExpr, at }) -> WGSL string
//                   for `fn ${fnName}(${sig}) -> vec3<f32>`. `sig` is the
//                   parameter list; forward it, do not inspect it.
//   planar        : optional; set true for a 2D lattice. The coordinate's z is
//                   ignored and points are hashed in 2D.
//   needsRand3D   : set true unless planar: points are hashed in 3D.
//
// What a descriptor receives from LattEmitter:
//   fnName    — the function name to declare. Nothing else may be named.
//   prelude   — declares `cell` (vec3<i32>), the lattice point at or below the
//               coordinate, and `Pf` (vec3<f32>), how far past it, 0..1.
//   blendExpr — interpolation factor for each axis, from `Pf`.
//   at(dx, dy, dz) — the body evaluated at the lattice point that many whole
//               steps from `cell`, with P, D and R set for that point.
//
// What a descriptor must NOT do: touch the lexicon, the expression emitter,
// bindings, or naming beyond `fnName`. It enumerates lattice points and
// mixes the body results — that is the entire plugin surface.
// =============================================================================

export const LATT_RECT = Object.freeze({
   name: "RECT",
   planar: true,   // a 2D lattice: the coordinate's z is ignored, so D.z = 0

   emitScaffold({ fnName, sig, prelude, blendExpr, at }) {
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  let T = ${blendExpr};

  let V00 = ${at(0, 0)};
  let V10 = ${at(1, 0)};
  let V01 = ${at(0, 1)};
  let V11 = ${at(1, 1)};

  let VX0 = mix(V00, V10, T.x);
  let VX1 = mix(V01, V11, T.x);

  return mix(VX0, VX1, T.y);
}`.trim();
   },
});
