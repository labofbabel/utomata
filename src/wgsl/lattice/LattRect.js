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
//   axes          : 1, 2 or 3. The rest of the coordinate is ignored: D is 0 on
//                   those axes.
//   emitScaffold  : ({ fnName, sig, prelude, blend, at }) -> WGSL string for
//                   `fn ${fnName}(${sig}) -> vec3<f32>`, which blends the
//                   points around the coordinate. `sig` is the parameter list;
//                   forward it, do not inspect it.
//   near          : for MIN, MAX and SUM: the steps from the nearest point to
//                   every point they visit (itself included). With 3 axes these
//                   are the x, y steps of one layer, visited at z = -1, 0, 1.
//   skew          : for a lattice that is not a square grid (see LattTri.js):
//                   how to get from a position to a square grid and back.
//
// What a descriptor receives from LattEmitter:
//   fnName    — the function name to declare. Nothing else may be named.
//   prelude   — declares `cell` (vec3<i32>), the lattice point at or below the
//               coordinate, and `Pf` (vec3<f32>), how far past it, 0..1.
//   blend(x)  — interpolation factor for each component of the variable x.
//   at(dx, dy, dz) — the body evaluated at the lattice point that many whole
//               steps from `cell`, with P, D and R set for that point. Also
//               at(name), with the steps in a vec3<i32> variable.
//
// What a descriptor must NOT do: touch the lexicon, the expression emitter,
// bindings, or naming beyond `fnName`. It enumerates lattice points and
// mixes the body results — that is the entire plugin surface.
// =============================================================================

export const LATT_RECT = Object.freeze({
   name: "RECT",
   axes: 2,

   near: [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y])),

   emitScaffold({ fnName, sig, prelude, blend, at }) {
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  let T = ${blend("Pf")};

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
