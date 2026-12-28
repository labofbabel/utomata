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
//                   lexicon's UTO.grammar.lattice.geometries. The lexicon
//                   stays the single authority on what is *authorable*;
//                   this registry is the authority on what is *lowerable*.
//   emitScaffold  : ({ fnName, sig, prelude, blendExpr, bodyCall }) -> WGSL
//                   string for `fn ${fnName}(${sig}) -> vec3<f32>`. `sig` is
//                   the host-provided parameter list — 2D `(ix, iy, dims:
//                   vec2<u32>)` or, inside a 3D field, `(ix, iy, iz, dims:
//                   vec3<u32>)`. The geometry never inspects it; it just
//                   forwards it to the fn header (the host's bodyCall already
//                   passes the matching args).
//   planar        : optional; set true for a 2D lattice. The host zeroes the
//                   coordinate's z.
//   needsRand3D   : optional; set true if the scaffold calls the
//                   _latt_rand_*_3d helpers (vec3<i32> lattice points). The
//                   host emits that block only on demand so 2D-only kernels
//                   stay byte-stable.
//
// What a descriptor receives (all host-rendered strings/closures):
//   fnName    — the function name to declare. Nothing else may be named.
//   prelude   — host-emitted locals: `cell`, `field`, any `${tex}Dims`
//               declarations the coord expression needs, and
//               `let lattCoord = <coord expr>;` (vec3<f32>). The descriptor
//               reads `lattCoord` and must not re-derive it.
//   blendExpr — interpolation-factor expression written in terms of a local
//               named `Pf` that the DESCRIPTOR declares (componentwise, so
//               it works for vec2 or vec3 Pf alike).
//   bodyCall(pointExpr, randExpr) — renders one corner evaluation: a call
//               to the per-instance body function with (P, D, R) bound to
//               (point, lattCoord - point, rand). The body itself, its
//               symbols, and the shared rand helpers are host-owned.
//
// What a descriptor must NOT do: touch the lexicon, the expression emitter,
// bindings, or naming beyond `fnName`. It enumerates lattice points and
// mixes the body results — that is the entire plugin surface.
// =============================================================================

export const LATT_RECT = Object.freeze({
   name: "RECT",
   planar: true,   // a 2D lattice: the coordinate's z is ignored, so D.z = 0

   emitScaffold({ fnName, sig, prelude, blendExpr, bodyCall }) {
      const corner = (dx, dy) => {
         const p = `vec3<f32>(Pi.x + ${dx}.0, Pi.y + ${dy}.0, 0.0)`;
         const r = `_latt_rand_vec3(vec2<i32>(i32(Pi.x) + ${dx}, i32(Pi.y) + ${dy}))`;
         return bodyCall(p, r);
      };

      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}

  let q = lattCoord.xy;
  let Pi = floor(q);
  let Pf = fract(q);
  let T = ${blendExpr};

  let V00 = ${corner(0, 0)};
  let V10 = ${corner(1, 0)};
  let V01 = ${corner(0, 1)};
  let V11 = ${corner(1, 1)};

  let VX0 = mix(V00, V10, T.x);
  let VX1 = mix(V01, V11, T.x);

  return mix(VX0, VX1, T.y);
}`.trim();
   },
});
