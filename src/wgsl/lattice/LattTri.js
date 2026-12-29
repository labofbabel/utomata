/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattTri.js
// =============================================================================
// "TRI" lattice geometry: a 2D lattice of equilateral triangles, blended over
// the 3 corners of the one that holds the coordinate. Points are one unit
// apart, in rows along x. The coordinate's z is ignored.
//
// Point (i, j) of the lattice is at (i + j/2, j * sqrt(3)/2). In (i, j) the
// lattice is a square grid, so finding the point and hashing it work as on
// RECT. `skew` goes between the two; P and D are ordinary coordinates.
//
// Descriptor contract: see LattRect.js.
// =============================================================================

const TRI_WGSL = `
// position -> (i, j)
fn _latt_tri_index(p: vec3<f32>) -> vec3<f32> {
  let j = p.y * 1.1547005383792515;
  return vec3<f32>(p.x - j * 0.5, j, 0.0);
}

// (i, j) -> position; also turns an offset in one into an offset in the other
fn _latt_tri_position(k: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(k.x + k.y * 0.5, k.y * 0.8660254037844386, 0.0);
}

// The nearest corner of the triangle that holds f, a place in the unit cell.
fn _latt_tri_nearest(f: vec3<f32>) -> vec3<f32> {
  let low = f.x + f.y < 1.0;
  let w = select(vec3<f32>(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x), vec3<f32>(1.0 - f.x - f.y, f.x, f.y), low);
  if (w.x >= w.y && w.x >= w.z) { return select(vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(0.0), low); }
  return select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), w.y >= w.z);
}
`.trim();

const TRI_EXACT_WGSL = `
fn _fx_tri_index(p: _Fx) -> _Fx {
  let j = _fx_mulf(_Fx(p.i.yyy, p.f.yyy), vec3<f32>(1.1547005383792515));
  let half = _Fx(j.i >> vec3<u32>(1u), (j.f >> vec3<u32>(1u)) | (bitcast<vec3<u32>>(j.i) << vec3<u32>(31u)));
  let i = _fx_sub(p, half);
  return _Fx(vec3<i32>(i.i.x, j.i.x, 0), vec3<u32>(i.f.x, j.f.x, 0u));
}
`.trim();

export const LATT_TRI = Object.freeze({
   name: "TRI",
   axes: 2,

   skew: {
      wgsl: TRI_WGSL,
      exactWgsl: TRI_EXACT_WGSL,
      index: (p) => `_latt_tri_index(${p})`,
      exactIndex: (p) => `_fx_tri_index(${p})`,
      position: (k) => `_latt_tri_position(${k})`,
      nearest: (f) => `_latt_tri_nearest(${f})`,
   },

   // The point, the 6 at distance 1, and the 6 at distance sqrt(3).
   near: [
      [0, 0],
      [1, 0], [0, 1], [-1, 1], [-1, 0], [0, -1], [1, -1],
      [1, 1], [-1, 2], [-2, 1], [-1, -1], [1, -2], [2, -1],
   ],

   emitScaffold({ fnName, sig, prelude, blend, at }) {
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}

  // The unit cell is two triangles: (0,0) (1,0) (0,1), and (1,1) (1,0) (0,1).
  let low = Pf.x + Pf.y < 1.0;
  let corner = select(vec3<i32>(1, 1, 0), vec3<i32>(0), low);
  let W = select(vec3<f32>(Pf.x + Pf.y - 1.0, 1.0 - Pf.y, 1.0 - Pf.x), vec3<f32>(1.0 - Pf.x - Pf.y, Pf.x, Pf.y), low);
  let T = ${blend("W")};

  let V = ${at("corner")} * T.x + ${at(1, 0)} * T.y + ${at(0, 1)} * T.z;
  return V / (T.x + T.y + T.z);
}`.trim();
   },
});
