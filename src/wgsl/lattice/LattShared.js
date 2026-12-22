/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattShared.js
// =============================================================================
// Host-independent LATT pieces, consumed by BOTH kernel hosts:
//
//   - WGSLFieldReducerEmitter (field kernels — the original LATT host)
//   - WGSLFormationBackend    (formation shaders — the LATT port)
//
// Division of labour across the lattice modules:
//   - LattRect/LattCube (geometry descriptors): enumerate lattice points and
//     mix body results. See the contract in LattRect.js.
//   - The HOST: naming, scoping, the per-instance body function, coord/body
//     expression emission, texture-dims declarations, helper registration.
//   - THIS module: the pieces that are identical for every host — the shared
//     hash/rand WGSL functions and the blend-factor lowering.
//
// The rand helpers reference `_uto_seed_salt` (project seed salt), declared
// in the shared float preamble (WGSL_PREAMBLE_FLOAT) — present in both field
// and formation shaders. Zero salt is a no-op.
//
// IMPORTANT: these WGSL strings are emitted into kernels whose source feeds
// pipeline-cache keys. Any textual change here recompiles every LATT kernel
// and shifts noise output if the math changes — treat the function bodies as
// frozen unless a change in noise output is the explicit intent.
// =============================================================================

/**
 * Shared lattice hash/rand helpers (2D lattice points), emitted at most once
 * per kernel by the host. Same hash, same per-channel seeds, same [-1,1]
 * range as the historical per-instance copies.
 */
export const LATT_COMMON_HELPERS_WGSL = `
fn _latt_hash(x: u32) -> u32 {
  var h = x;
  h = (h ^ 61u) ^ (h >> 16u);
  h = h + (h << 3u);
  h = h ^ (h >> 4u);
  h = h * 668265263u;
  h = h ^ (h >> 15u);
  return h;
}

fn _latt_rand_scalar(p: vec2<i32>, seed: u32) -> f32 {
  let ux = bitcast<u32>(p.x);
  let uy = bitcast<u32>(p.y);

  let h = _latt_hash(
    (ux * 374761393u) ^
    (uy * 668265263u) ^
    (seed * 2246822519u) ^
    (_uto_seed_salt.x ^ _uto_seed_salt.y ^ _uto_seed_salt.z)  // project seed salt; 0 = no-op
  );

  return (f32(h) / 4294967295.0) * 2.0 - 1.0;
}

fn _latt_rand_vec3(p: vec2<i32>) -> vec3<f32> {
  return vec3<f32>(
    _latt_rand_scalar(p, 1u),
    _latt_rand_scalar(p, 2u),
    _latt_rand_scalar(p, 3u)
  );
}
`.trim();

/**
 * 3D lattice-point rand variants, emitted only when a geometry declares
 * `needsRand3D` (CUBE). Kept separate from the 2D pair so RECT-only kernels
 * stay byte-identical and RECT noise output never shifts.
 */
export const LATT_RAND3D_HELPERS_WGSL = `
fn _latt_rand_scalar_3d(p: vec3<i32>, seed: u32) -> f32 {
  let ux = bitcast<u32>(p.x);
  let uy = bitcast<u32>(p.y);
  let uz = bitcast<u32>(p.z);

  let h = _latt_hash(
    (ux * 374761393u) ^
    (uy * 668265263u) ^
    (uz * 2654435761u) ^
    (seed * 2246822519u) ^
    (_uto_seed_salt.x ^ _uto_seed_salt.y ^ _uto_seed_salt.z)  // project seed salt; 0 = no-op
  );

  return (f32(h) / 4294967295.0) * 2.0 - 1.0;
}

fn _latt_rand_vec3_3d(p: vec3<i32>) -> vec3<f32> {
  return vec3<f32>(
    _latt_rand_scalar_3d(p, 1u),
    _latt_rand_scalar_3d(p, 2u),
    _latt_rand_scalar_3d(p, 3u)
  );
}
`.trim();

/**
 * Blend-factor lowering: LATT blend enum -> WGSL expression in terms of a
 * local named `Pf` that the geometry descriptor declares (componentwise, so
 * it works for vec2 or vec3 Pf alike). Unknown blends throw — the parser
 * validates blends against the lexicon, so this is a defensive backstop.
 */
export function lattBlendExpr(blend) {
   if (blend === "LINEAR") {
      return "Pf";
   }

   if (blend === "CUBIC") {
      return `(Pf * Pf * (3.0 - 2.0 * Pf))`;
   }

   if (blend === "QUINTIC") {
      return `(Pf * Pf * Pf * (Pf * (Pf * 6.0 - 15.0) + 10.0))`;
   }

   throw new Error(`[LattShared] Unsupported LATT blend "${blend}".`);
}
