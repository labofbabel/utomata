/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// PlaytohGeometry.js
// Instance meshes from the `playtoh` surface-of-revolution generator, in the
// { vertexData, indexData, layout } shape InstanceFormation uses: interleaved
// [px,py,pz, nx,ny,nz, u,v], 32-byte stride, Uint32 indices, normals included.
// get() maps a named primitive to playtoh parameters; fromVectors() takes the
// two vectors a sketch gives: [profile, bias, silhouette] and
// [rings, loops, twist].

import { generate, presets } from "../vendor/playtoh.js";

// Fallback only. The actual mode is driven per-formation by the `shade` prop
// (SMOOTH -> "smooth", FACE -> "faceted"), passed in via get()/fromVectors().
const SHADING_MODE = "faceted"

// Named primitives as playtoh parameters.
const PRIMITIVE_PARAMS = {
   CUBE: { profile: 0.707, bias: 1,     ratio: -0.4615385, rings: 0,  segments: 4,  normals: SHADING_MODE },
   CONE: { profile: 1, bias: 0, ratio: 0.385, rings: 0, segments: 8, twist: 0, radius: 1, normals: SHADING_MODE },
   ICO: { profile: 1,    bias: 0.448, ratio: -0.016, rings: 1,  segments: 5,  twist: -0.5, normals: SHADING_MODE },
   QUAD: { profile: 1,    bias: 0,     ratio: -0.4615385, rings: 0,  segments: 2,  normals: SHADING_MODE },
   SPHERE : { profile: 1,  bias: 0.0, ratio: 0.0, rings: 4,  segments: 16,  twist: 0, normals: SHADING_MODE },
};

export class PlaytohGeometry {
   /**
    * @param {string} primitive  e.g. "CUBE" | "CONE" | "ICOSPHERE"
    * @returns {{ vertexData: Float32Array, indexData: Uint32Array, layout: object }}
    */
   static get(primitive = "", opts = {}) {
      const key = (primitive || "").toUpperCase();
      const params = PRIMITIVE_PARAMS[key] || presets.sphere;
      // `normals` (the formation's shade) overrides the preset's baked mode.
      return PlaytohGeometry._build({ ...params, normals: opts.normals ?? params.normals ?? SHADING_MODE });
   }

   /**
    * Geometry from the two playtoh vectors a sketch gives.
    * @param {[number,number,number]} form     [profile, bias, silhouette]
    * @param {[number,number,number]} lattice   [rings, loops(segments), twist]
    * @param {{ radius?: number, normals?: "smooth"|"faceted" }} [opts]
    */
   static fromVectors(form, lattice, opts = {}) {
      const [profile, bias, ratio] = form;
      const [rings, segments, twist] = lattice;
      return PlaytohGeometry._build({
         profile, bias, ratio,
         rings, segments, twist,
         radius: opts.radius ?? 1,
         normals: opts.normals ?? SHADING_MODE,
      });
   }

   static _build(params) {
      // utomata convention: face-forward n-gons + unit scale (lib stays Y-up;
      // rotate to Z elsewhere / via instance transform if needed).
      const mesh = generate({ ...params, phaseAlign: true, normalizeScale: true });
      const it = mesh.interleaved(); // { data, stride:32, attributes, indices }
      return {
         vertexData: it.data,
         indexData: mesh.indices,
         layout: {
            arrayStrideBytes: it.stride, // 32
            attributes: {
               posLoc: 0,
               nrmLoc: 1,
               uvLoc: 2,
               posOffsetBytes: it.attributes.position.offset, // 0
               nrmOffsetBytes: it.attributes.normal.offset, // 12
               uvOffsetBytes: it.attributes.uv.offset, // 24
            },
         },
      };
   }
}
