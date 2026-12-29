/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattEmitter.js
// =============================================================================
// The one implementation of LATT, for fields and formations.
//
// A LATT becomes two functions: the body (evaluated at one lattice point) and
// the scaffold (visits the points around a coordinate and combines the
// results; written by the geometry, see LattRect.js). The coordinate is
// computed where the LATT is used and passed in, so it can use anything that
// is in scope there.
//
// What differs between a field kernel and a formation shader is how an
// expression becomes WGSL. The host supplies that:
//
//   leaf      (ast) => { expr, isVec3 }: any expression as f32 WGSL at the call
//             site, for the coordinate
//   params    what the body needs from around it: [{ name, type, arg }], where
//             `arg` is the value at the call site
//   bodyExpr  the body, as a vec3<f32> expression inside the body function
//   bodyDecls optional statements the body function starts with
// =============================================================================

import { backendName, builtinsForScope } from "../../lang/lexiconQueries.js";
import { getLatticeGeometry } from "./LatticeGeometries.js";
import { LATT_COORD_WGSL, emitExactCoord, exactSwizzles } from "./LattCoord.js";
import { vec3f } from "../WGSLRegistry_f32.js";
import { LATT_COMMON_HELPERS_WGSL, LATT_RAND3D_HELPERS_WGSL, lattBlendExpr } from "./LattShared.js";

const POINT = backendName("latticePoint");
const OFFSET = backendName("latticeOffset");
const RANDOM = backendName("latticeRandom");

/** The names a LATT body can use (P, D, R) -> their WGSL locals. */
export const LATT_SYMBOLS = Object.freeze(
   Object.fromEntries(builtinsForScope("lattice").map(({ dsl, backend }) => [dsl, backend]))
);

/** The blend tags that take every nearby point as it is, instead of interpolating. */
const LATT_COMBINE = Object.freeze({
   MIN: { start: "1e20", step: (val) => `min(acc, ${val})` },
   MAX: { start: "-1e20", step: (val) => `max(acc, ${val})` },
   SUM: { start: "0.0", step: (val) => `acc + ${val}` },
});

export class LattEmitter {
   constructor() {
      /** WGSL functions to place in the shader, in the order they were needed. */
      this.fns = [];
      this._names = new Map();   // source with a placeholder name -> function name
   }

   /** The geometry a node asks for; throws if this engine has none by that name. */
   static geometryOf(node) {
      const geometry = getLatticeGeometry(node.geometry || "RECT");
      if (!geometry) throw new Error(`[LATT] Unsupported geometry "${node.geometry}".`);
      return geometry;
   }

   /** @returns {string} the call, a vec3<f32> expression */
   emit(node, { leaf, params, bodyExpr, bodyDecls = "" }) {
      const geometry = LattEmitter.geometryOf(node);

      this._share(LATT_COMMON_HELPERS_WGSL);
      if (geometry.needsRand3D) this._share(LATT_RAND3D_HELPERS_WGSL);

      const fnName = "__LATT_FN__";
      const list = (render) => params.map(render).join(", ");
      const names = list((p) => p.name);

      const body = `
fn ${fnName}_body(
  ${POINT} : vec3<f32>,
  ${OFFSET} : vec3<f32>,
  ${RANDOM} : vec3<f32>,
  ${list((p) => `${p.name}: ${p.type}`)}
) -> vec3<f32> {
${bodyDecls}  return ${bodyExpr};
}`.trim();

      const blend = node.blend || "QUINTIC";
      const combine = LATT_COMBINE[blend];
      const { type, prelude, point, offset, coord } = this._coordinate(node, leaf, geometry, Boolean(combine));

      // The body at the lattice point `step` away from `cell`: the same step as f32 and i32 vectors.
      const evaluate = (step, istep) => {
         const random = geometry.planar
            ? `_latt_rand_vec3(cell.xy + (${istep}).xy)`
            : `_latt_rand_vec3_3d(cell + ${istep})`;
         return `${fnName}_body(${point(step, istep)}, ${offset(step)}, ${random}, ${names})`;
      };
      const sig = `lattCoordIn: ${type}, ${list((p) => `${p.name}: ${p.type}`)}`;

      const scaffold = combine
         ? this._combineScaffold({ fnName, sig, prelude, evaluate, combine, planar: geometry.planar })
         : geometry.emitScaffold({
            fnName,
            sig,
            prelude,
            blendExpr: lattBlendExpr(blend),
            at: (dx, dy, dz = 0) => evaluate(`vec3<f32>(${dx}.0, ${dy}.0, ${dz}.0)`, `vec3<i32>(${dx}, ${dy}, ${dz})`),
         });

      const name = this._intern(`${body}\n\n${scaffold}`, geometry.name);
      return `${name}(${coord}, ${list((p) => p.arg)})`;
   }

   /**
    * MIN, MAX, SUM: the body at every lattice point next to the nearest one
    * (3 per axis: 9 for a 2D lattice, 27 for a 3D one), without weights.
    *
    * A layer of 9 is written out and only z is a loop: a loop over all 27 runs
    * at half the speed, and 27 written out compile slower for no gain.
    */
   _combineScaffold({ fnName, sig, prelude, evaluate, combine, planar }) {
      const { start, step } = combine;
      const layer = [];
      for (const y of [-1, 0, 1]) {
         for (const x of [-1, 0, 1]) {
            const val = planar
               ? evaluate(`vec3<f32>(${x}.0, ${y}.0, 0.0)`, `vec3<i32>(${x}, ${y}, 0)`)
               : evaluate(`vec3<f32>(${x}.0, ${y}.0, f32(layer))`, `vec3<i32>(${x}, ${y}, layer)`);
            layer.push(`  acc = ${step(val)};`);
         }
      }
      const points = layer.join("\n");
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  var acc = vec3<f32>(${start});
${planar ? points : `  for (var layer = -1; layer <= 1; layer++) {\n${points}\n  }`}
  return acc;
}`.trim();
   }

   /**
    * How the coordinate reaches the scaffold, which works with `cell`
    * (vec3<i32>), a lattice point, and `Pf`, the offset from it. That is the
    * point below the coordinate and 0..1, or with `nearest` the closest point
    * and -0.5..0.5.
    *
    * GLOBAL carries it as those two, see LattCoord.js. LOCAL is one f32 vector.
    */
   _coordinate(node, leaf, geometry, nearest) {
      if (node.precision === "LOCAL") {
         return {
            type: "vec3<f32>",
            coord: vec3f(leaf(node.coord)),
            // Not named Q: that is the fixed-point scale in INT preambles.
            prelude: `  let lattCoord = ${geometry.planar ? "vec3<f32>(lattCoordIn.xy, 0.0)" : "lattCoordIn"};
  let Pi = floor(lattCoord${nearest ? " + vec3<f32>(0.5)" : ""});
  let Pf = ${nearest ? "lattCoord - Pi" : "fract(lattCoord)"};
  let cell = vec3<i32>(Pi);`,
            point: (step) => `Pi + ${step}`,
            offset: (step) => `lattCoord - (Pi + ${step})`,
         };
      }

      const coord = emitExactCoord(node.coord, leaf);
      this._share(LATT_COORD_WGSL);
      exactSwizzles(coord).forEach((fn) => this._share(fn));
      const cell = geometry.planar ? "vec3<i32>(lattCoordIn.i.xy, 0)" : "lattCoordIn.i";
      const past = `_fx_fract(lattCoordIn)${geometry.planar ? " * vec3<f32>(1.0, 1.0, 0.0)" : ""}`;
      return {
         type: "_Fx",
         coord,
         prelude: nearest
            ? `  let past = ${past};
  let up = past >= vec3<f32>(0.5);
  let cell = ${cell} + vec3<i32>(up);
  let Pf = past - vec3<f32>(up);`
            : `  let cell = ${cell};
  let Pf = ${past};`,
         point: (_step, istep) => `vec3<f32>(cell + ${istep})`,
         offset: (step) => `Pf - ${step}`,
      };
   }

   /** All functions, ready to place in a shader; empty when there is no LATT. */
   declarations() {
      return this.fns.length ? `\n${this.fns.join("\n\n")}\n` : "";
   }

   _share(source) {
      if (!this.fns.includes(source)) this.fns.push(source);
   }

   /** Identical LATTs (a macro used twice, octaves of one noise) share one function. */
   _intern(source, geometryName) {
      let name = this._names.get(source);
      if (!name) {
         name = `_latt_${geometryName.toLowerCase()}_${this._names.size}`;
         this._names.set(source, name);
         this.fns.push(source.replaceAll("__LATT_FN__", name));
      }
      return name;
   }
}
