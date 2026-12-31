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
import { hoistCalls } from "../hoistCalls.js";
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
      if (geometry.axes === 3) this._share(LATT_RAND3D_HELPERS_WGSL);
      if (geometry.skew) this._share(geometry.skew.wgsl);

      const fnName = "__LATT_FN__";
      const list = (render) => params.map(render).join(", ");
      const names = list((p) => p.name);

      const { decls, expr } = hoistCalls(bodyExpr);
      const body = `
fn ${fnName}_body(
  ${POINT} : vec3<f32>,
  ${OFFSET} : vec3<f32>,
  ${RANDOM} : vec3<f32>,
  ${list((p) => `${p.name}: ${p.type}`)}
) -> vec3<f32> {
${bodyDecls}${decls}  return ${expr};
}`.trim();

      const blend = node.blend || "QUINTIC";
      const combine = LATT_COMBINE[blend];
      const { type, prelude, point, offset, coord } = this._coordinate(node, leaf, geometry, Boolean(combine));

      // The body at the lattice point some whole steps from `cell`; the same
      // steps as f32 and as i32 vectors.
      const evaluate = (step, istep) => {
         const random = geometry.axes < 3
            ? `_latt_rand_vec3(cell.xy + (${istep}).xy)`
            : `_latt_rand_vec3_3d(cell + ${istep})`;
         return `${fnName}_body(${point(step, istep)}, ${offset(step)}, ${random}, ${names})`;
      };
      const sig = `lattCoordIn: ${type}, ${list((p) => `${p.name}: ${p.type}`)}`;

      const scaffold = combine
         ? this._combineScaffold({ fnName, sig, prelude, evaluate, combine, geometry })
         : geometry.emitScaffold({
            fnName,
            sig,
            prelude,
            blend: (x) => lattBlendExpr(blend, x),
            at: (dx, dy, dz = 0) => typeof dx === "string"
               ? evaluate(`vec3<f32>(${dx})`, dx)
               : evaluate(`vec3<f32>(${dx}.0, ${dy}.0, ${dz}.0)`, `vec3<i32>(${dx}, ${dy}, ${dz})`),
         });

      const name = this._intern(`${body}\n\n${scaffold}`, geometry.name);
      return `${name}(${coord}, ${list((p) => p.arg)})`;
   }

   /**
    * MIN, MAX, SUM: the body at the nearest lattice point and those around it
    * (the geometry's `near`), without weights.
    *
    * In 3D a layer of 9 is written out and only z is a loop: a loop over all 27
    * runs at half the speed, and 27 written out compile slower for no gain.
    */
   _combineScaffold({ fnName, sig, prelude, evaluate, combine, geometry }) {
      const { start, step } = combine;
      const layers = geometry.axes === 3;
      const points = geometry.near.map(([x, y]) => {
         const val = layers
            ? evaluate(`vec3<f32>(${x}.0, ${y}.0, f32(layer))`, `vec3<i32>(${x}, ${y}, layer)`)
            : evaluate(`vec3<f32>(${x}.0, ${y}.0, 0.0)`, `vec3<i32>(${x}, ${y}, 0)`);
         return `  acc = ${step(val)};`;
      }).join("\n");
      return `
fn ${fnName}(${sig}) -> vec3<f32> {
${prelude}
  var acc = vec3<f32>(${start});
${layers ? `  for (var layer = -1; layer <= 1; layer++) {\n${points}\n  }` : points}
  return acc;
}`.trim();
   }

   /**
    * How the coordinate reaches the scaffold, which works with `cell`
    * (vec3<i32>), a lattice point, and `Pf`, the offset from it. That is the
    * point below the coordinate and 0..1, or with `nearest` the closest point.
    *
    * GLOBAL carries it as those two, see LattCoord.js. LOCAL is one f32 vector.
    * On a skewed lattice both are in the square grid; P and D go back through
    * `position`.
    */
   _coordinate(node, leaf, { axes, skew }, nearest) {
      const position = skew ? skew.position : (k) => k;
      const up = skew ? skew.nearest("past") : "vec3<f32>(past >= vec3<f32>(0.5))";

      if (node.precision === "LOCAL") {
         const used = ["vec3<f32>(lattCoordIn.x, 0.0, 0.0)", "vec3<f32>(lattCoordIn.xy, 0.0)", "lattCoordIn"][axes - 1];
         return {
            type: "vec3<f32>",
            coord: vec3f(leaf(node.coord)),
            // Not named Q: that is the fixed-point scale in INT preambles.
            prelude: `  let lattCoord = ${skew ? skew.index("lattCoordIn") : used};
${nearest
      ? `  let past = fract(lattCoord);
  let Pi = floor(lattCoord) + ${up};
  let Pf = lattCoord - Pi;`
      : `  let Pi = floor(lattCoord);
  let Pf = fract(lattCoord);`}
  let cell = vec3<i32>(Pi);`,
            point: (step) => position(`Pi + ${step}`),
            offset: (step) => position(`lattCoord - (Pi + ${step})`),
         };
      }

      const coord = emitExactCoord(node.coord, leaf);
      this._share(LATT_COORD_WGSL);
      exactSwizzles(coord).forEach((fn) => this._share(fn));
      if (skew) this._share(skew.exactWgsl);

      const q = skew ? "lattIndex" : "lattCoordIn";
      const cell = [`vec3<i32>(${q}.i.x, 0, 0)`, `vec3<i32>(${q}.i.xy, 0)`, `${q}.i`][axes - 1];
      const past = `_fx_fract(${q})${[" * vec3<f32>(1.0, 0.0, 0.0)", " * vec3<f32>(1.0, 1.0, 0.0)", ""][axes - 1]}`;
      return {
         type: "_Fx",
         coord,
         prelude: (skew ? `  let lattIndex = ${skew.exactIndex("lattCoordIn")};\n` : "") + (nearest
            ? `  let past = ${past};
  let up = ${up};
  let cell = ${cell} + vec3<i32>(up);
  let Pf = past - up;`
            : `  let cell = ${cell};
  let Pf = ${past};`),
         point: (_step, istep) => position(`vec3<f32>(cell + ${istep})`),
         offset: (step) => position(`Pf - ${step}`),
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
