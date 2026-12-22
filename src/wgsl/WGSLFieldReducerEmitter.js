/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ============================================================
// WGSLFieldReducerEmitter
// ============================================================
//
// Reducer and lattice emission for the field backend.
//
// These constructs differ from inline expressions in one important way:
// they emit *additional helper functions* into the kernel and return a
// call-expression that references the helper. The orchestrator collects
// the emitted helpers and inlines them into the final kernel.
//
// Responsibilities:
//   - Emit reducer body helper functions (SUM, AVG, MIN, MAX over
//     relative window or absolute rect).
//   - Emit lattice helper functions. Geometry scaffolds (BOX, CUBE) live
//     in ./lattice/ as registered descriptors; this file is the host that
//     owns the body function, shared rand helpers, blends, and naming.
//   - Track emitted helpers in reducerFns and latticeFns for the
//     orchestrator to pick up after compile.
//
// Cyclic reference handling: this emitter holds a reference to the
// expression emitter (`this.expressions`) because reducer bodies and
// lattice coordinate/body expressions are emitted via that emitter.
// The reference is set by the orchestrator after both are constructed.
//
// Behavior is preserved byte-for-byte from the pre-split implementation.



import {
   enumConstants,
   getReducerOps,
   reducerArity,
   backendName,
   builtinsForScope,
} from "../lang/lexiconQueries.js";

import { getLatticeGeometry } from "./lattice/LatticeGeometries.js";
import {
   LATT_COMMON_HELPERS_WGSL,
   LATT_RAND3D_HELPERS_WGSL,
   lattBlendExpr,
} from "./lattice/LattShared.js";

const FIELD_MODE = enumConstants("arith");
const FIELD_SAMPLE = enumConstants("sample");

// WGSL identifiers for the kernel built-ins. These are the STABLE INTERNAL
// names (the lexicon's builtin keys), addressed by key — independent of the DSL
// spelling, so a DSL rename (e.g. N -> V) leaves codegen untouched. The body's
// symbol map (DSL spelling -> these names) is built separately via
// builtinsForScope, which tracks the current spelling.
const SAMPLE_VALUE = backendName("sampleValue");
const SOURCE_COORD = backendName("sourceCoord");
const DEST_COORD = backendName("destCoord");
const LATTICE_POINT = backendName("latticePoint");
const LATTICE_OFFSET = backendName("latticeOffset");
const LATTICE_RANDOM = backendName("latticeRandom");


export class WGSLFieldReducerEmitter {
   constructor({ profile, program }) {
      this.profile = profile;
      this.program = program;

      this.depNames = program.dependencies || [];

      // Expression emitter is wired in after construction.
      this.expressions = null;

      // Collected helper sources, consumed by the orchestrator.
      this.reducerFns = [];
      this.latticeFns = [];

      // Lattice bookkeeping: shared hash/rand helpers are emitted once per
      // kernel (not per LATT instance), and instance names use their own
      // counter (latticeFns.length also counts the shared block).
      this._latticeCommonEmitted = false;
      this._lattice3DRandEmitted = false;
      this._latticeCount = 0;

      // Reducer dedup (perf): aliases are macro-expanded, so an alias
      // containing a reducer re-emits it at EVERY reference — alias reuse
      // multiplies identical full-window loops (a canonical boids sketch
      // expands 5 unique reducers into 14 copies). Identical emitted
      // sources collapse to one helper here; the backend then hoists each
      // unique call into a single `let` per phase (see
      // WGSLFieldBackend._hoistHelperCalls), so the loop EXECUTES once too.
      this._reducerSourceCache = new Map();
      this._reducerCount = 0;

      // Lattice dedup: same rationale and mechanism as the reducer cache —
      // an alias holding a LATT re-emits it at every reference; identical
      // sources intern to one helper pair, and the backend's call hoist
      // then collapses the executions too (same fn name = same hoist slot).
      this._latticeSourceCache = new Map();
   }

   setExpressionEmitter(expressions) {
      this.expressions = expressions;
   }

   reset() {
      this.reducerFns = [];
      this.latticeFns = [];
      this._latticeCommonEmitted = false;
      this._lattice3DRandEmitted = false;
      this._latticeCount = 0;
      this._reducerSourceCache = new Map();
      this._reducerCount = 0;
      this._latticeSourceCache = new Map();
   }

   /**
    * Register a reducer helper, deduplicating by source. The candidate
    * source is built with the placeholder name; identical reducers (same
    * target, window, body — the macro-expansion case) reuse the existing
    * helper instead of emitting a copy.
    */
   _internReducerFn(srcWithPlaceholder) {
      const cached = this._reducerSourceCache.get(srcWithPlaceholder);
      if (cached) return cached;

      const fnName = `_reduce_${this._reducerCount++}`;
      this.reducerFns.push(srcWithPlaceholder.replaceAll("__REDUCER_FN__", fnName));
      this._reducerSourceCache.set(srcWithPlaceholder, fnName);
      return fnName;
   }

   // ============================================================
   // Helper-local textureDimensions handling
   // ============================================================
   //
   // Helper functions (reducer bodies, lattice helpers) live outside the
   // main kernel, so any `${tex}Dims` locals declared in `main` are out
   // of scope inside helpers. Each helper must declare its own copies.
   //
   // Earlier this used a snapshot-diff against `usedTextures`, but that
   // is broken: `usedTextures` is monotonic across all helpers in a
   // compile, so once one helper has caused `posTex` to enter the set,
   // a later helper sees it as "not new" and fails to declare its dims
   // even when its own body uses `posTexDims`. (This is the actual cause
   // of `unresolved 'posTexDims'` errors in programs with multiple
   // reducers that share a dependency through dynamic rect aliases.)
   //
   // The robust strategy is to scan the helper's actual content strings
   // for `${tex}Dims` identifier references and declare exactly those.
   //
   // `contentStrings` is an array of WGSL fragments that will be
   // interpolated into the helper. We scan their concatenation for
   // identifiers ending in `Dims` (with a word boundary on each side) and
   // emit a declaration for each unique one.
   //
   // The target tex's dims (if any) is declared separately by
   // `targetDimsDecl` at the helper site, so we exclude it here to avoid
   // duplicate `let` declarations.

   _emitHelperTexDimsDecls(contentStrings, targetTexName = null) {
      const concatenated = contentStrings.filter(Boolean).join("\n");

      // Find every `<word>TexDims` (matches `posTexDims`, `splatTexDims`,
      // `viewport_mainTexDims`, etc.) and the corresponding base texture
      // identifier `<word>Tex`. We require the trailing `Dims` and a
      // preceding word boundary to avoid false matches.
      const dimsRe = /\b([A-Za-z_][A-Za-z0-9_]*Tex)Dims\b/g;

      const needed = new Set();
      let match;
      while ((match = dimsRe.exec(concatenated)) !== null) {
         needed.add(match[1]);
      }

      const excluded = new Set();
      if (targetTexName) {
         excluded.add(targetTexName);
      }

      // Sort for deterministic output (helpful for diff stability).
      const ordered = [...needed].filter(tex => !excluded.has(tex)).sort();

      return ordered
         .map(tex => `  let ${tex}Dims = textureDimensions(${tex});`)
         .join("\n");
   }

   // Backwards-compat shim. Existing call sites pass `usedBefore` as the
   // first arg; if they do, we fall back to the old set-diff behavior so
   // any unconverted call still works as before. New call sites should
   // pass an array of content strings instead.
   _emitBodyTexDimsDecls(firstArg, targetTexName = null) {
      if (Array.isArray(firstArg)) {
         return this._emitHelperTexDimsDecls(firstArg, targetTexName);
      }
      // Legacy snapshot-diff path (kept temporarily; soft-deprecated).
      const usedBefore = firstArg;
      const usedInside = [...this.expressions.usedTextures]
         .filter(tex => !usedBefore.has(tex));
      const excluded = new Set(["inputTex"]);
      if (targetTexName) excluded.add(targetTexName);
      return usedInside
         .filter(tex => !excluded.has(tex))
         .map(tex => `  let ${tex}Dims = textureDimensions(${tex});`)
         .join("\n");
   }

   // ============================================================
   // Reducer
   // ============================================================

   /**
    * Axes of a grid that hold a single cell. A relative window contributes
    * exactly one slice on such an axis — offset 0, the only cell there is —
    * whatever extent the window asks for. So `SUM((-1),(1))` visits 3 cells
    * on a 1D field (w, 1), 9 on a 2D field and 27 on a volume: y on a 1D
    * field follows the same rule as z on a 2D one.
    *
    * `dims` is the grid the window walks: the running field's, or the
    * source's when sampling SOURCE from another field. Sizes are known at
    * emission; a size change recompiles the kernel (and its dependents).
    * Unknown dims collapse nothing.
    */
   _singleCellAxes(dims) {
      const d = Array.isArray(dims) ? dims : [];
      const one = (v) => v != null && Number(v) === 1;
      return { x: one(d[0]), y: one(d[1]), z: d.length > 0 && one(d[2] ?? 1) };
   }

   // ------------------------------------------------------------
   // One scaffold for every reducer
   // ------------------------------------------------------------
   //
   // Every reducer — relative `( )` or absolute `[ ]`, BOX or RAD, over
   // itself or another field, from and over 1D, 2D or 3D — is one loop over
   // a WALKED GRID, with z exactly like x and y:
   //
   //   walked grid  the source's grid under `sample = SOURCE` when reducing
   //                over another field; the running field's grid otherwise
   //                (DEST, and always for a field reducing over itself).
   //   axes         x, y, plus z when the walked grid is a volume. An axis
   //                of the walked grid with one cell is one slice (offset 0,
   //                and left out of RAD's membership test).
   //   bound        the walked grid's: the source's under SOURCE, the
   //                running field's under DEST. Applied per axis.
   //   sample       the visited position in the source's grid: read with a
   //                vec3 texel for a volume, a vec2 one for a flat field. A
   //                flat field's z is its layer's centre, so a flat grid
   //                walked over a volume reads its middle plane.
   //   U            the visited cell in the source's coordinates.
   //   I            the visited cell in the running field's coordinates.
   //
   // The helper's signature follows the running field: (ix, iy, dims: vec2)
   // or (ix, iy, iz, dims: vec3). For flat fields reading flat fields the
   // emitted WGSL is the same as before z existed.

   emitReducer(node) {
      const mode = node.mode || node.lookupMode || node.coordMode || "rel";
      const isAbs = mode === "abs" || mode === "absolute";

      const kind = String(node.reducerName || "SUM").toUpperCase();
      const allowed = getReducerOps();
      if (!allowed.includes(kind)) {
         throw new Error(
            `[WGSLFieldReducerEmitter] Reducer "${kind}" not supported. Supported: ${allowed.join(", ")}.`
         );
      }

      const g = this._reducerGrid(node);
      this.expressions.usedTextures.add(g.texName);

      const args = this._normalizeReducerArgs(node);
      const valueType = this.profile.valueVec3Type();
      const countType = this.profile.mode === FIELD_MODE.INT ? "i32" : "f32";

      const { initAcc, combineLine, finalizeExpr } =
         this._emitReducerAccumulationParts({ kind, countExpr: "sampleCount", countIsRuntime: true });

      const loopSrc = isAbs
         ? this._emitAbsoluteWalk(node, g, args, { valueType, countType, combineLine })
         : this._emitRelativeWalk(node, g, args, { valueType, countType, combineLine });

      const locals = g.runIs3D
         ? `
  let cell = ${this.profile.emitCellCoord3({ ix: "ix", iy: "iy", iz: "iz", dims: "dims" })};
  let field = ${valueType}(f32(dims.x), f32(dims.y), f32(dims.z));`
         : this.expressions.emitHelperCommonLocals();

      const targetDimsDecl = g.isSelf
         ? ""
         : `  let ${g.dimsName} = textureDimensions(${g.texName});\n`;

      const bodyTexDimsDecls = this._emitHelperTexDimsDecls(loopSrc.content, g.isSelf ? null : g.texName);

      const signature = g.runIs3D
         ? "ix: u32, iy: u32, iz: u32, dims: vec3<u32>"
         : "ix: u32, iy: u32, dims: vec2<u32>";

      const fnSrc = `
fn __REDUCER_FN__(${signature}) -> ${valueType} {
  var acc : ${valueType} = ${initAcc};

${locals}
${targetDimsDecl}${bodyTexDimsDecls ? bodyTexDimsDecls + "\n" : ""}${loopSrc.prelude}
  ${loopSrc.loop}

  return ${finalizeExpr};
}
`.trim();

      const internedName = this._internReducerFn(fnSrc);
      const call = g.runIs3D ? `${internedName}(ix, iy, iz, dims)` : `${internedName}(ix, iy, dims)`;
      return this.expressions._applyVec3Swizzle(call, node.swizzle);
   }

   /** Where a reducer reads and which grid it walks (see above). */
   _reducerGrid(node) {
      const selfName = this.program.fieldName;
      const isSelf = node.fieldName == null || node.fieldName === selfName;
      const targetName = isSelf ? selfName : node.fieldName;

      if (!isSelf && !this.depNames.includes(targetName)) {
         throw new Error(
            `[WGSLFieldReducerEmitter] Reducer references #${targetName}, but it is missing from program.dependencies.`
         );
      }

      const texName = isSelf ? "inputTex" : `${targetName}Tex`;
      const policy = isSelf ? null : this.expressions.dependencyPolicy(targetName);
      const runIs3D = Boolean(this.profile.is3D);
      const srcIs3D = isSelf ? runIs3D : policy.dimensionality === "3d";
      const walkSrc = !isSelf && this.profile.sample === FIELD_SAMPLE.SOURCE;
      const sourceBound = isSelf ? this.profile.bound : policy.bound;

      return {
         isSelf, texName, runIs3D, srcIs3D, walkSrc,
         dimsName: isSelf ? "dims" : `${texName}Dims`,
         walkIs3D: walkSrc ? srcIs3D : runIs3D,
         one: this._singleCellAxes(walkSrc ? this.program.dependencyDims?.[targetName] : this.program.size),
         sourceCoordDom: isSelf ? this.profile.coordDom : policy.coordDom,
         sourceBound,
         walkedBound: walkSrc ? sourceBound : this.profile.bound,
         sampleMode: isSelf ? this.profile.mode : this.expressions.dependencySampleMode(targetName),
      };
   }

   /** The running cell's unit coordinate on an axis; a flat field's z is 0.5. */
   _runUnit(axis, g) {
      if (axis === "z" && !g.runIs3D) return "0.5";
      return `(f32(i${axis}) + 0.5) / f32(dims.${axis})`;
   }

   /** V, U and I for the visited texel (sx, sy[, sz]); `b` names the running-grid position under DEST. */
   _visitExprs(g, { bx, by, bz }) {
      const rawSample = `${this.expressions.loadTexel(
         g.texName,
         g.srcIs3D ? "vec3<i32>(sx, sy, sz)" : "vec2<i32>(sx, sy)",
         g.walkedBound
      )}.rgb`;
      const sampleAtExpr = this.expressions.emitTextureSampleToCurrentValue(rawSample, g.sampleMode);

      // Signed texel indices: under ZERO a visited position can lie outside
      // the field, and U / I are then that outside position (u32() of a
      // negative index would wrap to ~4e9).
      const scExpr = this.profile.emitCellCoord3In({
         ix: "sx",
         iy: "sy",
         iz: "sz",
         dims: g.dimsName,
         coordDom: g.sourceCoordDom,
         is3D: g.srcIs3D,
      });

      let dcExpr;
      if (g.walkSrc) {
         // The source position, re-expressed in the running field's frame.
         const cd = this.profile.coordDom;
         const toDom = (axis) => this.profile._unitScalarToDomainCoordWith(`((f32(s${axis}) + 0.5) / f32(${g.dimsName}.${axis}))`, cd);
         dcExpr = `vec3<f32>(
    ${toDom("x")},
    ${toDom("y")},
    ${g.srcIs3D ? toDom("z") : this.profile.flatZCoord(cd)}
  )`;
      } else {
         dcExpr = this.profile.emitCellCoord3In({
            ix: bx,
            iy: by,
            iz: bz,
            dims: "dims",
            coordDom: this.profile.coordDom,
            is3D: g.runIs3D,
         });
      }
      return { sampleAtExpr, scExpr, dcExpr };
   }

   /** Source texel from a running-grid position (DEST): the unit coordinate is the interlingua. */
   _destToSource(axis, b, g) {
      return `i32(floor((f32(${b}) + 0.5) / f32(dims.${axis}) * f32(${g.dimsName}.${axis})))`;
   }

   // ---- relative: offsets from the running cell ------------------------------

   _emitRelativeWalk(node, g, args, { valueType, countType, combineLine }) {
      // Texel decls inside the loop, per axis.
      const decls = [];
      if (g.walkSrc) {
         // SOURCE: start at the running cell mapped into the source's grid,
         // step in the source's grid, wrap with the source's bound.
         for (const a of ["x", "y", "z"]) {
            if (a === "z" && !g.srcIs3D) continue;
            const start = `i32(floor(${this._runUnit(a, g)} * f32(${g.dimsName}.${a})))`;
            decls.push(`let s${a} = ${this.profile.wrapTexelWith(`(${start} + r${a})`, `${g.dimsName}.${a}`, g.sourceBound)};`);
         }
      } else if (g.isSelf) {
         for (const a of ["x", "y", "z"]) {
            if (a === "z" && !g.runIs3D) continue;
            decls.push(`let s${a} = ${this.profile.wrapTexel(`(i32(i${a}) + r${a})`, `dims.${a}`)};`);
         }
      } else {
         // DEST: step in the running field's grid with its bound, then map
         // each position into the source.
         for (const a of ["x", "y", "z"]) {
            const runHas = a !== "z" || g.runIs3D;
            const srcHas = a !== "z" || g.srcIs3D;
            if (runHas) {
               const b = this.profile.wrapTexel(`(i32(i${a}) + r${a})`, `dims.${a}`);
               decls.push(srcHas
                  ? `let b${a} = ${b};\n      let s${a} = ${this._destToSource(a, `b${a}`, g)};`
                  : `let b${a} = ${b};`);
            } else if (srcHas) {
               // A flat running field over a volume: its one layer, mapped.
               decls.push(`let s${a} = i32(floor(0.5 * f32(${g.dimsName}.${a})));`);
            }
         }
      }

      const b = g.isSelf ? "s" : "b";
      const { sampleAtExpr, scExpr, dcExpr } = this._visitExprs(g, { bx: `${b}x`, by: `${b}y`, bz: `${b}z` });
      const bodyExpr = this._emitReducerBodyExpr(node);
      const z = g.walkIs3D;
      const inner = `      ${decls.join("\n      ")}
      let ${SAMPLE_VALUE} : ${valueType} = ${sampleAtExpr};
      let ${SOURCE_COORD} = ${scExpr};
      let ${DEST_COORD} = ${dcExpr};      let val : ${valueType} = ${bodyExpr};

${combineLine}`;

      let loop;
      if (args.shape === "BOX") {
         const bound = (axis, arg) => g.one[axis] ? "0" : `i32(round(${arg}))`;
         loop = `
  let rx0 = ${bound("x", args.x0)};
  let ry0 = ${bound("y", args.y0)};${z ? `\n  let rz0 = ${bound("z", args.z0)};` : ""}
  let rx1 = ${bound("x", args.x1)};
  let ry1 = ${bound("y", args.y1)};${z ? `\n  let rz1 = ${bound("z", args.z1)};` : ""}

  let count_x = max(0, rx1 - rx0 + 1);
  let count_y = max(0, ry1 - ry0 + 1);${z ? "\n  let count_z = max(0, rz1 - rz0 + 1);" : ""}
  let sampleCount : ${countType} = ${countType}(count_x * count_y${z ? " * count_z" : ""});
${z ? "\n  for (var rz: i32 = rz0; rz <= rz1; rz = rz + 1) {" : ""}
  for (var ry: i32 = ry0; ry <= ry1; ry = ry + 1) {
    for (var rx: i32 = rx0; rx <= rx1; rx = rx + 1) {
${inner}
    }
  }${z ? "\n  }" : ""}`.trim();
      } else {
         // RAD: radius in cell steps, fractional, never rounded (a
         // half-integer radius is the tie-free form).
         // i32() truncation is floor() for a non-negative radius: the tight
         // loop bound, since |d| <= r implies |d| <= floor(r).
         const axes = z ? ["x", "y", "z"] : ["x", "y"];
         const reject = this._emitRadRejectTest(axes.map((a) => `f32(r${a})`), axes.map((a) => `rad_${a}`));
         loop = `
  let rad_x = max(${args.rx}, 0.0);
  let rad_y = max(${args.ry}, 0.0);${z ? `\n  let rad_z = max(${args.rz}, 0.0);` : ""}
  let ri_x = ${g.one.x ? "0" : "i32(rad_x)"};
  let ri_y = ${g.one.y ? "0" : "i32(rad_y)"};${z ? "\n  let ri_z = i32(rad_z);" : ""}
  var sampleCount : ${countType} = ${countType}(0);
${z ? "\n  for (var rz: i32 = -ri_z; rz <= ri_z; rz = rz + 1) {" : ""}
  for (var ry: i32 = -ri_y; ry <= ri_y; ry = ry + 1) {
    for (var rx: i32 = -ri_x; rx <= ri_x; rx = rx + 1) {
      if (${reject}) { continue; }
${inner}
      sampleCount = sampleCount + ${countType}(1);
    }
  }${z ? "\n  }" : ""}`.trim();
      }

      return {
         prelude: "",
         loop,
         content: [sampleAtExpr, scExpr, dcExpr, bodyExpr,
            args.x0 ?? "", args.y0 ?? "", args.z0 ?? "",
            args.x1 ?? "", args.y1 ?? "", args.z1 ?? "",
            args.rx ?? "", args.ry ?? "", args.rz ?? "",
            args.cx ?? "", args.cy ?? "", args.cz ?? ""],
      };
   }

   // ---- absolute: a region in the running field's coordinates ----------------
   //
   // Corners (BOX) or centre ± radius (RAD) are written in the running
   // field's coord_dom. SOURCE walks the source's texels inside that region
   // ("integrate over the source": each reached once); DEST walks the
   // running field's texels and resamples the source at each.

   _emitAbsoluteWalk(node, g, args, { valueType, countType, combineLine }) {
      const cd = this.profile.coordDom;
      const toUnit = (expr) => this.profile._domainCoordScalarToUnitWith(expr, cd);
      const z = g.walkIs3D;
      const axes = z ? ["x", "y", "z"] : ["x", "y"];
      const unitName = { x: "u", y: "v", z: "w" };

      const lo = {}, hi = {};
      let discTest = "";
      if (args.shape === "BOX") {
         for (const a of axes) { lo[a] = toUnit(args[`${a}0`]); hi[a] = toUnit(args[`${a}1`]); }
      } else {
         for (const a of axes) {
            lo[a] = toUnit(`((${args[`c${a}`]}) - (${args[`r${a}`]}))`);
            hi[a] = toUnit(`((${args[`c${a}`]}) + (${args[`r${a}`]}))`);
         }
         // Membership in the running field's frame (I), on the walked
         // grid's axes that have more than one cell.
         const m = axes.filter((a) => !g.one[a]);
         const reject = this._emitRadRejectTest(m.map((a) => `_d${a}`), m.map((a) => `_r${a}`));
         discTest = `
${m.map((a) => `      let _c${a} = ${args[`c${a}`]};`).join("\n")}
${m.map((a) => `      let _r${a} = max(${args[`r${a}`]}, 0.0);`).join("\n")}
${m.map((a) => `      let _d${a} = ${DEST_COORD}.${a} - _c${a};`).join("\n")}
      if (${m.length ? reject : "false"}) { continue; }`;
      }

      const prelude = `  ${axes.map((a) => `let ${unitName[a]}0_raw = ${lo[a]};\n  let ${unitName[a]}1_raw = ${hi[a]};`).join("\n  ")}\n`;

      const countDeclaration = args.shape === "RAD"
         ? `var sampleCount : ${countType} = ${countType}(0);`
         : `var sampleCount : ${countType} = ${countType}(count_x * count_y${z ? " * count_z" : ""});`;
      const sampleCountInc = args.shape === "RAD"
         ? `sampleCount = sampleCount + ${countType}(1);`
         : ``;

      const b = g.walkSrc ? "s" : "b";
      const { sampleAtExpr, scExpr, dcExpr } = this._visitExprs(g, { bx: "bx", by: "by", bz: "bz" });
      const bodyExpr = this._emitReducerBodyExpr(node);

      const size = g.walkSrc
         ? { x: "W", y: "H", z: "D" }
         : { x: "BW", y: "BH", z: "BD" };
      const walkDims = g.walkSrc ? g.dimsName : "dims";
      const wrap = (a) => g.walkSrc
         ? this.profile.wrapTexelWith(`(${b}${a}0_raw + k${a})`, `${walkDims}.${a}`, g.sourceBound)
         : this.profile.wrapTexel(`(${b}${a}0_raw + k${a})`, `dims.${a}`);

      // DEST: each running-grid position maps into the source.
      let mapLines = "";
      if (!g.walkSrc) {
         mapLines = `
      let sx = ${this._destToSource("x", "bx", g)};
      let sy = ${this._destToSource("y", "by", g)};`;
         if (g.srcIs3D) {
            mapLines += g.runIs3D
               ? `\n      let sz = ${this._destToSource("z", "bz", g)};`
               : `\n      let sz = i32(floor(0.5 * f32(${g.dimsName}.z)));`;
         }
      }

      const loop = `
  ${axes.map((a) => `let ${size[a]} = i32(${walkDims}.${a});`).join("\n  ")}

  ${axes.map((a) => `let ${b}${a}0_raw = i32(floor(${unitName[a]}0_raw * f32(${size[a]})));\n  let ${b}${a}1_raw = i32(floor(${unitName[a]}1_raw * f32(${size[a]})));`).join("\n  ")}

  ${axes.map((a) => `let count_${a} = max(0, min(${b}${a}1_raw - ${b}${a}0_raw + 1, ${size[a]}));`).join("\n  ")}

  ${countDeclaration}
${z ? `\n  for (var kz: i32 = 0; kz < count_z; kz = kz + 1) {\n    let ${b}z = ${wrap("z")};` : ""}
  for (var ky: i32 = 0; ky < count_y; ky = ky + 1) {
    let ${b}y = ${wrap("y")};
    for (var kx: i32 = 0; kx < count_x; kx = kx + 1) {
      let ${b}x = ${wrap("x")};${mapLines}
      let ${SAMPLE_VALUE} : ${valueType} = ${sampleAtExpr};
      let ${SOURCE_COORD} = ${scExpr};
      let ${DEST_COORD} = ${dcExpr};
      ${discTest}
      let val : ${valueType} = ${bodyExpr};

${combineLine}
      ${sampleCountInc}
    }
  }${z ? "\n  }" : ""}`.trim();

      const shapeArgs = args.shape === "BOX"
         ? [args.x0, args.y0, args.z0, args.x1, args.y1, args.z1]
         : [args.cx, args.cy, args.cz, args.rx, args.ry, args.rz];

      return {
         prelude,
         loop,
         content: [sampleAtExpr, scExpr, dcExpr, bodyExpr, ...shapeArgs],
      };
   }

   _emitReducerAccumulationParts({ kind, countExpr, countIsRuntime }) {
      if (this.profile.mode === FIELD_MODE.FLOAT) {
         return this._emitFloatReducerAccumulationParts({
            kind,
            countExpr,
            countIsRuntime,
         });
      }

      if (this.profile.mode === FIELD_MODE.INT) {
         return this._emitIntReducerAccumulationParts({
            kind,
            countExpr,
            countIsRuntime,
         });
      }

      throw new Error(
         `[WGSLFieldReducerEmitter] Reducers are not defined for mode "${this.profile.mode}".`
      );
   }

   _emitIntReducerAccumulationParts({ kind, countExpr, countIsRuntime }) {
      let initAcc;
      let combineLine;
      let finalizeExpr = "acc";

      if (kind === "SUM" || kind === "AVG") {
         initAcc = "vec3<i32>(0, 0, 0)";
         combineLine = "      acc = _qadd3(acc, val);";

         if (kind === "AVG") {
            if (countIsRuntime) {
               finalizeExpr = `_qdiv3(acc, vec3<i32>(
  max(${countExpr}, 1) * Q,
  max(${countExpr}, 1) * Q,
  max(${countExpr}, 1) * Q
))`;
            } else {
               const c = Math.max(1, Math.floor(Number(countExpr)));
               finalizeExpr = `_qdiv3(acc, vec3<i32>(${c} * Q, ${c} * Q, ${c} * Q))`;
            }
         }
      } else if (kind === "MIN") {
         initAcc = "vec3<i32>(2147483647, 2147483647, 2147483647)";
         combineLine = "      acc = min(acc, val);";
      } else if (kind === "MAX") {
         initAcc = "vec3<i32>(-2147483647, -2147483647, -2147483647)";
         combineLine = "      acc = max(acc, val);";
      } else {
         throw new Error(
            `[WGSLFieldReducerEmitter] Unsupported reducer kind "${kind}".`
         );
      }

      return { initAcc, combineLine, finalizeExpr };
   }

   _emitFloatReducerAccumulationParts({ kind, countExpr, countIsRuntime }) {
      let initAcc;
      let combineLine;
      let finalizeExpr = "acc";

      if (kind === "SUM" || kind === "AVG") {
         initAcc = "vec3<f32>(0.0, 0.0, 0.0)";
         combineLine = "      acc = acc + val;";

         if (kind === "AVG") {
            if (countIsRuntime) {
               finalizeExpr = `(acc / vec3<f32>(max(${countExpr}, 1.0)))`;
            } else {
               const c = Number(countExpr).toFixed(1);
               finalizeExpr = `(acc / vec3<f32>(${c}, ${c}, ${c}))`;
            }
         }
      } else if (kind === "MIN") {
         initAcc = "vec3<f32>(1e20, 1e20, 1e20)";
         combineLine = "      acc = min(acc, val);";
      } else if (kind === "MAX") {
         initAcc = "vec3<f32>(-1e20, -1e20, -1e20)";
         combineLine = "      acc = max(acc, val);";
      } else {
         throw new Error(
            `[WGSLFieldReducerEmitter] Unsupported reducer kind "${kind}".`
         );
      }

      return { initAcc, combineLine, finalizeExpr };
   }

   // ============================================================
   // Reducer argument normalization
   // ============================================================
   //
   // The reducer AST contract (compiler -> backend):
   //
   //   {
   //     type: "reducer",
   //     fieldName: "A" | null,
   //     reducerName: "SUM" | "AVG" | "MIN" | "MAX",
   //     shape: "BOX" | "RAD",       // default "BOX" at compiler level
   //     mode: "rel" | "abs",          // "rel" = ( ), "abs" = [ ]
   //     args: [vecAST_1, vecAST_2?],
   //     body: bodyAST,
   //     swizzle: null,
   //   }
   //
   // Argument count by (mode, shape):
   //
   //   ("abs", "BOX")  -> 2 args: [startVec, endVec].
   //   ("rel", "BOX")  -> 2 args: [startVec, endVec], integer-offset semantics.
   //   ("abs", "RAD")  -> 2 args: [centerVec, radiusVec], radii per axis.
   //   ("rel", "RAD")  -> 1 arg : [radiusVec], radii per axis; center implied
   //                     at the current cell.
   //
   // DIMENSIONALITY IS CARRIED BY THE ARGUMENT, not by the shape keyword.
   // Every radius/bound is read per axis, and an axis with zero extent
   // collapses to a single slice at offset 0 (see _emitRadRejectTest). So
   // RAD((2,3,0)) is a flat ellipse whether the field is 2D or 3D, and a
   // scalar splats to all three axes for the isotropic case.
   //
   // Each `vecAST_i` is an arbitrary vec3-valued expression that will be
   // emitted via `expressions.emitValue` and then component-extracted via
   // .x/.y at the seam. Whether the resulting WGSL is a literal or a
   // runtime expression depends on the args; count math always runs at
   // runtime so live-coded reducers respond to alias changes.
   //
   // For both shapes, returning `{ shape, mode, ...extracted }` lets the
   // emitter dispatch uniformly.

   _normalizeReducerArgs(node) {
      const shape = String(node.shape || "BOX").toUpperCase();
      const mode = node.mode === "abs" ? "abs" : "rel";

      if (shape !== "BOX" && shape !== "RAD") {
         throw new Error(
            `[WGSLFieldReducerEmitter] Unknown reducer shape "${shape}". Expected BOX or RAD.`
         );
      }

      if (!Array.isArray(node.args)) {
         throw new Error(
            `[WGSLFieldReducerEmitter] Reducer node.args must be an array of vec3 AST nodes. Got: ${JSON.stringify({
               fieldName: node.fieldName,
               reducerName: node.reducerName,
               shape: node.shape,
               mode: node.mode,
               args: node.args,
               range: node.range,
            })}`
         );
      }

      // Arity is lexicon-owned; the PARSER rejects a bad count first, with a
      // source range (see the arity gate in UtoAST._parseReducer). This guard
      // is the last line of defense for programmatically built ASTs — it
      // throws without a range, so anything reaching it surfaces as a crash
      // rather than a diagnostic. It must never be the first check.
      const expectArgs = (n) => {
         if (node.args.length !== n) {
            const ctx = JSON.stringify({
               fieldName: node.fieldName,
               reducerName: node.reducerName,
               shape: node.shape,
               mode: node.mode,
               argsLength: Array.isArray(node.args) ? node.args.length : null,
               range: node.range,
            });
            throw new Error(
               `[WGSLFieldReducerEmitter] ${mode}/${shape} reducer expects ${n} arg(s), got ${node.args.length}. Node: ${ctx}`
            );
         }
      };

      // Emit a vec3 expression for an arg, then extract scalar components.
      // Reducer args are COORD-space quantities (cell offsets / radii): the
      // iteration scaffold consumes them with f32 math (i32(round(x)),
      // radius * radius). emitCoordVec3Expr guarantees f32 shape in both
      // modes — in INT mode, value-derived args cross the coord boundary
      // (_iq_to_f32_3) while literals emit as plain f32. For FLOAT mode the
      // output is identical to the previous emitValue path.
      const emitVec = (arg, idx) => {
         try {
            return this.expressions.emitCoordVec3Expr(arg);
         } catch (err) {
            throw new Error(
               `[WGSLFieldReducerEmitter] Invalid reducer arg ${idx}: ${err.message}`
            );
         }
      };

      if (shape === "BOX") {
         expectArgs(reducerArity(shape, mode));
         const startVec = emitVec(node.args[0], 0);
         const endVec = emitVec(node.args[1], 1);
         return {
            shape,
            mode,
            startVec, endVec,
            // Scalar accessors for the bounds. z0/z1 are read only by the 3D
            // path; for a 2D-authored window `[(-1,-1),(1,1)]` the vec(...)
            // constructor pads z with 0, so the window stays in-plane.
            x0: `((${startVec}).x)`,
            y0: `((${startVec}).y)`,
            z0: `((${startVec}).z)`,
            x1: `((${endVec}).x)`,
            y1: `((${endVec}).y)`,
            z1: `((${endVec}).z)`,
         };
      }

      if (shape === "RAD") {
         if (mode === "abs") {
            expectArgs(reducerArity(shape, mode));
            const centerVec = emitVec(node.args[0], 0);
            const radiusVec = emitVec(node.args[1], 1);
            return {
               shape,
               mode,
               centerVec,
               radiusVec,
               // Per-axis radii. A zero component means "no extent on this
               // axis", which the scaffold turns into a single slice at 0.
               rx: `((${radiusVec}).x)`,
               ry: `((${radiusVec}).y)`,
               rz: `((${radiusVec}).z)`,
               cx: `((${centerVec}).x)`,
               cy: `((${centerVec}).y)`,
               cz: `((${centerVec}).z)`,
            };
         }
         // Relative RAD: center implied at current cell.
         expectArgs(reducerArity(shape, mode));
         const radiusVec = emitVec(node.args[0], 0);
         return {
            shape,
            mode,
            radiusVec,
            rx: `((${radiusVec}).x)`,
            ry: `((${radiusVec}).y)`,
            rz: `((${radiusVec}).z)`,
         };
      }

      throw new Error(`[WGSLFieldReducerEmitter] Unreachable shape "${shape}".`);
   }

   /**
    * The RAD membership test, shared by every scaffold (2D relative, 2D
    * absolute, 3D relative).
    *
    * A per-axis radius makes the region an axis-aligned ellipsoid, so the
    * test is the normalized sum of squares rather than a plain distance:
    *
    *   (dx/rx)^2 + (dy/ry)^2 + (dz/rz)^2 <= 1
    *
    * With every radius equal this reduces to the isotropic disc/sphere, so
    * the scalar spelling RAD(2) keeps its old meaning (a scalar splats to
    * all three components).
    *
    * ZERO EXTENT. A zero radius on an axis means that axis is not iterated:
    * the loop bound floor(0) collapses to a single slice at offset 0, so the
    * delta is always 0 and the term contributes nothing. The max() guard is
    * what keeps 0/0 out of the expression -- radii are runtime values, so
    * this cannot be decided at emit time. This is what makes dimensionality
    * a property of the ARGUMENT rather than of the keyword: RAD((2,3,0)) is
    * a 2D ellipse inside a 3D field, with no separate code path.
    *
    * Returns the REJECT condition, for use as `if (<cond>) { continue; }`.
    */
   _emitRadRejectTest(deltas, radii) {
      const terms = deltas.map((d, i) => {
         const r = radii[i];
         return `((${d}) * (${d})) / max((${r}) * (${r}), 1e-8)`;
      });
      return `${terms.join(" + ")} > 1.0`;
   }

   _emitReducerBodyExpr(node) {
      // A bare reducer (no body) returns the sampled value directly.
      if (!node.body) {
         return SAMPLE_VALUE;
      }

      // Build the body's symbol map straight from the lexicon: each reducer
      // built-in's DSL name maps to its WGSL local (its `backend`). Coordinate-
      // space symbols carry a space tag; value-space symbols are plain.
      const symbols = {};
      for (const { dsl, backend, role } of builtinsForScope("reducer")) {
         symbols[dsl] =
            role === "coord" ? { expr: backend, space: "coord" } : backend;
      }

      return this.expressions.pushSymbols(
         symbols,
         () => this.expressions.emitValueVec3(node.body)
      );
   }

   // ============================================================
   // Lattice
   // ============================================================

   emitLattice(node) {
      const geometry = node.geometry || "RECT";
      const blend = node.blend || "QUINTIC";

      const isLattKind = node.kind === "LATT" || node.kind == null;
      const descriptor = isLattKind ? getLatticeGeometry(geometry) : null;

      if (!descriptor) {
         throw new Error(
            `[WGSLFieldReducerEmitter] Unsupported lattice construct: kind=${node.kind}, geometry=${geometry}, blend=${blend}.`
         );
      }

      return this._emitLatt(node, descriptor, { blend });
   }

   /**
    * Geometry-agnostic LATT emission. The host owns everything that touches
    * the expression emitter or the kernel namespace: the per-instance body
    * function, the shared hash/rand helpers, blend lowering, texture-dims
    * declarations, and naming. The geometry descriptor owns exactly one
    * thing — the scaffold function that enumerates lattice points and mixes
    * body results (see the contract in lattice/LattRect.js).
    */
   _emitLatt(node, descriptor, options = {}) {
      const blend = options.blend || "QUINTIC";

      // Blend lowering is host-independent (shared with the formation host).
      const blendExpr = lattBlendExpr(blend);

      if (this.profile.mode !== FIELD_MODE.FLOAT) {
         throw new Error(
            `[WGSLFieldReducerEmitter] LATT (${descriptor.name}) is currently ported for FLOAT mode only.`
         );
      }

      this._ensureLatticeCommonHelpers();
      if (descriptor.needsRand3D) this._ensureLatticeRand3DHelpers();

      // 3D field: the lattice helpers gain an iz param + vec3 dims so the
      // executing `cell` (and thus `C` in the coord expression) carries its
      // z lane. The lattice GEOMETRY itself is coordinate-space and
      // unchanged — LATT.CUBE[C*8] just gets a real z in C per voxel. 2D
      // fields emit the exact 2D signature as before (byte-identical).
      const is3D = this.profile.is3D;
      const sig = is3D
         ? "ix: u32, iy: u32, iz: u32, dims: vec3<u32>"
         : "ix: u32, iy: u32, dims: vec2<u32>";
      const callArgs = is3D ? "ix, iy, iz, dims" : "ix, iy, dims";

      // Built with a placeholder name; interned on registration (dedup).
      const fnName = "__LATT_FN__";
      const bodyFn = `${fnName}_body`;

      const coordExpr = this.expressions.emitValue(node.coord);

      // Lattice body symbols, keyed by DSL name -> WGSL local (lexicon backend).
      // These are emitted value-space (plain), as today; the coord role in the
      // lexicon is intentionally not applied here (behaviour-preserving).
      const latticeSymbols = {};
      for (const { dsl, backend } of builtinsForScope("lattice")) {
         latticeSymbols[dsl] = backend;
      }

      const bodyExpr = this.expressions.pushSymbols(
         latticeSymbols,
         () => this.expressions.emitValueVec3(node.body)
      );

      // The body lives in its own function, so coord-referenced and
      // body-referenced texture dims are declared in their own scopes.
      const coordTexDimsDecls = this._emitHelperTexDimsDecls([coordExpr], null);
      const bodyTexDimsDecls = this._emitHelperTexDimsDecls([bodyExpr], null);

      const cellDecl = this.profile.emitCellCoord3({ ix: "ix", iy: "iy", dims: "dims" });

      const fieldDecl = `  let field = vec3<f32>(
    f32(dims.x),
    f32(dims.y),
    ${is3D ? "f32(dims.z)" : "1.0"}
  );`;

      // The per-instance body function. One corner evaluation = one call;
      // the body source is emitted exactly once per LATT instance regardless
      // of the geometry's corner count (4 bilinear, 8 trilinear, ...).
      const bodySrc = `
fn ${bodyFn}(
  ${LATTICE_POINT} : vec3<f32>,
  ${LATTICE_OFFSET} : vec3<f32>,
  ${LATTICE_RANDOM} : vec3<f32>,
  ${sig}
) -> vec3<f32> {
  let cell = ${cellDecl};
${fieldDecl}
${bodyTexDimsDecls ? bodyTexDimsDecls + "\n" : ""}
  return ${bodyExpr};
}`.trim();

      // Host-rendered pieces handed to the geometry descriptor (see the
      // contract in lattice/LattRect.js).
      const prelude = `  let cell = ${cellDecl};
${fieldDecl}
${coordTexDimsDecls ? coordTexDimsDecls + "\n" : ""}
  // NOTE: deliberately NOT named Q — that is the fixed-point scale constant
  // in INT-mode preambles. Keep lattice locals
  // out of that namespace even though LATT is FLOAT-only today.
  let lattCoord = ${coordExpr};`;

      const bodyCall = (pointExpr, randExpr) =>
         `${bodyFn}(${pointExpr}, lattCoord - ${pointExpr}, ${randExpr}, ${callArgs})`;

      const scaffoldSrc = descriptor.emitScaffold({
         fnName,
         sig,
         prelude,
         blendExpr,
         bodyCall,
      });

      // Intern by source: identical lattices (macro-expanded alias reuse)
      // collapse to one helper pair, sharing one hoisted call in main.
      const combinedSrc = `${bodySrc}\n\n${scaffoldSrc}`;
      let internedName = this._latticeSourceCache.get(combinedSrc);
      if (!internedName) {
         internedName = `_latt_${descriptor.name.toLowerCase()}_${this._latticeCount++}`;
         this.latticeFns.push(combinedSrc.replaceAll("__LATT_FN__", internedName));
         this._latticeSourceCache.set(combinedSrc, internedName);
      }

      const expr = `${internedName}(${callArgs})`;
      return this.expressions._applyVec3Swizzle(expr, node.swizzle);
   }

   /**
    * Shared lattice hash/rand helpers, emitted at most once per kernel.
    * The WGSL bodies live in lattice/LattShared.js (host-independent; the
    * formation backend injects the same block). Math unchanged from the
    * historical per-instance copies, so noise output is identical.
    */
   _ensureLatticeCommonHelpers() {
      if (this._latticeCommonEmitted) return;
      this._latticeCommonEmitted = true;

      this.latticeFns.push(LATT_COMMON_HELPERS_WGSL);
   }

   /**
    * 3D lattice-point rand variants, emitted only when a geometry declares
    * `needsRand3D` (CUBE). Gated separately so RECT-only kernels stay
    * byte-identical to their pre-CUBE form (pipeline cache hashes included),
    * and kept separate from the 2D pair so RECT noise output never shifts.
    * WGSL module-scope functions are order-independent, so this block may
    * land after earlier instance functions in latticeFns.
    */
   _ensureLatticeRand3DHelpers() {
      if (this._lattice3DRandEmitted) return;
      this._lattice3DRandEmitted = true;

      this.latticeFns.push(LATT_RAND3D_HELPERS_WGSL);
   }
}
