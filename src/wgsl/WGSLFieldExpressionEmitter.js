/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ============================================================
// WGSLFieldExpressionEmitter
// ============================================================
//
// AST → WGSL expression translator for the field backend.
//
// LANGUAGE POLICY: STRICT VEC3
// ============================
// Every Utomata value is a vec3<T>. The emitter enforces this at the
// boundary with the registry:
//
//   - Every emitted expression is either scalar-shaped (a literal) or
//     vec3-shaped (everything else). The shape is tracked alongside the
//     string via _emitTypedArg(node, role), which returns {expr, isVec3}.
//
//   - Swizzles are widened on emission:
//       .x   -> .xxx     (replicate to 3 channels)
//       .xy  -> .xyy     (repeat last channel)
//       .xyz -> .xyz     (unchanged)
//     This is done by _applyVec3Swizzle. Bare applySwizzle is no longer
//     used inside the emitter; the registry-level applySwizzle is kept
//     for non-strict-vec3 callers (formation backend).
//
//   - Function-table entries receive typed args and use registry helpers
//     (vec3f, scalarf) to materialize WGSL strings. No string sniffing.
//
// LANGUAGE INVARIANT (relied upon by _isVec3Node)
// ===============================================
// All local symbols introduced by the backend are vec3<T>. Utomata has
// no user-defined variable system; every built-in identifier (cell, field,
// N, NC, P, D, R, etc.) is a vec3, and every user-defined uniform is a
// vec3. If a future feature introduces a scalar-typed local, the symbol
// record will need to carry shape info (currently a plain WGSL string).
//
// Responsibilities:
//   - Dispatch on AST node type (scalar, identifier, vector, call,
//     lookup, viewportLookup, fieldParam, reducer, lattice).
//   - Hold local symbol scope used by reducer/lattice helper bodies.
//   - Delegate reducer/lattice emission to the reducer emitter.
//
// What this file does NOT do:
//   - Build the compute kernel scaffold (orchestrator's job).
//   - Build binding layouts (orchestrator's job).
//   - Emit reducer/lattice helper function bodies (reducer emitter's job).

import {
   getFunctionTable,
   vec3f,
   scalarf,
} from "./WGSLRegistry.js";

import { enumConstants, builtinsForScope, getConstantNames } from "../lang/lexiconQueries.js";
import { builtin, DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";

const FIELD_SAMPLE = enumConstants("sample");
const FIELD_BOUND = enumConstants("bound");

// Cell-scope built-ins (the DSL `C` -> WGSL `cell`), sourced from the lexicon.
const CELL_BUILTINS = builtinsForScope("cell");
const MATH_CONSTANTS = new Set(getConstantNames());
const RANDOM_CALLS = new Set(["rand", "srand"]);


export const EXPR_ROLE = Object.freeze({
   VALUE: "VALUE",
   COORD: "COORD",
   META: "META",
});


export class WGSLFieldExpressionEmitter {
   constructor({ profile, program, uniformValues, uniformBindings, bindingLayout }) {
      this.profile = profile;
      this.program = program;
      this.uniformValues = uniformValues;
      this.uniformBindings = uniformBindings || new Map();
      this.bindingLayout = bindingLayout;

      this.depNames = program.dependencies || [];

      // Reducer emitter is wired in after construction. See setReducerEmitter.
      this.reducers = null;

      // Tracking state used by emitters and consumed by the orchestrator
      // when assembling the final kernel.
      this.usedTextures = new Set();
      this.localSymbols = [];
      this._helpers = [];   // helper functions being emitted, outermost first
      // Guarded loads used under bound = ZERO, as "2f" / "2i" / "3f" (see
      // loadTexel); the backend emits one helper per entry.
      this.zeroLoads = new Set();
   }

   /**
    * A texel read that honours `bound`. Under WRAP and CLAMP the index is
    * already inside the field, so this is a plain textureLoad. Under ZERO a
    * read outside the field must be 0, and WGSL does not promise that from
    * an out-of-bounds textureLoad (it may return any texel in the field), so
    * the read goes through `_uto_load0_*`, which checks the index.
    *
    * `bound` is the bound of the grid the index was computed in: the source's
    * when stepping in the source's grid, the running field's otherwise.
    */
   loadTexel(texName, coordExpr, bound) {
      if (bound !== FIELD_BOUND.ZERO) return `textureLoad(${texName}, ${coordExpr}, 0)`;
      const shape = this._textureShape(texName);
      this.zeroLoads.add(shape);
      return `_uto_load0_${shape}(${texName}, ${coordExpr})`;
   }

   /** "2f" / "2i" / "3f": a bound texture's dimensionality and sample type. */
   _textureShape(texName) {
      if (texName === "inputTex") {
         return `${this.profile.is3D ? 3 : 2}${this.profile.textureSampleType()[0]}`;
      }
      const policy = this.dependencyPolicy(texName.replace(/Tex$/, ""));
      return `${policy.dimensionality === "3d" ? 3 : 2}${policy.sampleType[0]}`;
   }

   setReducerEmitter(reducers) {
      this.reducers = reducers;
   }

   // ============================================================
   // Public entry points
   // ============================================================

   emitValue(node) {
      return this._emitExpression(node, EXPR_ROLE.VALUE);
   }

   /**
    * Emit a value where a vec3 must land: a field's `set` / `run`, a
    * reducer body, a lattice body. A bare scalar lifts to all three
    * channels here, as it does at every operator: `run = 1` is (1, 1, 1).
    * Without the lift the shader fails to compile (`let val : vec3<f32> =
    * 0.01;`) and the field silently stays at zero.
    */
   emitValueVec3(node) {
      const expr = this.emitValue(node);
      return this._isVec3Node(node) ? expr : `${this.profile.valueVec3Type()}(${expr})`;
   }

   /** A value with its shape, for code that lifts or picks a component itself. */
   emitValueArg(node) {
      return this._emitTypedArg(node, EXPR_ROLE.VALUE);
   }

   emitCoord(node) {
      return this._emitExpression(node, EXPR_ROLE.COORD);
   }

   emitMeta(node) {
      return this._emitExpression(node, EXPR_ROLE.META);
   }

   // ============================================================
   // Scope (used by reducer/lattice bodies)
   // ============================================================

   pushSymbols(symbols, fn) {
      this.localSymbols.push(symbols);

      try {
         return fn();
      } finally {
         this.localSymbols.pop();
      }
   }

   /**
    * Run `fn` for code that goes into a helper function of its own (a reducer,
    * a LATT body). The locals of the code around it (V, U, I, P, D, R) are out
    * of reach there, so each one the helper uses becomes a parameter, under a
    * name of its own: the helper may have locals by the same name.
    *
    * @returns {{ result: any, captures: { name: string, type: string, arg: string }[] }}
    *   `arg` is the value to pass, as written at the call site.
    */
   inHelper(fn) {
      const helper = { base: this.localSymbols.length, captures: new Map() };
      this._helpers.push(helper);
      try {
         const result = fn();
         return { result, captures: [...helper.captures.values()] };
      } finally {
         this._helpers.pop();
      }
   }

   _lookupLocalSymbol(name) {
      for (let i = this.localSymbols.length - 1; i >= 0; i--) {
         const scope = this.localSymbols[i];

         if (Object.prototype.hasOwnProperty.call(scope, name)) {
            return this._captureInto(scope[name], i);
         }
      }

      return null;
   }

   /** The local `symbol` of scope `depth`, passed down through every helper between it and here. */
   _captureInto(symbol, depth) {
      const tagged = typeof symbol === "object";
      const local = tagged ? symbol.expr : symbol;
      const isCoord = tagged && symbol.space === "coord";
      let expr = local;

      for (const { base, captures } of this._helpers) {
         if (depth >= base) continue;
         const name = `${local}_outer${depth}`;
         if (!captures.has(name)) {
            captures.set(name, { name, type: isCoord ? "vec3<f32>" : this.profile.valueVec3Type(), arg: expr });
         }
         expr = name;
      }

      return tagged ? { ...symbol, expr } : expr;
   }

   // ============================================================
   // Strict-vec3 infrastructure
   // ============================================================

   /**
    * Returns true if emitting `node` produces a vec3-shaped WGSL expression.
    *
    * Scalar literals, and unary expressions wrapping scalar-shaped operands,
    * emit scalar-shaped expressions. Every other node emits a vec3, possibly with a
    * swizzle that this emitter widens to a 3-char form (see
    * _applyVec3Swizzle), keeping the result vec3-shaped.
    *
    * Relies on the language invariant that all backend-introduced symbols
    * (locals, builtins, uniforms) are vec3.
    */
   _isVec3Node(node) {
      if (!node || typeof node.type !== "string") return false;
      if (node.type === "unary") return this._isVec3Node(node.operand);
      return node.type !== "scalar";
   }

   /**
    * Emit `node` and return a typed argument {expr, isVec3} for passing
    * to a function-table entry.
    */
   _emitTypedArg(node, role) {
      return {
         expr: this._emitExpression(node, role),
         isVec3: this._isVec3Node(node),
      };
   }

   /**
    * VALUE->COORD BOUNDARY (coordinates are f32, always). A value-space vec3 expression entering a
    * COORD-role context must cross the boundary exactly once. In FLOAT mode
    * value space IS f32, so this is the identity. In INT mode value space is
    * fixed-point vec3<i32> and converts via _iq_to_f32_3.
    *
    * Apply this to every emitter path that produces a VALUE-space vec3 and
    * can be reached with role === COORD: lookups, reducers, plain local
    * symbols, bare identifiers. Paths that are already role-aware (scalar
    * literals, calls, vectors, uniforms, fieldParam, builtins) emit f32
    * directly at COORD role and must NOT pass through here.
    */
   _valueVec3ToCoordSpace(expr, role) {
      if (role !== EXPR_ROLE.COORD || !this.profile.isInt) return expr;
      return this.profile.valueToCoordVec3(expr);
   }

   /**
    * Apply a swizzle to an expression, widening sub-vec3 swizzles per the
    * strict-vec3 policy:
    *    .x   -> .xxx
    *    .xy  -> .xyy   (repeat last channel)
    *    .xyz -> .xyz   (unchanged)
    *
    * If `swizzle` is empty/null, returns `expr` unchanged.
    */
   /**
    * Validate and default the swizzle on a `^viewport` lookup.
    *
    * Viewport texels are vec4 (rgb = colour, w = normalized linear depth), so
    * unlike every other vec3 expression in the language these accept a fourth
    * component. Mixing naming sets (`.xg`) is a WGSL error that would surface
    * as an unreadable shader-compile failure, so it is caught here instead.
    */
   _viewportSwizzle(swizzle, vpName) {
      if (!swizzle) return "xyz";

      const s = String(swizzle);

      if (s.length > 3) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] ^${vpName}.${s} — a viewport lookup yields a vec3; use at most three components.`
         );
      }

      const xyzw = /^[xyzw]+$/.test(s);
      const rgba = /^[rgba]+$/.test(s);

      if (!xyzw && !rgba) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] ^${vpName}.${s} — invalid swizzle. Use x/y/z/w or r/g/b/a, not a mix.`
         );
      }

      return s;
   }

   _applyVec3Swizzle(expr, swizzle) {
      if (!swizzle) return expr;

      const s = String(swizzle);
      let widened;

      if (s.length === 1) {
         widened = s + s + s;
      } else if (s.length === 2) {
         widened = s + s[s.length - 1];
      } else if (s.length === 3) {
         widened = s;
      } else {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Unexpected swizzle length ${s.length}: "${s}"`
         );
      }

      return `(${expr}).${widened}`;
   }

   // ============================================================
   // Dispatch
   // ============================================================

   _emitExpression(node, role = EXPR_ROLE.VALUE) {
      if (!node || typeof node.type !== "string") {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Invalid AST node: ${JSON.stringify(node)}`
         );
      }

      switch (node.type) {
         case "scalar": return this._emitScalar(node, role);
         case "unary": return this._emitUnary(node, role);
         case "identifier": return this._emitIdentifier(node, role);
         case "vector": return this._emitVector(node, role);
         case "call": return this._emitCall(node, role);
         case "lookup": return this._emitLookup(node, role);
         case "viewportLookup": return this._emitViewportLookup(node, role);
         case "reducer": return this._emitReducer(node, role);
         case "lattice": return this._emitLattice(node);
         case "fieldParam": return this._emitFieldParam(node, role);

         default:
            throw new Error(
               `[WGSLFieldExpressionEmitter] Unknown AST node type "${node.type}".`
            );
      }
   }

   // ============================================================
   // Leaf emitters
   // ============================================================

   _emitScalar(node, role) {
      // Scalar literals emit as raw scalar WGSL strings. They are the
      // only node type that produces a scalar-shaped expression; lifting
      // to vec3 happens at the consumption site via vec3f() in the
      // registry or scalarf() if the consumer wants a scalar.
      if (role === EXPR_ROLE.COORD) {
         return this.profile.coordScalarLiteral(node.value);
      }
      return this.profile.scalarLiteral(node.value);
   }

   _emitUnary(node, role) {
      if (node.op !== "-") {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Unsupported unary operator "${node.op}".`
         );
      }

      return `(-(${this._emitExpression(node.operand, role)}))`;
   }

   _emitIdentifier(node, role = EXPR_ROLE.VALUE) {
      const name = node.name;

      const local = this._lookupLocalSymbol(name);
      if (local !== null && local !== undefined) {
         return this._emitLocalSymbol(local, node.swizzle, role);
      }

      const builtin = this._emitBuiltin(name, role, node.swizzle);
      if (builtin !== null) {
         return builtin;
      }

      // uniforms
      if (name.startsWith("$")) {
         const uname = name.slice(1);
         const expr = this._emitUniform(uname, role);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (name.startsWith("&")) throw new Error(`Unknown macro ${name}.`);

      // Bare identifier. Backend invariant: every bare WGSL identifier
      // referenceable here is a VALUE-space vec3 — convert at the coord
      // boundary when read in a COORD-role context.
      return this._valueVec3ToCoordSpace(
         this._applyVec3Swizzle(name, node.swizzle),
         role
      );
   }

   _emitLocalSymbol(local, swizzle = null, role = EXPR_ROLE.VALUE) {
      // Plain string form: a vec3-typed WGSL local in VALUE space (V, P, D,
      // R, N, etc.). Crosses the coord boundary when read at COORD role.
      if (typeof local === "string") {
         return this._valueVec3ToCoordSpace(
            this._applyVec3Swizzle(local, swizzle),
            role
         );
      }

      // Tagged form: { expr, space: "coord" }. Used by NC in reducer bodies
      // to mark that the local lives in coord space, requiring conversion
      // when read in a value-role context (int mode only).
      if (local && typeof local === "object") {
         const expr = local.expr;

         if (!expr) {
            throw new Error(
               `[WGSLFieldExpressionEmitter] Invalid local symbol record: ${JSON.stringify(local)}`
            );
         }

         const swizzled = this._applyVec3Swizzle(expr, swizzle);

         if (local.space === "coord" && role === EXPR_ROLE.VALUE) {
            // Under strict-vec3, the swizzled expression is always vec3-shaped.
            return this.profile.coordVec3ToValue(swizzled);
         }

         return swizzled;
      }

      throw new Error(
         `[WGSLFieldExpressionEmitter] Unsupported local symbol: ${JSON.stringify(local)}`
      );
   }

   _emitBuiltin(name, role, swizzle = null) {
      // Cell coordinate: the DSL symbol `C` (and its WGSL backend name `cell`)
      // resolve to the `cell` local. Recognition + backend both via the lexicon.
      const cellB = CELL_BUILTINS.find(
         (b) => b.dsl === name || b.backend === name
      );
      if (cellB) {
         const coordExpr = this._applyVec3Swizzle(cellB.backend, swizzle);

         if (role === EXPR_ROLE.VALUE) {
            // Strict-vec3: the swizzled coord expression is always vec3.
            return this.profile.coordVec3ToValue(coordExpr);
         }

         return coordExpr;
      }

      if (name === "field") {
         // The `field` local holds raw cell counts, not fixed point.
         const expr = this.profile.isFloat
            ? "field"
            : this._emitCounter("vec3<f32>(f32(dims.x), f32(dims.y), 1.0)", role);
         return this._applyVec3Swizzle(expr, swizzle);
      }

      // Bare `step`: the GLOBAL simulation step (scheduler tick), distinct from
      // #.step / #A.step (a field's own step → sim.step). Lives in sim.globalStep.
      if (builtin(name)?.backend === "globalStep") {
         const expr = this._emitCounter("vec3<f32>(f32(sim.globalStep), f32(sim.globalStep), f32(sim.globalStep))", role);
         return this._applyVec3Swizzle(expr, swizzle);
      }

      if (MATH_CONSTANTS.has(name)) {
         const expr = `vec3<f32>(${name})`;
         if (role === EXPR_ROLE.VALUE && this.profile.isInt) {
            return this._applyVec3Swizzle(this.profile.coordVec3ToValue(expr), swizzle);
         }
         return this._applyVec3Swizzle(expr, swizzle);
      }

      return null;
   }

   _emitUniform(name, role) {
      const key = name.startsWith("$") ? name.slice(1) : name;
      const binding = this.uniformBindings.get(key);

      if (binding && Number.isInteger(binding.index)) {
         const expr = `(utoParams.values[${binding.index}].xyz)`;

         if (role === EXPR_ROLE.COORD || role === EXPR_ROLE.META || this.profile.isFloat) {
            return expr;
         }

         return `_f32_to_iq3(${expr})`;
      }

      const v = this.uniformValues.get(key);

      if (!v) {
         console.warn(
            `[WGSLFieldExpressionEmitter] Unknown uniform "${name}", emitting zero.`
         );

         if (role === EXPR_ROLE.COORD || role === EXPR_ROLE.META) {
            return "vec3<f32>(0.0, 0.0, 0.0)";
         }

         return this.profile.zeroVec3();
      }

      const x = Number(v[0] ?? 0);
      const y = Number(v[1] ?? 0);
      const z = Number(v[2] ?? 0);

      if (role === EXPR_ROLE.COORD || role === EXPR_ROLE.META) {
         return `vec3<f32>(${this._emitFloatLiteral(x)}, ${this._emitFloatLiteral(y)}, ${this._emitFloatLiteral(z)})`;
      }

      return `${this.profile.valueVec3Type()}(${this.profile.scalarLiteral(x)}, ${this.profile.scalarLiteral(y)}, ${this.profile.scalarLiteral(z)})`;
   }

   _emitFloatLiteral(value) {
      const n = Number(value);

      if (!Number.isFinite(n)) {
         throw new Error(`[WGSLFieldExpressionEmitter] Cannot emit non-finite float literal "${value}".`);
      }

      if (Number.isInteger(n)) {
         return `${n}.0`;
      }

      return `${n}`;
   }

   /**
    * Counters (`step`, `#A.step`, `#A.dim`, `field`) are whole numbers that
    * can outgrow the fixed-point range (about ±32768). As an INT value they
    * convert like any other value, and stop at the end of that range.
    */
   _emitCounter(f32Expr, role) {
      return role === EXPR_ROLE.VALUE && this.profile.isInt
         ? this.profile.coordVec3ToValue(f32Expr)
         : f32Expr;
   }

   /**
    * "counter" if `node` reads a counter and otherwise only constants and
    * uniforms, "constant" if it reads no counter, null if it reads anything
    * else (cells, coordinates, random numbers).
    */
   _counterKind(node) {
      const all = (nodes) => {
         let kind = "constant";
         for (const n of nodes) {
            const k = this._counterKind(n);
            if (!k) return null;
            if (k === "counter") kind = k;
         }
         return kind;
      };

      switch (node?.type) {
         case "scalar": return "constant";
         case "unary": return this._counterKind(node.operand);
         case "vector": return all(node.elements);
         case "fieldParam": return "counter";
         case "call":
            return RANDOM_CALLS.has(node.name) || !getFunctionTable("float")[node.name]
               ? null
               : all(node.args);
         case "identifier":
            if (this._lookupLocalSymbol(node.name) != null) return null;
            if (node.name === "field" || builtin(node.name)?.backend === "globalStep") return "counter";
            return node.name.startsWith("$") || MATH_CONSTANTS.has(node.name) ? "constant" : null;
         default: return null;
      }
   }

   /**
    * An argument of an INT rand()/srand(). Seeds need to differ, not to be in
    * range: a counter goes in raw, so the pattern keeps changing for the whole run.
    */
   _emitIntSeedArg(node) {
      if (this._counterKind(node) !== "counter") return this._emitTypedArg(node, EXPR_ROLE.VALUE);
      const f32Expr = vec3f(this._emitTypedArg(node, EXPR_ROLE.COORD));
      const bare = node.type === "fieldParam" || node.type === "identifier";
      return { expr: bare ? `vec3<i32>(${f32Expr})` : `bitcast<vec3<i32>>(${f32Expr})`, isVec3: true };
   }

   _emitFieldParam(node, role) {
      const prop = node.prop;
      const selfName = this.program.fieldName;
      const target = node.fieldName || selfName;
      const isSelf = !target || target === selfName;

      // fieldParam emits vec3 to comply with the strict-vec3 invariant.
      // The DSL exposes dim/step as values like everything else.

      if (prop === "step" && !isSelf) {
         const i = this.program.fieldParamDependencies.indexOf(target);
         const expr = this._emitCounter(`vec3<f32>(sim.steps[${i >> 2}][${i & 3}])`, role);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (prop === "step") {
         const expr = this._emitCounter("vec3<f32>(f32(sim.step), f32(sim.step), f32(sim.step))", role);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (prop === "dim") {
         if (!isSelf) {
            const dim = this.program.dependencyDims?.[target] || [0, 0, 0];
            const [x, y, z] = [dim[0] ?? 0, dim[1] ?? 0, dim[2] ?? 1]
               .map((n) => this._emitFloatLiteral(Number(n)));
            const expr = this._emitCounter(`vec3<f32>(${x}, ${y}, ${z})`, role);
            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         const expr = this._emitCounter(this.profile.is3D
            ? "vec3<f32>(f32(dims.x), f32(dims.y), f32(dims.z))"
            : "vec3<f32>(f32(dims.x), f32(dims.y), 1.0)", role);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      throw new Error(`[WGSLFieldExpressionEmitter] Unknown field param "${prop}".`);
   }

   // ============================================================
   // Composite emitters
   // ============================================================

   _emitVector(node, role) {
      // Each element of vec(...) is a scalar slot in the resulting vec3.
      // Under strict-vec3 with typed args, we use scalarf to extract the
      // scalar from each element regardless of whether it was a literal
      // or a vec3 expression. No regex; the typed arg tells us.
      const elems = node.elements.map(e => scalarf(this._emitTypedArg(e, role)));

      // Pad/truncate to exactly three elements. Two-arg vec(x,y) puts 0 in z.
      let x, y, z;
      if (elems.length === 1) {
         x = y = z = elems[0];
      } else if (elems.length === 2) {
         x = elems[0];
         y = elems[1];
         z = (role === EXPR_ROLE.VALUE && this.profile.isInt) ? "0" : "0.0";
      } else if (elems.length === 3) {
         [x, y, z] = elems;
      } else {
         throw new Error(
            `[WGSLFieldExpressionEmitter] vec() expected 1-3 elements, got ${elems.length}.`
         );
      }

      const vecType =
         (role === EXPR_ROLE.COORD || role === EXPR_ROLE.META)
            ? "vec3<f32>"
            : this.profile.valueVec3Type();

      const expr = `${vecType}(${x}, ${y}, ${z})`;
      return this._applyVec3Swizzle(expr, node.swizzle);
   }

   _emitCall(node, role) {
      const fn = node.name;

      if (fn === "idx" || fn === "crd") return this._emitGridCall(node, role);

      const intValue = role === EXPR_ROLE.VALUE && this.profile.isInt;

      // Arithmetic on counters runs in f32 and converts once, so
      // `mod(step, 100)` keeps working after `step` leaves the INT range.
      if (intValue && this._counterKind(node) === "counter") {
         return this.profile.coordVec3ToValue(this._emitCall(node, EXPR_ROLE.COORD));
      }

      // Pass typed args to the registry. Each arg carries its shape so
      // the registry can splat scalars and pass vec3s through.
      const args = node.args.map(a => intValue && RANDOM_CALLS.has(fn)
         ? this._emitIntSeedArg(a)
         : this._emitTypedArg(a, role));

      const table =
         role === EXPR_ROLE.COORD
            ? getFunctionTable("float")
            : this.profile.functionTable;

      const emitter = table[fn];

      if (emitter) {
         let expr = emitter(node, args);
         if (role === EXPR_ROLE.COORD && this.profile.isInt) {
            // An INT kernel holds the comparison tolerance in fixed point.
            expr = expr.replace(/(?<!_iq_to_f32_3\()\bCMP_EPS\b/g, "_iq_to_f32_3(CMP_EPS)");
         }
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      // Fallback for unknown calls: materialize each arg as vec3 and pass
      // through. This preserves the "unknown function" path while staying
      // in the strict-vec3 contract.
      const exprArgs = args.map(a => vec3f(a));
      const expr = `${fn}(${exprArgs.join(", ")})`;
      return this._applyVec3Swizzle(expr, node.swizzle);
   }

   /**
    * idx(a): the cell of this field a coordinate falls in, per axis, in
    * whole steps from 0 (floor(unit · dim)). crd(a): the centre of cell a, in
    * this field's coordDom ((a + 0.5) / dim). Inverse of each other on cell
    * centres. A one-cell axis (z of a flat field) is index 0 at the layer
    * centre, so crd(idx(C)) == C everywhere. Computed in f32 (indices are
    * exact well past any texture size), then crossed into the value space.
    */
   _emitGridCall(node, role) {
      const fn = node.name;
      if (!Array.isArray(node.args) || node.args.length !== 1) {
         throw new Error(`[WGSLFieldExpressionEmitter] ${fn}() expected 1 args, got ${node.args?.length ?? 0}`);
      }
      const a = this.emitCoordVec3Expr(node.args[0]);
      const dim = this.profile.is3D
         ? "vec3<f32>(f32(dims.x), f32(dims.y), f32(dims.z))"
         : "vec3<f32>(f32(dims.x), f32(dims.y), 1.0)";
      const signed = this.profile.isSignedCoordDom;

      let expr;
      if (fn === "idx") {
         const unit = signed ? `((${a}) * 0.5 + vec3<f32>(0.5))` : `(${a})`;
         expr = `floor(${unit} * ${dim})`;
      } else {
         const unit = `(((${a}) + vec3<f32>(0.5)) / ${dim})`;
         expr = signed ? `(${unit} * 2.0 - vec3<f32>(1.0))` : unit;
      }

      if (role === EXPR_ROLE.VALUE) expr = this.profile.coordVec3ToValue(expr);
      return this._applyVec3Swizzle(expr, node.swizzle);
   }

   // ============================================================
   // Coord-expression mediation
   // ============================================================
   //
   // Coord expressions are emitted at EXPR_ROLE.COORD. For texture
   // addressing we often need a single f32 scalar component (dx, dy);
   // emitCoordScalarExpr does that by emitting as a typed arg and then
   // using scalarf to extract .x. emitCoordVec3Expr returns the full
   // vec3 form, converting int-mode values to float coord space if
   // needed.

   emitCoordScalarExpr(node) {
      const arg = this._emitTypedArg(node, EXPR_ROLE.COORD);
      return scalarf(arg);
   }

   emitCoordVec3Expr(node) {
      // COORD-role emission is f32-shaped by construction: every VALUE-space
      // path converts at the boundary (_valueVec3ToCoordSpace) and every
      // role-aware path emits f32 directly. No second conversion here.
      const arg = this._emitTypedArg(node, EXPR_ROLE.COORD);
      return vec3f(arg);
   }

   _emitDomainScalarToUnitScalar(expr) {
      return this.profile.domainCoordScalarToUnit(expr);
   }

   // ============================================================
   // Texture-sample conversion (used by lookups and reducers)
   // ============================================================

   emitTextureSampleToCurrentValue(rawSampleExpr, sourceMode) {
      // STRICT internal values only: every caller passes
      // profile.mode or a dep policy's valueMode, both canonical internal
      // enum values. No case-folding tolerance — drift should throw here.
      const source = sourceMode;
      const target = this.profile.mode;

      if (source === target) {
         return rawSampleExpr;
      }

      if (target === "FLOAT" && source === "INT") {
         // The scale is a power of two, so this division is exact.
         return `(vec3<f32>(${rawSampleExpr}) / ${this.profile.scale}.0)`;
      }

      if (target === "INT" && source === "FLOAT") {
         return `_f32_to_iq3(${rawSampleExpr})`;
      }

      throw new Error(
         `[WGSLFieldExpressionEmitter] Cannot convert texture sample from ${source} to ${target}.`
      );
   }

   emitViewportTextureToCurrentValue(rawSampleExpr) {
      if (this.profile.mode === "FLOAT") {
         return rawSampleExpr;
      }

      if (this.profile.mode === "INT") {
         return `_f32_to_iq3(${rawSampleExpr})`;
      }

      throw new Error(
         `[WGSLFieldExpressionEmitter] Cannot convert viewport sample to mode "${this.profile.mode}".`
      );
   }

   emitViewportTexCoord2FromDomainCoord({ x, y, dims }) {
      // First map field domain coordinate to normalized logical UV.
      // The input lives in the executing field's coord-space (coordDom).
      let u = x;
      let v = y;

      if (this.profile.isSignedCoordDom) {
         u = `((${u}) * 0.5 + 0.5)`;
         v = `((${v}) * 0.5 + 0.5)`;
      }

      // Field/domain convention: v = 0 means bottom.
      // textureLoad convention: texel y = 0 means top row.
      // Flip only at viewport-raster sampling boundary.
      v = `(1.0 - (${v}))`;

      return `vec2<i32>(
    i32(round(clamp(${u}, 0.0, 0.999999) * f32(max(${dims}.x - 1u, 1u)))),
    i32(round(clamp(${v}, 0.0, 0.999999) * f32(max(${dims}.y - 1u, 1u))))
  )`;
   }

   dependencyPolicy(depName) {
      const policy = this.bindingLayout?.depPolicies?.[depName];

      if (!policy) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Missing dependency sampling policy for #${depName}.`
         );
      }

      return policy;
   }

   /**
    * Per-dep value mode: FLOAT vs INT representation. Used to decide
    * whether sampled texels need _iq_to_f32_3 / _f32_to_iq3 conversion.
    * (Historically called `sampleMode`. Renamed to free `sample` for the
    * new SRC/DST policy.)
    */
   dependencyValueMode(depName) {
      return this.dependencyPolicy(depName).valueMode;
   }

   // Backwards-compat alias: callers transitioning from the old name.
   dependencySampleMode(depName) {
      return this.dependencyValueMode(depName);
   }

   // ============================================================
   // Lookup (self + dependency, bare/relative/absolute)
   // ============================================================

   _emitLookupCoordExprs(node, { min = 1, max = 3 } = {}) {
      if (!Array.isArray(node.coords)) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Lookup mode "${node.mode}" is missing coords array: ` +
            JSON.stringify(node)
         );
      }

      if (node.coords.length < min || node.coords.length > max) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Lookup mode "${node.mode}" expects ${min}-${max} coords, got ${node.coords.length}: ` +
            JSON.stringify(node.coords)
         );
      }

      if (node.coords.some(c => !c)) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Lookup coords contain null/undefined entries: ` +
            JSON.stringify(node.coords)
         );
      }

      if (node.coords.length === 1) {
         const coord = this.emitCoordVec3Expr(node.coords[0]);
         return {
            x: `(${coord}).x`,
            y: `(${coord}).y`,
            z: `(${coord}).z`,
            hasZ: true,
            source: "vector",
         };
      }

      return {
         x: this.emitCoordScalarExpr(node.coords[0]),
         y: this.emitCoordScalarExpr(node.coords[1]),
         z: node.coords[2] ? this.emitCoordScalarExpr(node.coords[2]) : null,
         hasZ: Boolean(node.coords[2]),
         source: "components",
      };
   }

   _emitLookup(node, role = EXPR_ROLE.VALUE) {
      const isSelf =
         node.fieldName === null ||
         node.fieldName === this.program.fieldName;

      const texName = isSelf ? "inputTex" : `${node.fieldName}Tex`;
      this.usedTextures.add(texName);

      const dimsName = isSelf ? "dims" : `${texName}Dims`;

      const sampleMode = (() => {
         if (isSelf) {
            if (!this.profile?.mode) {
               throw new Error(
                  `[WGSLFieldExpressionEmitter] Internal error: active profile has no mode.`
               );
            }

            // Self input is always sampled as this field's native state.
            return this.profile.mode;
         }

         return this.dependencySampleMode(node.fieldName);
      })();

      const finish = (rawSampleExpr) => {
         if (sampleMode !== "FLOAT" && sampleMode !== "INT") {
            throw new Error(
               `[WGSLFieldExpressionEmitter] Invalid lookup sampleMode "${sampleMode}" for ${isSelf ? "#" : "#" + node.fieldName}.`
            );
         }

         // Convert to the executing field's VALUE space first, then cross
         // the coord boundary if this lookup feeds a coordinate position.
         const converted = this.emitTextureSampleToCurrentValue(rawSampleExpr, sampleMode);
         return this._valueVec3ToCoordSpace(
            this._applyVec3Swizzle(converted, node.swizzle),
            role
         );
      };

      // ------------------------------------------------------------
      // 1. Bare lookup
      // ------------------------------------------------------------
      //
      // Bare lookup expresses "what's at my own position?" The answer
      // doesn't depend on SRC/DST: in either policy, B reads from the
      // A-texel that corresponds to B's current position. The unit
      // coord acts as the cross-grid interlingua. We always use B's
      // coordDom for the cell→unit step (because `cell` is constructed
      // in B's coord space in main()).
      if (!node.coords || node.coords.length === 0) {
         if (isSelf) {
            // Volume: self input is texture_3d — load own voxel.
            const selfCoord = this.profile.is3D
               ? "vec3<i32>(i32(ix), i32(iy), i32(iz))"
               : "vec2<i32>(i32(ix), i32(iy))";
            const expr = `textureLoad(${texName}, ${selfCoord}, 0).rgb`;
            return finish(expr);
         }

         // 3D dep: map the executing cell into the volume's grid.
         // A flat executing field's cell.z is the centre of its one layer
         // (→ the dep's middle plane), a volume's is the current layer. (Must precede the 2D path below,
         // which would bind vec2 against a texture_3d.)
         if (this.dependencyPolicy(node.fieldName).dimensionality === "3d") {
            const texCoord = this.profile.emitTexCoord3FromDomainCoordIn({
               x: "cell.x", y: "cell.y", z: "cell.z", dims: dimsName,
               coordDom: this.profile.coordDom, bound: this.profile.bound,
            });
            return finish(`textureLoad(${texName}, ${texCoord}, 0).rgb`);
         }

         const texCoord = this.profile.emitTexCoord2FromDomainCoord({
            x: "cell.x",
            y: "cell.y",
            dims: dimsName,
         });

         const expr = `
textureLoad(
  ${texName},
  ${texCoord},
  0
).rgb`.trim();

         return finish(expr);
      }

      // ------------------------------------------------------------
      // 3D SELF lookups. Volumes need vec3 texel addressing; the
      // z offset/coord goes through the SAME wrapTexel / emitTexCoord3
      // bound machinery as x/y, so wrap-vs-clamp is identical across axes.
      // (Dep lookups from a 3D field still hit the 2D paths below — 2D deps
      // bind texture_2d; 3D deps are handled below.)
      // ------------------------------------------------------------
      if (isSelf && this.profile.is3D) {
         const coords = this._emitLookupCoordExprs(node);

         if (node.mode === "rel") {
            const dz = coords.hasZ ? coords.z : "0.0";   // 2D window stays in-plane
            const relIx = this.profile.wrapTexel(`(i32(ix) + i32(round(${coords.x})))`, `dims.x`);
            const relIy = this.profile.wrapTexel(`(i32(iy) + i32(round(${coords.y})))`, `dims.y`);
            const relIz = this.profile.wrapTexel(`(i32(iz) + i32(round(${dz})))`, `dims.z`);
            return finish(`${this.loadTexel(texName, `vec3<i32>(${relIx}, ${relIy}, ${relIz})`, this.profile.bound)}.rgb`);
         }

         if (node.mode === "abs") {
            const z = coords.hasZ ? coords.z : "cell.z";  // default: current layer
            const texCoord = this.profile.emitTexCoord3FromDomainCoordIn({
               x: coords.x, y: coords.y, z,
               dims: "dims",
               coordDom: this.profile.coordDom,
               bound: this.profile.bound,
            });
            return finish(`${this.loadTexel(texName, texCoord, this.profile.bound)}.rgb`);
         }

         throw new Error(
            `[WGSLFieldExpressionEmitter] 3D self lookup mode "${node.mode}" is not supported.`
         );
      }

      // ------------------------------------------------------------
      // 3D DEP lookups: the dependency is a volume → vec3 texel
      // addressing through its own texture_3d binding. 2D deps fall through
      // to the 2D paths below (the trivial direction). The z axis uses the
      // same wrapTexel / emitTexCoord3 bound seam as x/y.
      // ------------------------------------------------------------
      if (!isSelf) {
         const depPolicy = this.dependencyPolicy(node.fieldName);
         if (depPolicy.dimensionality === "3d") {
            const hasCoords = node.coords && node.coords.length;
            const coords = hasCoords ? this._emitLookupCoordExprs(node) : null;

            // BARE: dep voxel at the executing cell's mapped position. cell.z
            // is the centre of a flat executing field's one layer (→ the
            // dep's middle plane), or the current layer's domain z for a 3D
            // executing field. Mapped via the
            // executing field's coordDom (cell lives in that space), matching
            // the 2D bare-dep convention.
            if (!coords) {
               const texCoord = this.profile.emitTexCoord3FromDomainCoordIn({
                  x: "cell.x", y: "cell.y", z: "cell.z", dims: dimsName,
                  coordDom: this.profile.coordDom, bound: this.profile.bound,
               });
               return finish(`textureLoad(${texName}, ${texCoord}, 0).rgb`);
            }

            // ABSOLUTE: explicit domain coords (the first-class cross-volume
            // case, e.g. #cube[x, y, computedZ]). z defaults to the current
            // layer (cell.z) when omitted. Dep coordDom/bound, like 2D abs.
            if (node.mode === "abs") {
               const z = coords.hasZ ? coords.z : "cell.z";
               const texCoord = this.profile.emitTexCoord3FromDomainCoordIn({
                  x: coords.x, y: coords.y, z, dims: dimsName,
                  coordDom: depPolicy.coordDom, bound: depPolicy.bound,
               });
               return finish(`${this.loadTexel(texName, texCoord, depPolicy.bound)}.rgb`);
            }

            // RELATIVE: offsets from the executing cell mapped into the
            // volume. A flat executing field's z is its one layer's centre,
            // so its base is the volume's middle plane.
            if (node.mode === "rel") {
               const dz = coords.hasZ ? coords.z : "0.0";

               if (this.profile.sample === FIELD_SAMPLE.SOURCE) {
                  // Offset in the dep's own grid from the mapped position.
                  const sx = `i32(floor((f32(ix) + 0.5) / f32(dims.x) * f32(${dimsName}.x)))`;
                  const sy = `i32(floor((f32(iy) + 0.5) / f32(dims.y) * f32(${dimsName}.y)))`;
                  const sz = this.profile.is3D
                     ? `i32(floor((f32(iz) + 0.5) / f32(dims.z) * f32(${dimsName}.z)))`
                     : `i32(floor(0.5 * f32(${dimsName}.z)))`;
                  const ax = this.profile.wrapTexelWith(`((${sx}) + i32(round(${coords.x})))`, `${dimsName}.x`, depPolicy.bound);
                  const ay = this.profile.wrapTexelWith(`((${sy}) + i32(round(${coords.y})))`, `${dimsName}.y`, depPolicy.bound);
                  const az = this.profile.wrapTexelWith(`((${sz}) + i32(round(${dz})))`, `${dimsName}.z`, depPolicy.bound);
                  return finish(`${this.loadTexel(texName, `vec3<i32>(${ax}, ${ay}, ${az})`, depPolicy.bound)}.rgb`);
               }

               // DST: offset in the executing grid, wrap there, remap to the
               // dep via the unit cell coordinate. A flat executing field has
               // one layer, so a z offset is that layer (cell.z stays its
               // centre), as on any axis with one cell.
               const relIx = this.profile.wrapTexel(`(i32(ix) + i32(round(${coords.x})))`, `dims.x`);
               const relIy = this.profile.wrapTexel(`(i32(iy) + i32(round(${coords.y})))`, `dims.y`);
               const relIz = this.profile.is3D
                  ? this.profile.wrapTexel(`(i32(iz) + i32(round(${dz})))`, `dims.z`)
                  : "0";
               const relCell = this.profile.emitCellCoord3({
                  ix: `u32(${relIx})`, iy: `u32(${relIy})`, iz: `u32(${relIz})`, dims: "dims",
               });
               const texCoord = this.profile.emitTexCoord3FromDomainCoordIn({
                  x: `(${relCell}).x`, y: `(${relCell}).y`, z: `(${relCell}).z`, dims: dimsName,
                  coordDom: this.profile.coordDom, bound: this.profile.bound,
               });
               return finish(`${this.loadTexel(texName, texCoord, this.profile.bound)}.rgb`);
            }

            throw new Error(
               `[WGSLFieldExpressionEmitter] 3D dep lookup mode "${node.mode}" is not supported.`
            );
         }
      }

      // ------------------------------------------------------------
      // 2. Relative lookup
      // ------------------------------------------------------------
      //
      // SRC vs DST policy (relative):
      //
      //   DST  -- offset is in the executing field's (destination) grid.
      //           Compute (ix + dx, iy + dy) in B's grid, wrap in B's
      //           dims, then map to A's texel via unit. A 1-texel offset
      //           in a 64-wide B is a half-texel shift in a 32-wide A.
      //
      //   SRC  -- offset is in the source field's grid. Map B's current
      //           position into A's grid first (B_unit * A_dims) to get
      //           a start texel (ax, ay), then apply (ax + dx, ay + dy)
      //           and wrap in A's dims. A 1-texel offset is always a
      //           1-texel shift in A regardless of B's resolution.
      //
      // For self-lookups SRC and DST converge (same dims, same coord
      // frame) — both fall through the existing self path unchanged.
      if (node.mode === "rel") {
         const coords = this._emitLookupCoordExprs(node);
         const dx = coords.x;
         const dy = coords.y;
         // 3D FIELD ENTRY POINT: coords.z is accepted and normalized here.
         // It is intentionally dropped until field storage/addressing moves
         // from texture_2d + vec2<i32> coordinates to a 3D representation.

         if (isSelf) {
            const relIx = this.profile.wrapTexel(`(i32(ix) + i32(round(${dx})))`, `dims.x`);
            const relIy = this.profile.wrapTexel(`(i32(iy) + i32(round(${dy})))`, `dims.y`);
            const expr = `${this.loadTexel(texName, `vec2<i32>(${relIx}, ${relIy})`, this.profile.bound)}.rgb`;

            return finish(expr);
         }

         const sample = this.profile.sample;

         if (sample === FIELD_SAMPLE.SOURCE) {
            const policy = this.dependencyPolicy(node.fieldName);
            // Map B's position into A's grid, then offset in A's grid.
            // B's unit position: (ix + 0.5) / dims.<axis>
            // A's start texel:   floor(B_unit * dimsName.<axis>)
            // Final A-texel:     (start + d<axis>) mod dimsName.<axis>
            const srcSx = `i32(floor((f32(ix) + 0.5) / f32(dims.x) * f32(${dimsName}.x)))`;
            const srcSy = `i32(floor((f32(iy) + 0.5) / f32(dims.y) * f32(${dimsName}.y)))`;

            const ax = this.profile.wrapTexelWith(`((${srcSx}) + i32(round(${dx})))`, `${dimsName}.x`, policy.bound);
            const ay = this.profile.wrapTexelWith(`((${srcSy}) + i32(round(${dy})))`, `${dimsName}.y`, policy.bound);

            const expr = `${this.loadTexel(texName, `vec2<i32>(${ax}, ${ay})`, policy.bound)}.rgb`;

            return finish(expr);
         }

         // DST (default). Offset in B's grid,
         // wrap in B's dims, remap to A via unit coord.
         const relIx = this.profile.wrapTexel(`(i32(ix) + i32(round(${dx})))`, `dims.x`);
         const relIy = this.profile.wrapTexel(`(i32(iy) + i32(round(${dy})))`, `dims.y`);

         const relCell = this.profile.emitCellCoord3({
            ix: `u32(${relIx})`,
            iy: `u32(${relIy})`,
            dims: "dims",
         });

         const texCoord = this.profile.emitTexCoord2FromDomainCoord({
            x: `(${relCell}).x`,
            y: `(${relCell}).y`,
            dims: dimsName,
         });

         const expr = `${this.loadTexel(texName, texCoord, this.profile.bound)}.rgb`;

         return finish(expr);
      }

      // ------------------------------------------------------------
      // 3. Absolute lookup
      // ------------------------------------------------------------
      //
      // For absolute single lookups, SRC and DST produce identical
      // behavior: there is no iteration grid to disambiguate, so the sample
      // policy has no effect here. The coordinate expression is evaluated in
      // the executing field context, then interpreted in the sampled field's
      // coordinate domain when converting to that field's texel space.
      if (node.mode === "abs") {
         const coords = this._emitLookupCoordExprs(node);
         const x = coords.x;
         const y = coords.y;
         // 3D FIELD ENTRY POINT: coords.z is accepted and normalized here.
         // It is intentionally dropped by emitTexCoord2FromDomainCoordIn(),
         // which is the current 2D texture-addressing boundary.

         const policy = isSelf
            ? { coordDom: this.profile.coordDom, bound: this.profile.bound }
            : this.dependencyPolicy(node.fieldName);

         const texCoord = this.profile.emitTexCoord2FromDomainCoordIn({
            x, y, dims: dimsName,
            coordDom: policy.coordDom,
            bound: policy.bound,
         });

         const expr = `${this.loadTexel(texName, texCoord, policy.bound)}.rgb`;

         return finish(expr);
      }

      throw new Error(`[WGSLFieldExpressionEmitter] Lookup mode "${node.mode}" is not ported yet.`);
   }

   // ============================================================
   // Viewport lookup
   // ============================================================

   _emitViewportLookup(node, role = EXPR_ROLE.VALUE) {
      const vpName = node.viewportName || DEFAULT_VIEWPORT_NAME;
      const mode = node.mode || "domain";

      const texName = `viewport_${vpName}Tex`;

      if (mode !== "domain" || (node.coords && node.coords.length)) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Viewport lookup ^${vpName} does not accept coordinates; use ^${vpName}.`
         );
      }

      if (!this.bindingLayout?.viewportDeps || this.bindingLayout.viewportDeps[vpName] === undefined) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Missing viewport dependency for ^${vpName}.`
         );
      }

      this.usedTextures.add(texName);

      const dimsName = `${texName}Dims`;

      // A viewport texel is a vec4: rgb is the shaded colour, w is normalized
      // linear depth across the camera's near..far (written by the formation
      // shaders). The swizzle therefore selects over FOUR components, and it
      // runs BEFORE the mode conversion — _f32_to_iq3 takes a vec3, so the
      // vec4 has to be narrowed first. A bare `^vp` means `^vp.xyz`, which is
      // what the lookup returned before depth existed.
      const finish = (rawSampleExpr) => {
         const swizzle = this._viewportSwizzle(node.swizzle, vpName);
         const narrowed = this._applyVec3Swizzle(rawSampleExpr, swizzle);
         const converted = this.emitViewportTextureToCurrentValue(narrowed);
         return this._valueVec3ToCoordSpace(converted, role);
      };

      const texCoord = this.emitViewportTexCoord2FromDomainCoord({
         x: "cell.x",
         y: "cell.y",
         dims: dimsName,
      });

      // Deliberately NOT narrowed to .rgb here: finish() applies the authored
      // swizzle to the full vec4 so that .w reaches depth.
      const expr = `
textureLoad(
  ${texName},
  ${texCoord},
  0
)`.trim();

      return finish(expr);
   }

   // ============================================================
   // Reducer / Lattice — delegated to reducer emitter
   // ============================================================

   _emitReducer(node, role = EXPR_ROLE.VALUE) {
      if (!this.reducers) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Reducer emitter not wired. Call setReducerEmitter() before compiling.`
         );
      }
      // Reducer helpers return the executing field's VALUE space; cross the
      // coord boundary if the reducer result feeds a coordinate position.
      return this._valueVec3ToCoordSpace(this.reducers.emitReducer(node), role);
   }

   _emitLattice(node) {
      if (!this.reducers) {
         throw new Error(
            `[WGSLFieldExpressionEmitter] Reducer emitter not wired. Call setReducerEmitter() before compiling.`
         );
      }
      return this.reducers.emitLattice(node);
   }

   // ============================================================
   // Helpers exposed to the orchestrator (for kernel scaffolding)
   // ============================================================

   emitHelperCommonLocals() {
      return `${this.profile.is3D ? "" : "\n  let iz = 0u;"}
  let cell = ${this.profile.emitCellCoord3({ ix: "ix", iy: "iy", iz: "iz", dims: "dims" })};
  let field = ${this.profile.emitDims()};
`.trimEnd();
   }
}
