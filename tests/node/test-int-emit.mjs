/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-int-emit.mjs
// =============================================================================
// Locks in the FLOAT/INT mode-boundary invariants of the WGSL field backend
// and of INT containment. Pure string emission —
// no GPU, no WebGPU types touched.
//
//   run: node tests/node/test-int-emit.mjs
//
// What it guards:
//   1. INT kernels emit without throwing for the supported construct set
//      (basic set/run, self lookup, rel/abs lookups, reducers, deps in
//      either mode, viewport lookup).
//   2. FLOAT kernels carry ZERO fixed-point symbols (no Q/QU consts, no
//      _iq*/_f32_to_iq*/_q* helpers). The float pipeline must be unaware
//      that INT mode exists.
//   3. The INT preamble's Q and QU constants both match the injected scale
//      (regression for the QU-not-injected bug).
//   4. LATT in INT mode throws at the backend (the Field-level containment
//      guard demotes such fields to FLOAT before the backend is reached;
//      the backend throw is the documented last line of defense).
//   5. The VALUE->COORD boundary (B1, fixed in Phase B): value expressions
//      used in coordinate positions (lookup coords, reducer args, macro
//      bodies, locals in reducer bodies) cross into f32 coord space exactly
//      once via _iq_to_f32; no i32 ever reaches f32 coordinate math.
//
// NOTE: emission success here does NOT prove the WGSL type-checks. Browser
// createShaderModule diagnostics remain the real validator.
// =============================================================================

import assert from "node:assert/strict";

// WebGPU global used by the formation backend's binding-layout builder; absent
// in Node. Spec values, needed only to exercise formation emission headlessly.
if (typeof globalThis.GPUShaderStage === "undefined") {
   globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
}

import { WGSLFieldBackend } from "../../src/wgsl/WGSLFieldBackend.js";
import { WGSLFormationBackend } from "../../src/wgsl/WGSLFormationBackend.js";
import { LATT_COMMON_HELPERS_WGSL } from "../../src/wgsl/lattice/LattShared.js";

const scalar = (v) => ({ type: "scalar", value: v });
const neg = (operand) => ({ type: "unary", op: "-", operand });
const selfBareLookup = { type: "lookup", fieldName: null, coords: [], mode: null };

const BASE_PROGRAM = {
   fieldName: "A",
   uniforms: [],
   usesSelf: true,
   dependencies: [],
   dependencyModes: {},
};

const DEP_B = (mode) => ({
   dependencies: ["B"],
   dependencyModes: { B: mode },
   dependencyScales: { B: 65536 },
   dependencyDims: { B: [64, 64, 1] },
   dependencyCoordDoms: { B: "UNIT" },
   dependencyStateDoms: { B: "UNIT" },
   dependencyBounds: { B: "WRAP" },
});

function emit(program, opts = {}) {
   return WGSLFieldBackend.compile({
      program: { ...BASE_PROGRAM, ...program },
      uniforms: [],
      uniformBindings: [],
      mode: "INT",
      stateDom: "UNIT",
      coordDom: "UNIT",
      bound: "WRAP",
      sample: "SOURCE",
      scale: 65536,
      ...opts,
   });
}

// ---------------------------------------------------------------------------
// 1. INT kernels emit for the supported construct set.
// ---------------------------------------------------------------------------

const INT_CASES = {
   basic: {
      set: { ast: { type: "call", name: "rand", args: [scalar(1)] } },
      run: { ast: { type: "call", name: "add", args: [selfBareLookup, scalar(0.01)] } },
   },
   "rel-lookup": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [scalar(1), scalar(0)] } },
   },
   "abs-lookup": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "abs", coords: [scalar(0.5), scalar(0.5)] } },
   },
   "reducer-self": {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: null, reducerName: "AVG", shape: "BOX", mode: "rel",
         args: [
            { type: "vector", elements: [scalar(-1), scalar(-1)] },
            { type: "vector", elements: [scalar(1), scalar(1)] },
         ],
         body: { type: "identifier", name: "V" },
         swizzle: null,
      } },
   },
   "dep-float": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "B", coords: [], mode: null } },
      ...DEP_B("FLOAT"),
   },
   "dep-int": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "B", coords: [], mode: null } },
      ...DEP_B("INT"),
   },
};

const intKernels = {};
for (const [label, program] of Object.entries(INT_CASES)) {
   const k = emit(program);
   assert.ok(k.code.length > 0, `INT ${label}: emitted empty kernel`);
   intKernels[label] = k.code;
   console.log(`ok  INT emit: ${label} (${k.code.length} chars)`);
}

assert.ok(intKernels.basic.includes("let iz = 0u;"), "INT 2D kernels expose zero z to rand");
assert.ok(intKernels.basic.includes("_qrand_core(vec3<i32>(65536, 65536, 65536), ix, iy, iz)"),
   "INT rand hashes an explicit z lane");
assert.ok(intKernels.basic.includes("fn _qrand1(seed:u32, ix:u32, iy:u32, iz:u32)->i32"),
   "INT rand helper accepts z");
assert.ok(intKernels.basic.includes("iz * 2654435761u"), "INT rand helper mixes z into hash");

{
   const k = emit({
      set: { ast: scalar(0) },
      run: { ast: neg({ type: "identifier", name: "C", swizzle: "x" }) },
   });
   assert.ok(
      k.code.includes("(-(_f32_to_iq3((cell).xxx)))"),
      "INT field emits unary minus after coord-to-value conversion"
   );
   console.log("ok  INT emit: unary minus expression");
}

{
   const kFloat = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "vector", elements: [
         { type: "identifier", name: "HALF_PI" },
         { type: "identifier", name: "TAU" },
         scalar(0),
      ] } },
   }, { mode: "FLOAT" });
   assert.ok(kFloat.code.includes("vec3<f32>(HALF_PI)"), "FLOAT field wraps HALF_PI as vec3");
   assert.ok(kFloat.code.includes("vec3<f32>(TAU)"), "FLOAT field wraps TAU as vec3");
   assert.ok(!kFloat.code.includes("(HALF_PI).x"), "FLOAT field never indexes raw HALF_PI as f32");
   assert.ok(!kFloat.code.includes("(TAU).x"), "FLOAT field never indexes raw TAU as f32");

   const kInt = emit({
      set: { ast: scalar(0) },
      run: { ast: neg({ type: "identifier", name: "HALF_PI" }) },
   });
   assert.ok(
      kInt.code.includes("(-(_f32_to_iq3(vec3<f32>(HALF_PI))))"),
      "INT field converts math constants to fixed-point values before negation"
   );
   console.log("ok  field emit: math constants are value-shaped");
}

// ---------------------------------------------------------------------------
// 2. FLOAT kernels carry zero fixed-point symbols.
// ---------------------------------------------------------------------------
// `_q[a-z]` catches every fixed-point helper (_qadd, _qmul, _qrand_core, ...);
// the float preamble's own helpers (_rand1, _hash_u32, _vec_sum3, ...) do not
// match. Q/QU consts and the _iq/_f32_to_iq interop family are checked
// explicitly.

const FIXED_POINT_PATTERNS = [
   /\bconst Q\b/,
   /\bconst QU\b/,
   /_iq_to_f32/,
   /_f32_to_iq/,
   /\b_q[a-z]/,
];

for (const [label, program] of Object.entries(INT_CASES)) {
   const k = emit(program, { mode: "FLOAT" });
   for (const pat of FIXED_POINT_PATTERNS) {
      assert.ok(
         !pat.test(k.code),
         `FLOAT ${label}: fixed-point symbol ${pat} leaked into a float kernel`
      );
   }
   console.log(`ok  FLOAT boundary clean: ${label}`);
}

// ---------------------------------------------------------------------------
// 3. Q and QU both match the injected scale.
// ---------------------------------------------------------------------------
// Field.scale is locked to 65536 (Field._normalizeScale), but the backend
// injection mechanism must stay scale-correct so lifting the lock later is
// a Field-level change only. Tested with a non-default value on purpose.

{
   const k = emit(INT_CASES.basic, { scale: 1024 });
   assert.match(k.code, /const Q\s*:\s*i32\s*=\s*1024\s*;/, "Q not injected from scale");
   assert.match(k.code, /const QU\s*:\s*u32\s*=\s*1024u\s*;/, "QU not injected from scale");
   assert.ok(!/\b65536u?\b/.test(k.code), "default 65536 still present in scaled INT kernel");
   console.log("ok  Q/QU injection at scale 1024");
}

// ---------------------------------------------------------------------------
// 4. LATT in INT mode throws at the backend.
// ---------------------------------------------------------------------------

{
   const program = {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "lattice", kind: "LATT", geometry: "RECT",
         coord: { type: "identifier", name: "C" },
         body: { type: "identifier", name: "L" },
         swizzle: null,
      } },
   };
   assert.throws(
      () => emit(program),
      /FLOAT mode only/,
      "LATT in INT mode should be rejected by the backend"
   );
   console.log("ok  LATT rejected in INT mode (Field-level guard demotes before this)");
}

// ---------------------------------------------------------------------------
// 5. VALUE->COORD boundary (B1 regression).
// ---------------------------------------------------------------------------
// Every value-space expression entering a coordinate position must cross
// into f32 coord space via _iq_to_f32 exactly once. The leak signature is a
// float builtin applied directly to a textureLoad result (i32 in INT mode).

const COORD_BOUNDARY_CASES = {
   "abs-lookup-value-coord": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "abs", coords: [
         { ...selfBareLookup, swizzle: "x" },
         scalar(0.5),
      ] } },
   },
   "rel-lookup-value-coord": {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [
         { type: "call", name: "add", args: [{ ...selfBareLookup, swizzle: "x" }, scalar(1)] },
         scalar(0),
      ] } },
   },
   "reducer-value-args": {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: null, reducerName: "SUM", shape: "RAD", mode: "rel",
         args: [{ ...selfBareLookup, swizzle: "x" }],
         body: { type: "identifier", name: "V" },
         swizzle: null,
      } },
   },
   "reducer-local-in-nested-coord": {
      // Inside the reducer body, V (vec3<i32> local) feeds a nested lookup's
      // coordinate — must cross the boundary like any other value.
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: null, reducerName: "MAX", shape: "BOX", mode: "rel",
         args: [
            { type: "vector", elements: [scalar(-1), scalar(-1)] },
            { type: "vector", elements: [scalar(1), scalar(1)] },
         ],
         body: { type: "lookup", fieldName: null, mode: "abs", coords: [
            { type: "identifier", name: "V", swizzle: "x" },
            scalar(0.5),
         ] },
         swizzle: null,
      } },
   },
   "field-metadata-in-coord": {
      // `field` is raw cell counts (metadata), not fixed-point: at COORD
      // role it must emit as a plain f32 cast, never _iq_to_f32 (/Q).
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [
         { type: "call", name: "div", args: [
            { type: "identifier", name: "field", swizzle: "x" },
            scalar(2),
         ] },
         scalar(0),
      ] } },
   },
   "rand-in-coord": {
      // COORD role lowers through the FLOAT table even in INT kernels; the
      // INT preamble must carry the f32 helper copies (_rand_core etc.).
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "abs", coords: [
         { type: "call", name: "rand", args: [scalar(1)], swizzle: "x" },
         scalar(0.5),
      ] } },
   },
};

const LEAK = /(?:fract|floor|round|f32)\(\(*textureLoad/;

for (const [label, program] of Object.entries(COORD_BOUNDARY_CASES)) {
   const k = emit(program);
   const squashed = k.code.replace(/\s+/g, "");
   assert.ok(
      !LEAK.test(squashed),
      `INT ${label}: i32 textureLoad result reached f32 coord math without _iq_to_f32`
   );
   assert.ok(
      /_iq_to_f32/.test(k.code) || label === "field-metadata-in-coord" || label === "rand-in-coord",
      `INT ${label}: expected an _iq_to_f32 boundary conversion in the kernel`
   );
   console.log(`ok  coord boundary: ${label}`);

   // The same programs must stay float-clean in FLOAT mode.
   const kf = emit(program, { mode: "FLOAT" });
   for (const pat of FIXED_POINT_PATTERNS) {
      assert.ok(
         !pat.test(kf.code),
         `FLOAT ${label}: fixed-point symbol ${pat} leaked into a float kernel`
      );
   }
}

// field-metadata case: assert the metadata cast is the plain-f32 form, not
// a Q division.
{
   const k = emit(COORD_BOUNDARY_CASES["field-metadata-in-coord"]);
   assert.ok(
      k.code.includes("vec3<f32>(f32(dims.x), f32(dims.y), 1.0)"),
      "field metadata at COORD role should emit a plain f32 cast of dims"
   );
}

// ---------------------------------------------------------------------------
// 6. COORD->VALUE conversion is unclamped (B7 regression).
// ---------------------------------------------------------------------------
// Float mode passes coord values through unchanged; the INT conversion must
// not clamp, or coordDom SIGNED silently zeroes negative coordinates. The
// old clamping helper (_f32_to_iq3_from_normalized) must be gone entirely.

{
   const k = emit(
      {
         // `C` read at VALUE role: cell coord crossing into value space.
         set: { ast: { type: "identifier", name: "C" } },
         run: { ast: { type: "identifier", name: "C" } },
      },
      { coordDom: "SIGNED", stateDom: "SIGNED" }
   );
   assert.ok(
      !k.code.includes("_from_normalized"),
      "B7: clamping coord->value conversion must not be emitted"
   );
   assert.match(
      k.code,
      /_f32_to_iq3\(\(*cell/,
      "B7: C at VALUE role should convert via unclamped _f32_to_iq3(cell...)"
   );
   console.log("ok  coord->value unclamped under SIGNED coordDom (B7)");
}

// ---------------------------------------------------------------------------
// 7. LATT emission structure (FLOAT mode).
// ---------------------------------------------------------------------------
// The lattice body is emitted ONCE as `_latt_rect_N_body` and called per
// corner. The coordinate is an argument, so LATTs that differ only in it
// (octaves) share one function; the hash/rand helpers are shared per kernel. Regression for the body-as-function refactor —
// also the contract any future lattice geometry (or 3D trilinear variant)
// builds on.

{
   const lattNode = (mult, fn = "dot") => ({
      type: "lattice", kind: "LATT", geometry: "RECT", blend: "QUINTIC",
      coord: { type: "call", name: "mlt", args: [
         { type: "identifier", name: "C" }, scalar(mult),
      ] },
      body: { type: "call", name: fn, args: [
         { type: "identifier", name: "R" }, { type: "identifier", name: "D" },
      ] },
      swizzle: null,
   });

   const k = emit(
      {
         set: { ast: scalar(0) },
         run: { ast: { type: "call", name: "add", args: [lattNode(8), lattNode(16), lattNode(8, "dst")] } },
      },
      { mode: "FLOAT" }
   );

   const count = (re) => (k.code.match(re) || []).length;
   assert.equal(count(/fn _latt_hash/g), 1, "shared lattice hash emitted exactly once");
   assert.equal(count(/fn _latt_rand_vec3\(/g), 1, "shared lattice rand emitted exactly once");
   assert.equal(count(/fn _latt_rect_\d+_body/g), 2, "one body fn per distinct body: octaves share");
   assert.equal(count(/let _latt_rect_0_v\d* = _latt_rect_0\(/g), 2, "one call per octave");
   // 4 corner calls per instance + 1 definition each = 5 occurrences each.
   assert.equal(count(/_latt_rect_0_body\(/g), 5, "instance 0: body defined once, called 4x");
   assert.equal(count(/_latt_rect_1_body\(/g), 5, "instance 1: body defined once, called 4x");
   console.log("ok  LATT structure: shared helpers + body-as-function");
}

// ---------------------------------------------------------------------------
// 8. LATT.CUBE — 3D trilinear geometry (FLOAT mode).
// ---------------------------------------------------------------------------
// 8 corners via the 3D rand variant, trilinear mix ending in T.z. A mixed
// RECT+CUBE kernel shares one helper block and keeps per-geometry naming.

{
   const lattGeo = (geometry, mult) => ({
      type: "lattice", kind: "LATT", geometry, blend: "QUINTIC",
      coord: { type: "call", name: "mlt", args: [
         { type: "identifier", name: "C" }, scalar(mult),
      ] },
      body: { type: "call", name: "dot", args: [
         { type: "identifier", name: "R" }, { type: "identifier", name: "D" },
      ] },
      swizzle: null,
   });

   const k = emit(
      {
         set: { ast: scalar(0) },
         run: { ast: { type: "call", name: "add", args: [
            lattGeo("RECT", 8), lattGeo("CUBE", 8),
         ] } },
      },
      { mode: "FLOAT" }
   );

   const count = (re) => (k.code.match(re) || []).length;
   assert.equal(count(/fn _latt_hash/g), 1, "mixed kernel: one shared hash");
   assert.equal(count(/fn _latt_rand_vec3_3d/g), 1, "3D rand variant emitted once");
   assert.equal(count(/fn _latt_cube_\d+_body/g), 1, "one body fn for the CUBE instance");
   // 8 corner calls + 1 definition = 9 occurrences.
   assert.equal(count(/_latt_cube_1_body\(/g), 9, "CUBE: body defined once, called 8x");
   assert.ok(/return mix\(VY0, VY1, T\.z\);/.test(k.code), "CUBE: trilinear mix ends in T.z");
   assert.ok(/_latt_rect_0_body\(.*_latt_rand_vec3\(cell\.xy \+ /.test(k.code), "RECT points are hashed in 2D");
   assert.ok(k.code.includes("vec3<i32>(lattCoordIn.i.xy, 0)"), "RECT ignores the coordinate's z");

   // GLOBAL (the default) carries the coordinate as cell + fraction, LOCAL as one vec3.
   const local = lattGeo("RECT", 8);
   local.precision = "LOCAL";
   const kLocal = emit({ set: { ast: scalar(0) }, run: { ast: local } }, { mode: "FLOAT" });
   assert.equal(count(/struct _Fx/g), 1, "coordinate arithmetic emitted once");
   assert.ok(!kLocal.code.includes("_fx"), "LOCAL emits none of it");
   assert.ok(/fn _latt_rect_0\(lattCoordIn: vec3<f32>, /.test(kLocal.code), "LOCAL passes a vec3");
   console.log("ok  LATT.CUBE structure: 8 corners, trilinear, shared helpers");
}

// A coordinate's arithmetic is exact; anything else in it is emitted once, as f32.
{
   const { UtoAST } = await import("../../src/compiler/UtoAST.js");
   const { emitExactCoord } = await import("../../src/wgsl/lattice/LattCoord.js");
   let leaves = 0;
   const coord = (source) => {
      leaves = 0;
      return emitExactCoord(UtoAST.parse(source), (n) => {
         leaves++;
         return { expr: n.name ?? String(n.value), isVec3: n.type !== "scalar" };
      });
   };
   assert.equal(coord("C"), "_fx(C)");
   assert.equal(coord("add(C, $o)"), "_fx_add(_fx(C), _fx($o))");
   assert.equal(coord("mlt(add(C, $o), 8)"), "_fx_muln(_fx_add(_fx(C), _fx($o)), 8u)");
   assert.equal(coord("sin(add(C, 1))"), "_fx(sin)");
   assert.equal(coord("mlt(C, $o).yx"), "_fx_yxx(_fx_mulff(C, $o))");
   coord("(".repeat(100) + "add(C, 1)" + ")".repeat(100));
   assert.equal(leaves, 2, "nesting does not repeat work");
   console.log("ok  LATT coordinates: exact arithmetic, f32 leaves");
}

// ---------------------------------------------------------------------------
// 9. Storage precision (`store`).
// ---------------------------------------------------------------------------
// Compute stays f32 — only the storage texture declaration narrows. INT
// requires F32 store (backend last-line-of-defense; Field demotes upstream).

{
   const program = {
      set: { ast: scalar(0) },
      run: { ast: { type: "call", name: "add", args: [selfBareLookup, scalar(0.01)] } },
   };

   const cases = {
      F32: "rgba32float",
      F16: "rgba16float",
      U8: "rgba8unorm",
   };

   for (const [store, format] of Object.entries(cases)) {
      const k = emit(program, { mode: "FLOAT", store });
      assert.ok(
         k.code.includes(`texture_storage_2d<${format}, write>`),
         `store ${store}: expected storage format ${format}`
      );
      // Self-input sampling stays f32 regardless of store.
      assert.ok(
         k.code.includes("texture_2d<f32>"),
         `store ${store}: self input must remain texture_2d<f32>`
      );
      console.log(`ok  store ${store} -> ${format}`);
   }

   assert.throws(
      () => emit(program, { mode: "INT", store: "F16" }),
      /INT mode requires store F32/,
      "INT + non-F32 store must be rejected by the backend"
   );
   console.log("ok  store: INT requires F32 (backend guard)");
}

// ---------------------------------------------------------------------------
// 10. Reducer dedup + call hoisting (perf; the macro-expansion multiplier).
// ---------------------------------------------------------------------------
// Macros are expanded, so a macro holding a reducer re-emits it at
// every reference. Identical reducer sources must intern to ONE helper, and
// each unique call must execute ONCE per phase (hoisted `let`), no matter
// how many times the expression references it.

{
   const vec2ast = (a, b) => ({ type: "vector", elements: [scalar(a), scalar(b)] });
   const reducer = () => ({
      type: "reducer", fieldName: "B", reducerName: "SUM", shape: "BOX", mode: "abs",
      args: [vec2ast(-1, -1), vec2ast(1, 1)],
      body: { type: "call", name: "sub", args: [
         { type: "identifier", name: "V" }, { type: "identifier", name: "C" },
      ] },
      swizzle: null,
   });

   const k = emit(
      {
         set: { ast: scalar(0) },
         run: { ast: { type: "call", name: "add", args: [
            { type: "call", name: "add", args: [reducer(), reducer()] },
            reducer(),
         ] } },
         ...DEP_B("FLOAT"),
      },
      { mode: "FLOAT" }
   );

   const count = (re) => (k.code.match(re) || []).length;
   assert.equal(count(/fn _reduce_\d+\(/g), 1, "identical reducers intern to one helper");
   assert.equal(count(/let _reduce_\d+_v = /g), 1, "one hoisted execution per unique reducer");
   assert.equal(count(/_reduce_\d+\(ix, iy, dims\)/g), 1, "exactly one call site (the hoist)");
   assert.ok(count(/_reduce_0_v/g) >= 4, "expression references the hoisted local");
   console.log("ok  reducer dedup + hoist: 3 references -> 1 helper, 1 execution");
}

// Lattices intern by source too (AUDIT A4): duplicate LATTs collapse to one
// helper pair and one hoisted execution.
{
   const latt = () => ({
      type: "lattice", kind: "LATT", geometry: "RECT", blend: "QUINTIC",
      coord: { type: "call", name: "mlt", args: [
         { type: "identifier", name: "C" }, scalar(8),
      ] },
      body: { type: "identifier", name: "R" },
      swizzle: null,
   });

   const k = emit(
      {
         set: { ast: scalar(0) },
         run: { ast: { type: "call", name: "add", args: [latt(), latt()] } },
      },
      { mode: "FLOAT" }
   );

   const count = (re) => (k.code.match(re) || []).length;
   assert.equal(count(/fn _latt_rect_\d+\(/g), 1, "identical lattices intern to one helper");
   assert.equal(count(/let _latt_rect_\d+_v = /g), 1, "one hoisted execution per unique lattice");
   console.log("ok  lattice dedup + hoist: 2 references -> 1 helper, 1 execution");
}

// ---------------------------------------------------------------------------
// 11. Volume kernel scaffold.
// ---------------------------------------------------------------------------
// depth > 1 switches the SELF textures to texture_3d/_storage_3d, adds the
// z lane (iz, bounds, cell.z, field.z, vec3 store), and (4,4,4) workgroups.
// 2D deps still bind texture_2d (the trivial direction works).
// Not-yet-supported constructs throw clean Pass-2/3 errors.

{
   const program3D = {
      set: { ast: { type: "identifier", name: "C" } },
      run: { ast: { type: "call", name: "add", args: [selfBareLookup, scalar(0.01)] } },
   };

   const k = emit(program3D, { mode: "FLOAT", depth: 8 });
   const c = k.code;
   assert.ok(c.includes("var inputTex : texture_3d<f32>;"), "3D self input decl");
   assert.ok(c.includes("texture_storage_3d<rgba32float, write>"), "3D self output decl");
   assert.ok(c.includes("gid.z >= dims.z"), "z bounds check");
   assert.ok(c.includes("let iz = gid.z;"), "iz local");
   assert.ok(c.includes("(f32(iz) + 0.5) / f32(dims.z)"), "cell.z is real");
   assert.ok(c.includes("f32(dims.z)"), "field metadata z");
   assert.ok(c.includes("textureLoad(inputTex, vec3<i32>(i32(ix), i32(iy), i32(iz)), 0)"),
      "bare self lookup loads own voxel");
   assert.ok(c.includes("textureStore(outputTex, vec3<i32>(i32(ix), i32(iy), i32(iz))"),
      "vec3 store");
   assert.ok(c.includes("@workgroup_size(4, 4, 4)"), "3D workgroup shape");
   assert.equal(k.workgroupSizeZ, 4, "workgroupSizeZ returned");

   // The trivial direction: 3D kernel sampling a 2D dep — texture_2d as ever.
   const kDep = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "B", coords: [], mode: null } },
      ...DEP_B("FLOAT"),
   }, { mode: "FLOAT", depth: 8 });
   assert.ok(kDep.code.includes("var BTex : texture_2d<f32>;"),
      "2D dep binds texture_2d from a 3D kernel");

   // Self coord-lookups and reducers in 3D are tested in §12; here, just
   // that they don't throw at depth 8.
   assert.doesNotThrow(() => emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [scalar(1), scalar(0)] } },
   }, { mode: "FLOAT", depth: 8 }), "self coord-lookup in 3D works");

   const ki = emit(program3D, { mode: "INT", depth: 8 }).code;
   assert.ok(ki.includes("var inputTex : texture_3d<i32>;"), "I32 volume input");
   assert.ok(ki.includes("texture_storage_3d<rgba32sint, write>"), "I32 volume output");

   console.log("ok  3D: volume scaffold, trivial-direction deps, I32 volumes");
}

// 2D emission must be COMPLETELY unaffected by the 3D machinery: depth: 1
// through the new plumbing is byte-identical to not passing depth at all.
{
   const program = {
      set: { ast: { type: "call", name: "rand", args: [scalar(1)] } },
      run: { ast: { type: "call", name: "add", args: [selfBareLookup, scalar(0.01)] } },
   };
   const a = emit(program, { mode: "FLOAT" }).code;
   const b = emit(program, { mode: "FLOAT", depth: 1 }).code;
   assert.equal(a, b, "depth: 1 emission is byte-identical");
   assert.ok(a.includes("let iz = 0u;"), "2D kernels expose zero z to rand");
   assert.ok(a.includes("_rand_core(vec3<f32>(1.0, 1.0, 1.0), ix, iy, iz)"),
      "2D rand hashes an explicit zero z lane");
   console.log("ok  3D: depth-1 byte-invariance (in-process)");
}

{
   const program = {
      set: { ast: { type: "call", name: "rand", args: [scalar(1)] } },
      run: { ast: { type: "call", name: "srand", args: [scalar(2)] } },
   };
   const c = emit(program, { mode: "FLOAT", depth: 8 }).code;
   assert.ok(c.includes("let iz = gid.z;"), "3D rand uses the executing z local");
   assert.ok(c.includes("_rand_core(vec3<f32>(1.0, 1.0, 1.0), ix, iy, iz)"),
      "3D rand hashes ix/iy/iz");
   assert.ok(c.includes("(_rand_core(vec3<f32>(2.0, 2.0, 2.0), ix, iy, iz) * 2.0 - 1.0)"),
      "3D srand hashes ix/iy/iz");
   assert.ok(c.includes("fn _rand1(seed:u32,ix:u32,iy:u32,iz:u32)->f32"),
      "float rand helper accepts z");
   assert.ok(c.includes("^(iz*2654435761u)^"), "float rand helper mixes z into hash");
   console.log("ok  3D rand/srand: z lane participates in field hash");
}

// ---------------------------------------------------------------------------
// 12. 3D — self addressing (rel/abs lookups + relative BOX reducer).
// ---------------------------------------------------------------------------
// The z offset/coord rides the SAME wrapTexel / emitTexCoord3 bound machinery
// as x/y — verified by emitting under WRAP vs CLAMP and diffing the z lane.

const id = (n, s) => ({ type: "identifier", name: n, swizzle: s || null });
const vec3ast = (a, b, c) => ({ type: "vector", elements: [scalar(a), scalar(b), scalar(c)] });

{
   // Self relative lookup with a z offset.
   const relZ = {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [scalar(0), scalar(0), scalar(1)] } },
   };
   const k = emit(relZ, { mode: "FLOAT", depth: 8 });
   assert.ok(k.code.includes("i32(iz) + i32(round"), "rel self lookup offsets iz by dz");
   assert.ok(k.code.includes("% i32(dims.z)"), "z offset wraps in dims.z (WRAP default)");
   console.log("ok  3D: rel self lookup carries z");

   // Bound policy reaches z: WRAP -> mod on z, CLAMP -> clamp on z. Same
   // wrapTexel seam as x/y, so the z form mirrors them exactly.
   const kClamp = emit(relZ, { mode: "FLOAT", depth: 8, bound: "CLAMP" });
   assert.ok(!kClamp.code.includes("% i32(dims.z)"), "CLAMP: no mod on z");
   assert.ok(kClamp.code.includes("clamp((i32(iz) + i32(round"), "CLAMP: z offset clamps lower");
   assert.ok(kClamp.code.includes("0, i32(dims.z) - 1)"), "CLAMP: z offset clamps to [0, dims.z-1]");
   console.log("ok  3D: z offset respects bound policy (WRAP vs CLAMP)");

   // Self absolute lookup with explicit z coord -> emitTexCoord3.
   const absZ = {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "abs", coords: [scalar(0.5), scalar(0.5), id("C", "z")] } },
   };
   const kAbs = emit(absZ, { mode: "FLOAT", depth: 8, coordDom: "SIGNED" });
   assert.ok(/i32\(dims\.z\) - 1/.test(kAbs.code), "abs self lookup quantizes z to texel");
   console.log("ok  3D: abs self lookup carries z (coordDom-mapped)");
}

{
   // The convolution case: self relative BOX reducer over a 3×3×3 window.
   const conv = {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: null, reducerName: "AVG", shape: "BOX", mode: "rel",
         args: [vec3ast(-1, -1, -1), vec3ast(1, 1, 1)],
         body: id("V"),
         swizzle: null,
      } },
   };
   const k = emit(conv, { mode: "FLOAT", depth: 8 });
   const c = k.code;
   assert.ok(c.includes("fn _reduce_0(ix: u32, iy: u32, iz: u32, dims: vec3<u32>)"), "3D reducer signature");
   assert.ok(/for \(var rz/.test(c) && /for \(var ry/.test(c) && /for \(var rx/.test(c), "triple loop");
   assert.ok(c.includes("count_x * count_y * count_z"), "3D sample count");
   assert.ok(c.includes("% i32(dims.z)"), "reducer z texel wraps (bound policy)");
   assert.ok(c.includes("textureLoad(inputTex, vec3<i32>(sx, sy, sz), 0)"), "3D voxel sample");
   assert.ok(c.includes("_reduce_0(ix, iy, iz, dims)"), "3D reducer call passes iz");
   console.log("ok  3D: self relative BOX reducer (3D convolution)");

   // A 2D-authored window on a 3D field stays in-plane (z extent 0).
   const flat = {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: null, reducerName: "SUM", shape: "BOX", mode: "rel",
         args: [{ type: "vector", elements: [scalar(-1), scalar(-1)] },
                { type: "vector", elements: [scalar(1), scalar(1)] }],
         body: id("V"), swizzle: null,
      } },
   };
   const kf = emit(flat, { mode: "FLOAT", depth: 8 });
   assert.ok(kf.code.includes("let rz0 = i32(round(((vec3<f32>(-1.0, -1.0, 0.0)).z)))"), "2D window -> z extent 0");
   console.log("ok  3D: 2D window on a 3D field stays in-plane");

   // 3D RAD: a scalar radius splats to all three axes -> a sphere.
   {
      const kr = emit({
         set: { ast: scalar(0) },
         run: { ast: {
            type: "reducer", fieldName: null, reducerName: "SUM", shape: "RAD", mode: "rel",
            args: [scalar(2)], body: id("V"), swizzle: null,
         } },
      }, { mode: "FLOAT", depth: 8 });
      assert.ok(kr.code.includes("let rad_z ="), "3D RAD carries a z radius");
      assert.ok(/let ri_z = i32\(rad_z\);/.test(kr.code) && kr.code.includes("var rz: i32 = -ri_z; rz <= ri_z;"), "3D RAD bounds z by floor(rad_z)");
      console.log("ok  3D: RAD emits a sphere (scalar radius splats)");
   }

   // 3D RAD with z extent 0 stays a flat ellipse inside the volume.
   {
      const kflat = emit({
         set: { ast: scalar(0) },
         run: { ast: {
            type: "reducer", fieldName: null, reducerName: "SUM", shape: "RAD", mode: "rel",
            args: [vec3ast(2, 3, 0)], body: id("V"), swizzle: null,
         } },
      }, { mode: "FLOAT", depth: 8 });
      assert.ok(kflat.code.includes("(vec3<f32>(2.0, 3.0, 0.0)).z"), "z radius reaches the scaffold");
      console.log("ok  3D: RAD((2,3,0)) is a flat ellipse (zero z extent)");
   }

   // A volume reducing over a flat field: the helper takes iz, the flat
   // source is read with a vec2 texel, and its z is its one layer.
   const over2D = emit({
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName: "B", reducerName: "SUM", shape: "BOX", mode: "rel",
         args: [vec3ast(-1, -1, -1), vec3ast(1, 1, 1)], body: id("V"), swizzle: null,
      } },
      ...DEP_B("FLOAT"),
   }, { mode: "FLOAT", depth: 8, sample: "DEST" }).code;
   assert.ok(/fn _reduce_0\(ix: u32, iy: u32, iz: u32, dims: vec3<u32>\)/.test(over2D), "3D-over-2D helper takes iz");
   assert.ok(over2D.includes("textureLoad(BTex, vec2<i32>(sx, sy), 0)"), "flat source read with a vec2 texel");
   assert.ok(over2D.includes("for (var rz: i32 = rz0;"), "DEST walks the volume's own z");
   console.log("ok  3D reducer over a flat field");
}

// ---------------------------------------------------------------------------
// 13. 3D — dimensionality-aware dependency sampling.
// ---------------------------------------------------------------------------
// A volume dep is read through a texture_3d binding. Both directions are first-class: 2D-samples-
// 3D (explicit coords) and 3D-samples-3D (incl. relative). z rides the same
// bound seam as x/y.

const DEP_VOL = (depthVal = 8) => ({
   dependencies: ["cube"],
   dependencyModes: { cube: "FLOAT" },
   dependencyScales: { cube: 65536 },
   dependencyDims: { cube: [32, 32, depthVal] },
   dependencyCoordDoms: { cube: "UNIT" },
   dependencyStateDoms: { cube: "UNIT" },
   dependencyBounds: { cube: "WRAP" },
});

{
   // 2D field, absolute lookup into a 3D dep at an explicit/computed z.
   const k = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "cube", mode: "abs", coords: [scalar(0.5), scalar(0.5), scalar(0.3)] } },
      usesSelf: false,
      ...DEP_VOL(),
   }, { mode: "FLOAT", depth: 1 });
   assert.ok(k.code.includes("var cubeTex : texture_3d<f32>;"), "3D dep binds texture_3d");
   assert.ok(k.code.includes("i32(cubeTexDims.z) - 1"), "abs into 3D dep quantizes z");
   assert.equal((k.bindingLayout.depPolicies.cube.dimensionality), "3d", "dep policy dimensionality=3d");
   console.log("ok  3D: 2D field absolutely samples a 3D dep");

   // 2D field, BARE lookup into a 3D dep -> middle plane (cell.z is the layer centre).
   const kb = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "cube", coords: [], mode: null } },
      usesSelf: false,
      ...DEP_VOL(),
   }, { mode: "FLOAT", depth: 1 });
   assert.ok(kb.code.includes("textureLoad(cubeTex,"), "bare 3D dep load");
   assert.ok(kb.code.includes("texture_3d<f32>"), "bare path uses 3D binding");
   console.log("ok  3D: 2D field bare-samples a 3D dep (middle plane)");

   // 3D field, RELATIVE lookup into a 3D dep (SRC) -> z offset via wrapTexel.
   const kr = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "cube", mode: "rel", coords: [scalar(0), scalar(0), scalar(1)] } },
      usesSelf: false,
      ...DEP_VOL(),
   }, { mode: "FLOAT", depth: 8, sample: "SOURCE" });
   assert.ok(kr.code.includes("% i32(cubeTexDims.z)"), "3D->3D rel wraps z in dep dims");
   assert.ok(/vec3<i32>\(/.test(kr.code), "3D dep rel uses vec3 texel");
   console.log("ok  3D: 3D field relatively samples a 3D dep (z via bound)");

   // 2D field RELATIVE into a 3D dep: offsets from the middle plane (a flat
   // field's z is its layer's centre), in the dep's grid under SOURCE.
   const kr2 = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "cube", mode: "rel", coords: [scalar(0), scalar(0), scalar(1)] } },
      usesSelf: false,
      ...DEP_VOL(),
   }, { mode: "FLOAT", depth: 1, sample: "SOURCE" }).code;
   assert.ok(kr2.includes("i32(floor(0.5 * f32(cubeTexDims.z)))"), "2D-rel-into-3D starts at the middle plane");
   console.log("ok  3D: 2D field relatively samples a volume");

   // The 3D-samples-2D trivial direction still binds texture_2d.
   const k2 = emit({
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: "B", coords: [], mode: null } },
      ...DEP_B("FLOAT"),
   }, { mode: "FLOAT", depth: 8 });
   assert.ok(k2.code.includes("var BTex : texture_2d<f32>;"), "2D dep still texture_2d from 3D kernel");
   console.log("ok  3D: 3D-samples-2D still binds texture_2d");
}

// ---------------------------------------------------------------------------
// 13b. LATT inside a 3D field — volumetric noise.
// ---------------------------------------------------------------------------
// Lattices are coordinate-space, so the only 3D change is the helper getting
// an iz param + vec3 dims so `cell` (and C in the coord expr) has its z lane.
// LATT.CUBE[C*8] then varies noise through the volume per voxel.

{
   const lattCube3D = {
      set: { ast: scalar(0) },
      run: { ast: {
         type: "lattice", kind: "LATT", geometry: "CUBE", blend: "QUINTIC",
         coord: { type: "call", name: "mlt", args: [id("C"), scalar(8)] },
         body: id("R"),
         swizzle: null,
      } },
   };
   const k = emit(lattCube3D, { mode: "FLOAT", depth: 8, coordDom: "SIGNED" });
   assert.ok(/fn _latt_cube_\d+\(lattCoordIn: _Fx, ix: u32, iy: u32, iz: u32, dims: vec3<u32>\)/.test(k.code),
      "3D LATT helper has iz + vec3 dims");
   assert.ok(/_latt_cube_\d+\(.*, ix, iy, iz, dims\)/.test(k.code), "3D LATT call passes iz");
   assert.ok(k.code.includes("(f32(iz) + 0.5)"), "lattice cell carries a real z");
   console.log("ok  3D LATT.CUBE: volumetric lattice noise inside a 3D field");

   // LATT.RECT in a 3D field also compiles (2D geometry; same noise per z).
   assert.doesNotThrow(() => emit({
      set: { ast: scalar(0) },
      run: { ast: {
         type: "lattice", kind: "LATT", geometry: "RECT", blend: "QUINTIC",
         coord: { type: "call", name: "mlt", args: [id("C"), scalar(8)] },
         body: id("R"), swizzle: null,
      } },
   }, { mode: "FLOAT", depth: 8 }), "LATT.RECT in 3D field compiles");

   // LATT is still refused in I32, 3D or not (the field falls back to F32).
   assert.throws(() => emit(lattCube3D, { mode: "INT", depth: 8 }),
      /FLOAT mode only/, "INT 3D LATT refused");
   console.log("ok  3D LATT: RECT compiles, INT refused");
}

// ---------------------------------------------------------------------------
// 14. 3D — formations sample volumes natively.
// ---------------------------------------------------------------------------
// A formation sampling a 3D field dep binds texture_3d + addresses with vec3;
// "slicing" is an authored coordinate (#cube[u, v, z]). 2D deps unchanged.

{
   const formProgram = (depName) => ({
      uniforms: new Set(), fieldDeps: [depName],
      slots: { color: { ast: {
         type: "lookup", fieldName: depName, mode: "abs",
         coords: [scalar(0.5), scalar(0.5), scalar(0.3)],
      } } },
   });

   // 3D dep: texture_3d binding, viewDimension 3d, vec3 texel with .z.
   const k3 = WGSLFormationBackend.compileSurface({
      program: formProgram("cube"), uniforms: [], uniformBindings: [],
      depDims: { cube: [32, 32, 8] },
   });
   assert.ok(k3.code.includes("var cubeTex : texture_3d<f32>;"), "formation 3D dep binds texture_3d");
   assert.ok(/vec3<i32>\(.*textureDimensions\(cubeTex\)\.z/.test(k3.code.replace(/\s+/g, " ")), "formation 3D dep vec3 texel");
   assert.equal(
      k3.bindingLayout.texturesLayout.entries.find((e) => e.binding === 0)?.texture?.viewDimension,
      "3d", "formation 3D dep layout viewDimension=3d");
   assert.deepEqual(k3.bindingLayout.textureDepKinds.cube, { is3D: true, isInt: false }, "formation dep kind: 3D float");
   console.log("ok  3D: surface formation samples a 3D field natively");

   // Same program, 2D dep: unchanged (texture_2d, viewDim 2d, no .z).
   const k2 = WGSLFormationBackend.compileSurface({
      program: formProgram("cube"), uniforms: [], uniformBindings: [],
      depDims: { cube: [32, 32, 1] },
   });
   assert.ok(k2.code.includes("var cubeTex : texture_2d<f32>;"), "formation 2D dep stays texture_2d");
   assert.equal(
      k2.bindingLayout.texturesLayout.entries.find((e) => e.binding === 0)?.texture?.viewDimension,
      "2d", "formation 2D dep layout viewDimension=2d");
   assert.ok(!k2.bindingLayout.textureDepKinds.cube.is3D, "2D dep not flagged 3D");
   console.log("ok  3D: 2D formation dep unaffected");

   // Instance formation, same checks (the headline 3D consumer).
   const ki = WGSLFormationBackend.compileInstance({
      program: formProgram("cube"), uniforms: [], uniformBindings: [],
      primitive: "CUBE", size: [8, 8, 1], depDims: { cube: [32, 32, 8] },
   });
   assert.ok(ki.code.includes("var cubeTex : texture_3d<f32>;"), "instance formation 3D dep binds texture_3d");
   console.log("ok  3D: instance formation samples a 3D field natively");

   // A volumetric instance lattice + bare #vol maps each instance to its
   // voxel: the per-instance cell coord carries z (cellUVW), so a (8,8,8)
   // instance lattice over an (8,8,8) field reads instance (x,y,z) -> voxel.
   const bareProg = {
      uniforms: new Set(), fieldDeps: ["vol"],
      slots: { color: { ast: { type: "lookup", fieldName: "vol", coords: [], mode: null } } },
   };
   const kv = WGSLFormationBackend.compileInstance({
      program: bareProg, uniforms: [], uniformBindings: [],
      primitive: "CUBE", size: [8, 8, 8], depDims: { vol: [8, 8, 8] },
   });
   assert.ok(kv.code.includes("let cellUVW"), "instance vertex emits 3D cell coord");
   assert.ok(/cellUVW\.z/.test(kv.code), "bare 3D-dep instance lookup uses the instance z");
   console.log("ok  3D: volumetric instance lattice maps to voxels (cellUVW.z)");

   // A single-sheet SURFACE has no z lane: bare 3D-dep reads the middle
   // plane (its one layer's centre, unit 0.5), like a flat field.
   const ks = WGSLFormationBackend.compileSurface({
      program: bareProg, uniforms: [], uniformBindings: [],
      depDims: { vol: [8, 8, 8] },
   });
   assert.ok(!ks.code.includes("cellUVW"), "surface has no instance z lane");
   assert.ok(ks.code.includes("var volTex : texture_3d<f32>;"), "surface still binds the volume");
   assert.ok(/floor\(clamp\(0\.5, 0\.0, 0\.999999\)\s*\* f32\(textureDimensions\(volTex\)\.z\)\)/.test(ks.code), "surface bare 3D-dep z = layer centre");
   console.log("ok  3D: surface bare 3D-dep reads the middle plane");

   // The C (formation projection) builtin carries the instance z on a
   // volumetric lattice, even with NO field dep: `i_pos = C` spreads
   // instances through the volume. A 2D lattice keeps C.z = 0 and emits no
   // cellUVW (byte-stable).
   const uvProg = { uniforms: new Set(), fieldDeps: [],
      slots: { iPos: { ast: { type: "identifier", name: "C", swizzle: null } } } };
   const kUv3 = WGSLFormationBackend.compileInstance({
      program: uvProg, uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 8],
   });
   assert.ok(kUv3.code.includes("let cellUVW"), "volumetric lattice emits cellUVW for UV.z");
   assert.ok(/cellUVW\.z \* 2\.0 - 1\.0/.test(kUv3.code), "UV.z carries the instance layer");

   const kUv2 = WGSLFormationBackend.compileInstance({
      program: uvProg, uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 1],
   });
   assert.ok(!kUv2.code.includes("cellUVW"), "2D lattice emits no cellUVW");
   assert.ok(kUv2.code.includes("cellUV.y * 2.0 - 1.0, 0.0)"), "2D lattice C.z is literal 0");
   console.log("ok  3D: C.z carries instance layer on volumetric lattices");

   // coordDom on formations: SIGNED (default) remaps C to [-1,1]; UNIT passes
   // [0,1] through. The abs-lookup case below verifies field sampling undoes
   // this same mapping so #A[C] addresses the matching texel.
   const cdProg = (coordDom) => ({
      uniforms: new Set(), fieldDeps: [], coordDom,
      slots: { iPos: { ast: { type: "identifier", name: "C", swizzle: null } } },
   });
   const kSig = WGSLFormationBackend.compileInstance({
      program: cdProg("SIGNED"), uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 8] });
   const kUnit = WGSLFormationBackend.compileInstance({
      program: cdProg("UNIT"), uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 8] });
   assert.ok(/cellUV\.x \* 2\.0 - 1\.0/.test(kSig.code), "coordDom SIGNED remaps C to [-1,1]");
   assert.ok(kUnit.code.includes("vec3<f32>(cellUV.x, cellUV.y, cellUVW.z)"), "coordDom UNIT passes C through [0,1]");
   // Default (no coordDom) must equal SIGNED — byte-identical to pre-feature.
   const kDef = WGSLFormationBackend.compileInstance({
      program: { uniforms: new Set(), fieldDeps: [], slots: { iPos: { ast: { type: "identifier", name: "C", swizzle: null } } } },
      uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 8] });
   assert.equal(kDef.code, kSig.code, "formation coordDom default is SIGNED (byte-identical)");
   console.log("ok  formation coordDom: SIGNED default / UNIT passthrough");

   // Absolute field lookups (#A[coord]) must undo the formation's coordDom so
   // they land on the same texel a field absolute lookup would. Under SIGNED
   // (default) the coord is [-1,1] and needs *0.5+0.5 before quantizing; under
   // UNIT it is already [0,1] and passes through. Regression for the row/column
   // skipping caused by treating a SIGNED coord as already-[0,1].
   const absLookupProg = (coordDom) => ({
      uniforms: new Set(), fieldDeps: ["A"], coordDom,
      slots: { color: { ast: {
         type: "lookup", fieldName: "A", mode: "abs",
         coords: [{ type: "identifier", name: "C", swizzle: null }],
      } } },
   });
   const kAbsSig = WGSLFormationBackend.compileSurface({
      program: absLookupProg("SIGNED"), uniforms: [], uniformBindings: [],
      depDims: { A: [8, 8, 1] }, size: [8, 8, 1] });
   const kAbsUnit = WGSLFormationBackend.compileSurface({
      program: absLookupProg("UNIT"), uniforms: [], uniformBindings: [],
      depDims: { A: [8, 8, 1] }, size: [8, 8, 1] });
   assert.ok(/\* 0\.5 \+ 0\.5/.test(kAbsSig.code), "abs lookup remaps SIGNED coord to [0,1] before quantizing");
   assert.ok(!/\* 0\.5 \+ 0\.5/.test(kAbsUnit.code), "abs lookup passes UNIT coord through unchanged");
   console.log("ok  formation abs lookup: coordDom-mapped texel addressing (no row skipping)");

   // shade on SURFACE formations: SMOOTH emits interpolated per-vertex normals
   // (a normal varying computed in the vertex shader from plane.dim-sized grid
   // steps); FACE (default) keeps the faceted screen-derivative normal. Only
   // affects surface shading — no field-sampling change.
   const shProg = (shade) => ({
      uniforms: new Set(), fieldDeps: [], shade,
      slots: { displace: { ast: { type: "vector", elements: [
         { type: "scalar", value: 0 }, { type: "scalar", value: 0 }, { type: "scalar", value: 0 } ] } } },
   });
   const kSmooth = WGSLFormationBackend.compileSurface({
      program: shProg("SMOOTH"), uniforms: [], uniformBindings: [], depDims: {}, size: [32, 32, 1] });
   const kFace = WGSLFormationBackend.compileSurface({
      program: shProg("FACE"), uniforms: [], uniformBindings: [], depDims: {}, size: [32, 32, 1] });
   assert.ok(kSmooth.code.includes("out.normal"), "shade SMOOTH emits a vertex normal");
   assert.ok(kSmooth.code.includes("normalize(in.normal)"), "shade SMOOTH shades from the interpolated normal");
   assert.ok(/let n_du = 0\.03/.test(kSmooth.code), "shade SMOOTH bakes the 1/cols step (1/32) as a literal");
   assert.ok(!kSmooth.code.includes("dpdx"), "shade SMOOTH does not use screen derivatives");
   assert.ok(!kFace.code.includes("out.normal"), "shade FACE emits no vertex normal");
   assert.ok(kFace.code.includes("dpdx(in.worldPos)"), "shade FACE uses the screen-derivative normal");
   // Default (no shade) must equal FACE — byte-identical to pre-feature.
   const kFaceDefault = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { displace: { ast: { type: "vector", elements: [
            { type: "scalar", value: 0 }, { type: "scalar", value: 0 }, { type: "scalar", value: 0 } ] } } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [32, 32, 1] });
   assert.equal(kFaceDefault.code, kFace.code, "formation shade default is FACE (byte-identical)");
   console.log("ok  formation shade: FACE default / SMOOTH per-vertex normals");

   // sample on formations: INTERPOLATE bilinear-filters sampled fields (render
   // only). A 2D abs lookup routes through the uto_bilinear helper; NEAREST
   // keeps the integer textureLoad. Does NOT touch kernel field lookups.
   const smpProg = (sampleFilter) => ({
      uniforms: new Set(), fieldDeps: ["A"], sampleFilter,
      slots: { color: { ast: { type: "lookup", fieldName: "A", mode: "abs",
         coords: [{ type: "identifier", name: "C" }, { type: "scalar", value: 0 }], swizzle: null } } },
   });
   const kInterp = WGSLFormationBackend.compileSurface({
      program: smpProg("INTERPOLATE"), uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1] });
   const kNear = WGSLFormationBackend.compileSurface({
      program: smpProg("NEAREST"), uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1] });
   assert.ok(kInterp.code.includes("fn uto_bilinear"), "sample INTERPOLATE injects the bilinear helper");
   assert.ok(kInterp.code.includes("uto_bilinear(ATex"), "sample INTERPOLATE routes the lookup through bilinear");
   assert.ok(!kNear.code.includes("fn uto_bilinear"), "sample NEAREST injects no helper");
   assert.ok(kNear.code.includes("textureLoad(\n  ATex") || kNear.code.includes("textureLoad(ATex"), "sample NEAREST keeps integer textureLoad");
   // Default (no sample) must equal NEAREST — byte-identical to pre-feature.
   const kNearDefault = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["A"],
         slots: { color: { ast: { type: "lookup", fieldName: "A", mode: "abs",
            coords: [{ type: "identifier", name: "C" }, { type: "scalar", value: 0 }], swizzle: null } } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1] });
   assert.equal(kNearDefault.code, kNear.code, "formation sample default is NEAREST (byte-identical)");
   console.log("ok  formation sample: NEAREST default / INTERPOLATE bilinear");
}

// ---------------------------------------------------------------------------
// FORMATION LATT (formation host): the same lattice family fields use,
// lowered for the render stage. The noise math (hash/rand), blend lowering,
// and geometry descriptors are the SHARED modules — the no-parallel-pipeline
// tripwires below assert the shared helper block appears VERBATIM in both a
// field kernel and a formation shader.
// ---------------------------------------------------------------------------
{
   const lattNode = (mult, geometry = "RECT") => ({
      type: "lattice", kind: "LATT", geometry, blend: "QUINTIC",
      coord: { type: "call", name: "mlt", args: [
         { type: "identifier", name: "C", swizzle: null }, scalar(mult),
      ] },
      body: { type: "call", name: "dot", args: [
         { type: "identifier", name: "R", swizzle: null },
         { type: "identifier", name: "D", swizzle: null },
      ] },
      swizzle: null,
   });

   // Surface: shared helpers once, identical instances deduped to one helper.
   const ks = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { displace: { ast: { type: "call", name: "add",
            args: [lattNode(8), lattNode(8)] } } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1],
   });
   const count = (re) => (ks.code.match(re) || []).length;
   assert.equal(count(/fn _latt_hash/g), 1, "formation: shared lattice hash emitted exactly once");
   assert.equal(count(/fn _latt_rect_\d+\(/g), 1, "formation: identical LATTs dedup to one helper");
   assert.equal(count(/_latt_rect_0\(/g), 3, "one scaffold defined, called twice (no hoisting)");
   assert.ok(/latticePoint : vec3<f32>/.test(ks.code), "body params use the lexicon backend names");
   assert.ok(ks.code.includes(LATT_COMMON_HELPERS_WGSL), "formation embeds the SHARED helper block verbatim");

   // No-parallel-pipeline tripwire: a field LATT kernel embeds the exact
   // same shared block (same import, same bytes -> same noise).
   const kField = emit(
      { set: { ast: scalar(0) }, run: { ast: lattNode(8) } },
      { mode: "FLOAT" }
   );
   assert.ok(kField.code.includes(LATT_COMMON_HELPERS_WGSL), "field embeds the same SHARED helper block");
   console.log("ok  formation LATT: shared helpers, dedup, lexicon symbol names");

   // Instance formation: LATT in iPos evaluates coord at the cell coord.
   const ki = WGSLFormationBackend.compileInstance({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { iPos: { ast: lattNode(8) } } },
      uniforms: [], uniformBindings: [], primitive: "CUBE", size: [8, 8, 1],
   });
   assert.ok(/_latt_rect_0\([^)]*cellUV/.test(ki.code), "instance LATT call passes the cell coord uv");
   console.log("ok  formation LATT: instance host (cellUV threading)");

   // CUBE geometry: 3D rand variants emitted once, trilinear corners.
   const kc = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { displace: { ast: lattNode(8, "CUBE") } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1],
   });
   assert.equal((kc.code.match(/fn _latt_rand_vec3_3d/g) || []).length, 1, "CUBE: 3D rand emitted once");
   assert.ok(/_latt_cube_0\(/.test(kc.code), "CUBE scaffold emitted");
   console.log("ok  formation LATT: CUBE geometry (3D rand variants)");

   // Layered surface (strata): the call site forwards the per-layer uvw so
   // C.z inside coord/body is the sheet's own layer.
   const kl = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { displace: { ast: lattNode(8) } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 4],
   });
   assert.ok(/_latt_rect_0\([^;]*, uvw\)/.test(kl.code), "layered surface forwards uvw to the helper");
   console.log("ok  formation LATT: strata uvw threading");

   // LATT-free formations stay byte-stable (no lattice text at all).
   const k0 = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: [],
         slots: { displace: { ast: { type: "identifier", name: "C", swizzle: null } } } },
      uniforms: [], uniformBindings: [], depDims: {}, size: [8, 8, 1],
   });
   assert.ok(!k0.code.includes("_latt_"), "LATT-free formation emits no lattice text");
   console.log("ok  formation LATT: LATT-free shaders unchanged");
}

// ---------------------------------------------------------------------------
// FORMATION RELATIVE LOOKUPS — SRC semantics (matches the field default
// sample = SOURCE): offsets are in the SAMPLED FIELD's own texels, anchored
// at the element's cell coord (the bare-lookup anchor): uv' = uv +
// round(d) / dim(A) in unit space, then the usual clamped dep sampling.
// Independent of the formation's own dim by design.
// ---------------------------------------------------------------------------
{
   const rel = (coords, fieldName = "A") =>
      ({ type: "lookup", fieldName, mode: "rel", coords, swizzle: null });

   // Surface: offsets divide by the DEP's texture dimensions (not formation
   // cells) — the formation dim must not appear in the offset at all.
   const ks = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["A"],
         slots: { displace: { ast: rel([scalar(1), scalar(2)]) } } },
      uniforms: [], uniformBindings: [], depDims: { A: [32, 32, 1] }, size: [16, 8, 1],
   });
   assert.ok(ks.code.includes("round(1.0) / f32(textureDimensions(ATex).x)"), "x offset steps one dep texel");
   assert.ok(ks.code.includes("round(2.0) / f32(textureDimensions(ATex).y)"), "y offset steps dep texels");
   assert.ok(!/round\(1\.0\) \* 0\.1/.test(ks.code), "no formation-cell step in the offset");
   console.log("ok  formation rel lookup: dep-texel steps (SRC semantics)");

   // Instance lattice: anchored at cellUV, offsets still in dep texels.
   const ki = WGSLFormationBackend.compileInstance({
      program: { uniforms: new Set(), fieldDeps: ["A"],
         slots: { iPos: { ast: rel([scalar(1), scalar(1)]) } } },
      uniforms: [], uniformBindings: [], primitive: "CUBE", size: [10, 4, 1], depDims: { A: [32, 32, 1] },
   });
   assert.ok(ki.code.includes("cellUV.x + round(1.0) / f32(textureDimensions(ATex).x)"), "instance offset anchored at cellUV, dep texels");
   console.log("ok  formation rel lookup: instance anchor (SRC semantics)");

   // Strata + 3D dep: dz steps one TEXEL of the volume, anchored at the
   // sheet's own layer (uvw.z).
   const kl = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["V"],
         slots: { displace: { ast: rel([scalar(0), scalar(0), scalar(1)], "V") } } },
      uniforms: [], uniformBindings: [], depDims: { V: [8, 8, 8] }, size: [8, 8, 4],
   });
   assert.ok(kl.code.includes("uvw.z + round(1.0) / f32(textureDimensions(VTex).z)"), "strata dz anchored at layer, steps dep texels");
   console.log("ok  formation rel lookup: strata z anchor");

   // Single-sheet + 3D dep: dz is allowed under SRC — the anchor is the
   // middle plane (bare rule) and dz steps texels of the volume from it.
   const k1 = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["V"],
         slots: { displace: { ast: rel([scalar(0), scalar(0), scalar(3)], "V") } } },
      uniforms: [], uniformBindings: [], depDims: { V: [8, 8, 8] }, size: [8, 8, 1],
   });
   assert.ok(k1.code.includes("(0.5 + round(3.0) / f32(textureDimensions(VTex).z))"), "single sheet: dz from the middle plane");
   console.log("ok  formation rel lookup: single-sheet dz from the middle plane");

   // sample = DEST: offsets step the FORMATION's own lattice cells instead.
   // Asymmetric dims prove the axis mapping: dim = (16 rows, 8 cols) ->
   // x steps 1/cols = 0.125, y steps 1/rows = 0.0625 (mirrors uv geometry).
   const kd = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["A"], sample: "DEST",
         slots: { displace: { ast: rel([scalar(1), scalar(2)]) } } },
      uniforms: [], uniformBindings: [], depDims: { A: [32, 32, 1] }, size: [16, 8, 1],
   });
   assert.ok(kd.code.includes("round(1.0) * 0.12500000"), "DEST x offset steps one formation cell (1/cols)");
   assert.ok(kd.code.includes("round(2.0) * 0.062500000"), "DEST y offset steps one formation cell (1/rows)");
   console.log("ok  formation rel lookup: DEST formation-cell steps");

   // DEST + strata: dz steps one SHEET. A single sheet is one layer, so dz
   // stays in it (its centre), as on any axis with one cell.
   const kdz = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["V"], sample: "DEST",
         slots: { displace: { ast: rel([scalar(0), scalar(0), scalar(1)], "V") } } },
      uniforms: [], uniformBindings: [], depDims: { V: [8, 8, 8] }, size: [8, 8, 4],
   });
   assert.ok(kdz.code.includes("uvw.z + round(1.0) * 0.25000000"), "DEST dz steps one sheet (1/layers)");
   const kd1 = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["V"], sample: "DEST",
         slots: { displace: { ast: rel([scalar(0), scalar(0), scalar(1)], "V") } } },
      uniforms: [], uniformBindings: [], depDims: { V: [8, 8, 8] }, size: [8, 8, 1],
   });
   assert.ok(/floor\(clamp\(0\.5, 0\.0, 0\.999999\)\s*\* f32\(textureDimensions\(VTex\)\.z\)\)/.test(kd1.code), "DEST dz from a single sheet stays in its layer");
   console.log("ok  formation rel lookup: DEST strata dz + single sheet stays in its layer");

   // Default (no sample) must equal SOURCE — byte-identical, matching the
   // field prop's default.
   const kSrcExplicit = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["A"], sample: "SOURCE",
         slots: { displace: { ast: rel([scalar(1), scalar(2)]) } } },
      uniforms: [], uniformBindings: [], depDims: { A: [32, 32, 1] }, size: [16, 8, 1],
   });
   assert.equal(ks.code, kSrcExplicit.code, "formation sample default is SOURCE (byte-identical)");
   console.log("ok  formation rel lookup: SOURCE default (matches fields)");

   // sample = INTERPOLATE routes 2D rel lookups through the bilinear helper,
   // consistent with bare/abs formation lookups.
   const kb = WGSLFormationBackend.compileSurface({
      program: { uniforms: new Set(), fieldDeps: ["A"], sampleFilter: "INTERPOLATE",
         slots: { color: { ast: rel([scalar(1), scalar(0)]) } } },
      uniforms: [], uniformBindings: [], depDims: { A: [32, 32, 1] }, size: [8, 8, 1],
   });
   assert.ok(/uto_bilinear\(ATex, vec2<f32>\(\(in\.uv\.x \+ round/.test(kb.code), "INTERPOLATE rel routes through bilinear");
   console.log("ok  formation rel lookup: INTERPOLATE routing");
}

// ---------------------------------------------------------------------------
// CMP_EPS injection: eql/lrg/sml tolerance is baked from Field.eps, per
// channel, value-space in FLOAT and Q-units (round(eps·Q)) in INT.
// ---------------------------------------------------------------------------
{
   const prog = {
      set: { ast: scalar(0) },
      run: { ast: { type: "call", name: "eql",
         args: [selfBareLookup, scalar(0.5)] } },
   };

   // FLOAT default + custom per-channel, and eql routes through CMP_EPS.
   const kFloatDefault = emit(prog, { mode: "FLOAT" });
   assert.ok(
      kFloatDefault.code.includes("const CMP_EPS : vec3<f32> = vec3<f32>(0.0001, 0.0001, 0.0001);"),
      "FLOAT eps default is 1e-4 per channel"
   );
   assert.ok(kFloatDefault.code.includes("step(CMP_EPS,"), "FLOAT eql lowers through CMP_EPS");

   const kFloatCustom = emit(prog, { mode: "FLOAT", eps: [0.001, 0.001, 0.1] });
   assert.ok(
      kFloatCustom.code.includes("const CMP_EPS : vec3<f32> = vec3<f32>(0.001, 0.001, 0.1);"),
      "FLOAT eps injects per-channel values"
   );

   // INT converts value-space eps to Q-units: round(0.001 · 65536) = 66.
   const kInt = emit(prog, { mode: "INT", eps: [0.001, 0.001, 0.001] });
   assert.ok(
      kInt.code.includes("const CMP_EPS : vec3<i32> = vec3<i32>(66, 66, 66);"),
      "INT eps converts to Q-units (round(eps·Q))"
   );
   assert.ok(kInt.code.includes("abs(a - b) < CMP_EPS"), "INT eql lowers through CMP_EPS");

   console.log("ok  CMP_EPS: FLOAT value-space + INT Q-units, per channel");
}

// ---------------------------------------------------------------------------
// bound = ZERO: indices pass through raw (no wrap, no clamp) so an
// out-of-bounds textureLoad returns 0 — absorbing / zero-padded edges.
// ---------------------------------------------------------------------------
{
   const relProg = {
      set: { ast: scalar(0) },
      run: { ast: { type: "lookup", fieldName: null, mode: "rel", coords: [scalar(1), scalar(0)] } },
   };
   const w = emit(relProg, { bound: "WRAP" }).code;
   const c = emit(relProg, { bound: "CLAMP" }).code;
   const z = emit(relProg, { bound: "ZERO" }).code;

   assert.ok(w.includes("% i32(dims.x)"), "WRAP rel index uses modulo");
   assert.ok(c.includes("clamp((i32(ix) + i32(round"), "CLAMP rel index clamps to edge");
   assert.ok(!z.includes("% i32(dims.x)"), "ZERO rel index does not wrap");
   assert.ok(!z.includes("clamp((i32(ix) + i32(round"), "ZERO rel index does not clamp");
   assert.ok(z.includes("(i32(ix) + i32(round"), "ZERO rel index is the raw offset");
   // WGSL does not promise 0 from an out-of-bounds textureLoad, so ZERO
   // reads go through a guarded helper; WRAP/CLAMP kernels carry none.
   assert.ok(z.includes("_uto_load0_2i(inputTex, vec2<i32>("), "ZERO read is guarded (INT: i32 texture)");
   assert.ok(z.includes("fn _uto_load0_2i(t: texture_2d<i32>, c: vec2<i32>) -> vec4<i32>"), "ZERO helper emitted");
   const zf = emit(relProg, { bound: "ZERO", mode: "FLOAT" }).code;
   assert.ok(zf.includes("fn _uto_load0_2f(t: texture_2d<f32>, c: vec2<i32>) -> vec4<f32>"), "FLOAT: f32 helper");
   assert.ok(!w.includes("_uto_load0") && !c.includes("_uto_load0"), "WRAP/CLAMP have no guard");

   console.log("ok  bound ZERO: raw index, guarded read");
}

// ---------------------------------------------------------------------------
// One rule per axis: single-cell axes, a flat field's z, bare scalars.
// ---------------------------------------------------------------------------
// Values are proven on a GPU by tests/gpu/; these pin the
// emission so `npm test` catches a regression without one.
{
   const window = (fieldName, args, shape = "BOX") => ({
      set: { ast: scalar(0) },
      run: { ast: {
         type: "reducer", fieldName, reducerName: "SUM", shape, mode: "rel",
         args, body: id("V"), swizzle: null,
      } },
   });
   const box = [scalar(-1), scalar(1)];

   // A 1D field (w, 1): the y extent collapses to offset 0, x is untouched.
   const k1 = emit({ ...window(null, box), size: [5, 1, 1] }, { mode: "FLOAT" }).code;
   assert.ok(k1.includes("let ry0 = 0;") && k1.includes("let ry1 = 0;"), "1D BOX: y is one slice");
   assert.ok(k1.includes("let rx0 = i32(round("), "1D BOX: x keeps its extent");
   const r1 = emit({ ...window(null, [scalar(1.7)], "RAD"), size: [5, 1, 1] }, { mode: "FLOAT" }).code;
   assert.ok(r1.includes("let ri_y = 0;") && r1.includes("let ri_x = i32(rad_x);"), "1D RAD: y is one slice");

   // A 2D field: nothing collapses, byte-identical to a program without size.
   const k2 = emit({ ...window(null, box), size: [5, 4, 1] }, { mode: "FLOAT" }).code;
   assert.equal(k2, emit(window(null, box), { mode: "FLOAT" }).code, "2D BOX is unchanged");

   // Another field: SOURCE walks the source's grid, DEST the running field's.
   const over1D = (sample) => emit({
      ...window("B", box), ...DEP_B("FLOAT"), size: [5, 4, 1],
      dependencyDims: { B: [5, 1, 1] },
   }, { mode: "FLOAT", sample }).code;
   assert.ok(over1D("SOURCE").includes("let ry0 = 0;"), "2D over 1D, SOURCE: the source's y collapses");
   assert.ok(!over1D("DEST").includes("let ry0 = 0;"), "2D over 1D, DEST: the running field's y walks");

   // A volume with a single-row y: y collapses there too.
   const v = emit({ ...window(null, box), size: [4, 1, 5] }, { mode: "FLOAT", depth: 5 }).code;
   assert.ok(v.includes("let ry0 = 0;") && v.includes("let rz0 = i32(round("), "3D (4,1,5): y collapses, z walks");

   // A flat field's z is the centre of its one layer: UNIT 0.5, SIGNED 0.0.
   const cz = (coordDom) => emit({ set: { ast: scalar(0) }, run: { ast: id("C") } },
      { mode: "FLOAT", coordDom }).code.match(/let cell = vec3<f32>\(([\s\S]*?)\);/)[1].split(",").at(-1).trim();
   assert.equal(cz("UNIT"), "0.5", "2D UNIT C.z");
   assert.equal(cz("SIGNED"), "0.0", "2D SIGNED C.z");

   // Bare scalars lift to vec3 where a vec3 lands.
   const lifted = emit({ set: { ast: scalar(1) }, run: { ast: window(null, box).run.ast } }, { mode: "FLOAT" }).code;
   assert.ok(lifted.includes("clamp(vec3<f32>(1.0)"), "set = 1 lifts to vec3");
   const body = emit({ set: { ast: scalar(0) }, run: { ast: { ...window(null, box).run.ast, body: scalar(0.01) } } }, { mode: "FLOAT" }).code;
   assert.ok(body.includes("let val : vec3<f32> = vec3<f32>(0.01);"), "a scalar reducer body lifts to vec3");
   const ibody = emit({ set: { ast: scalar(0) }, run: { ast: { ...window(null, box).run.ast, body: scalar(0.5) } } }).code;
   assert.ok(/let val : vec3<i32> = vec3<i32>\(/.test(ibody), "INT: a scalar reducer body lifts to vec3<i32>");

   console.log("ok  one rule per axis: single-cell axes collapse, flat z is the layer centre, scalars lift");
}

console.log("\ntest-int-emit: all checks passed");
