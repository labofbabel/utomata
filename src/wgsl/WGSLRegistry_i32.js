/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// WGSLRegistry_i32.js
// Int-mode WGSL lowering registry for Utomata.
//
// LANGUAGE POLICY: STRICT VEC3
// ============================
// Every Utomata value is a vec3<i32>. Scalars and 2-vectors do not exist as
// types; they are surface conveniences that lift to vec3 at the leaves.
//
// VALUES ARE SIGNED FIXED-POINT
// =============================
// A value is stored as a signed integer where Q (= 65536 by default)
// represents 1.0. Values may be NEGATIVE and may exceed |Q| during
// intermediate computation. The Q constant in the preamble is overwritten
// per-kernel by buildFieldPreamble() in WGSLProfiles.js using Field.scale.
//
//   stored  0   -> 0.0
//   stored  Q   -> 1.0
//   stored -Q   -> -1.0
//
// This registry is a FAITHFUL MIRROR of WGSLRegistry_f32.js: the function
// table has the same keys with the same semantics, expressed in fixed-point.
// Domain clamping (UNIT [0,1] vs SIGNED [-1,1] vs REAL) is NOT done here — it
// is a value-side / storage concern handled by the field profile
// (persistVec3 -> _iqclamp013 / _iqclamp_signed3). This file only does math.
//
// DETERMINISM POLICY
// ==================
// The point of int mode is cross-device determinism (no driver/OS/hardware FP
// divergence breaking symmetry). Operations split three ways:
//
//   - NATIVE INTEGER (exact, fully deterministic): add, sub, mod, sign,
//     min, max, comparisons, step.
//   - FLOAT-BRIDGE, EXACT-IN-RANGE (deterministic for |value| <= ~256.0,
//     which covers the [-1,1] domain): mul, div, floor, ceil, round, fract.
//     WGSL/IEEE-754 guarantee correctly-rounded *, /, sqrt, floor, ceil,
//     round, fract, so the bridge is reproducible across compliant devices.
//   - FLOAT-BRIDGE, NOT BIT-EXACT (transcendentals; ULP error is
//     implementation-defined): pow, log, sin/cos/tan and inverses, normalize,
//     aim. API parity, not determinism, is the contract for these.
//
// Exact integer mul/div is not implementable: a*b at Q=65536 overflows i32
// past ~|2.0|, and WGSL has no 64-bit integers.
//
// CONTRACT WITH THE EMITTER (typed args)
// ======================================
// Same as float mode. Arguments arrive as {expr, isVec3} and are coerced
// via vec3i() / scalari().
//
// LANGUAGE INVARIANT
// ==================
// All local symbols introduced by the backend are vec3<i32>.


// =========================================================
// Typed-arg helpers
// =========================================================

/**
 * Coerce a typed argument {expr, isVec3} to a vec3<i32> WGSL expression.
 */
export function vec3i(arg) {
  if (arg && arg.isVec3) return arg.expr;
  const s = arg ? arg.expr : "0";
  return `vec3<i32>(${s}, ${s}, ${s})`;
}

/**
 * Coerce a typed argument {expr, isVec3} to a scalar i32 WGSL expression
 * by extracting .x from vec3 args, passing through scalars as-is.
 */
export function scalari(arg) {
  if (!arg) return "0";
  if (arg.isVec3) return `(${arg.expr}).x`;
  return arg.expr;
}

function foldVec3i(name, args, op) {
  if (!Array.isArray(args) || args.length < 1) {
    throw new Error(
      `[WGSLRegistry_i32] ${name}() expected at least 1 args, got ${args?.length ?? 0}`
    );
  }
  return args
    .map(vec3i)
    .reduce((acc, expr) => `${op}(${acc}, ${expr})`);
}

function expectArgCount(name, args, counts) {
  if (counts.includes(args.length)) return;
  throw new Error(
    `[WGSLRegistry_i32] ${name}() expected ${counts.join(" or ")} args, got ${args.length}`
  );
}

function expectMinArgCount(name, args, min) {
  if (Array.isArray(args) && args.length >= min) return;
  throw new Error(
    `[WGSLRegistry_i32] ${name}() expected at least ${min} args, got ${args?.length ?? 0}`
  );
}

function emitUnaryVec3i(name, args, emit) {
  expectArgCount(name, args, [1]);
  return emit(vec3i(args[0]));
}

function emitBinaryVec3i(name, args, emit) {
  expectArgCount(name, args, [2]);
  return emit(vec3i(args[0]), vec3i(args[1]));
}

function foldCallVec3i(name, args, fn) {
  expectMinArgCount(name, args, 1);
  return args.map(vec3i).reduce((acc, expr) => `${fn}(${acc}, ${expr})`);
}

function averageVec3i(name, args) {
  expectMinArgCount(name, args, 1);
  if (args.length === 1) return `_qavg3(${vec3i(args[0])})`;
  const sum = args.map(vec3i).reduce((acc, expr) => `_qadd3(${acc}, ${expr})`);
  return `(${sum} / vec3<i32>(${args.length}))`;
}

function colorVec3i(name, args) {
  if (args.length === 1) return vec3i(args[0]);
  if (args.length === 3) {
    return `vec3<i32>(${scalari(args[0])}, ${scalari(args[1])}, ${scalari(args[2])})`;
  }
  throw new Error(
    `[WGSLRegistry_i32] ${name}() expected 1 or 3 args, got ${args.length}`
  );
}

function rampVec3i(name, args) {
  expectMinArgCount(name, args, 3);

  const stops = args.slice(1).map(vec3i);
  const p = `clamp(${scalari(args[0])}, 0, Q)`;
  const segments = stops.length - 1;
  if (segments === 1) {
    return `_qmix3(${stops[0]}, ${stops[1]}, vec3<i32>(${p}, ${p}, ${p}))`;
  }

  const t = `(${p} * ${segments})`;
  const segment = (i) => {
    const u = `clamp((${t} - ${i} * Q), 0, Q)`;
    return `_qmix3(${stops[i]}, ${stops[i + 1]}, vec3<i32>(${u}, ${u}, ${u}))`;
  };

  let expr = segment(segments - 1);
  for (let i = segments - 2; i >= 0; i--) {
    expr = `select(${segment(i)}, ${expr}, ${t} >= ${i + 1} * Q)`;
  }
  return expr;
}


// =========================================================
// Int-mode function table
// =========================================================
//
// Mirrors WGSL_FUNCTIONS_FLOAT in WGSLRegistry_f32.js key-for-key. Every
// entry is vec3<i32>-in, vec3<i32>-out. The preamble below provides the
// _q*3 helpers backing each operation.

export const WGSL_FUNCTIONS_INT = {
  // ---- Arithmetic ------------------------------------------------
  add: (_node, a) => foldVec3i("add", a, "_qadd3"),
  sub: (_node, a) => {
    if (a.length === 1) return vec3i(a[0]);
    return emitBinaryVec3i("sub", a, (x, y) => `_qsub3(${x}, ${y})`);
  },
  mlt: (_node, a) => foldVec3i("mlt", a, "_qmul3"),
  div: (_node, a) => {
    if (a.length === 1) return vec3i(a[0]);
    return emitBinaryVec3i("div", a, (x, y) => `_qdiv3(${x}, ${y})`);
  },

  // ---- Basic math ------------------------------------------------
  pow: (_node, a) => emitBinaryVec3i("pow", a, (x, y) => `_qpow3(${x}, ${y})`),
  sqt: (_node, a) => emitUnaryVec3i("sqt", a, (x) => `_qsqrt3(${x})`),
  log: (_node, a) => emitUnaryVec3i("log", a, (x) => `_qlog3(${x})`),
  mod: (_node, a) => emitBinaryVec3i("mod", a, (x, y) => `_qmod3(${x}, ${y})`),
  frc: (_node, a) => emitUnaryVec3i("frc", a, (x) => `_qfract3(${x})`),
  dom_idx: (_node, a) => {
    expectArgCount("dom_idx", a, [2]);
    return `_q_dom_idx3(${vec3i(a[0])}, ${vec3i(a[1])})`;
  },
  dom_phs: (_node, a) => {
    expectArgCount("dom_phs", a, [2]);
    return `_q_dom_phs3(${vec3i(a[0])}, ${vec3i(a[1])})`;
  },
  wrp: (_node, a) => {
    expectArgCount("wrp", a, [2]);
    return `_q_dom_phs3(${vec3i(a[0])}, ${vec3i(a[1])})`;
  },
  dom_del: (_node, a) => {
    expectArgCount("dom_del", a, [3]);
    return `_q_dom_del3(${vec3i(a[0])}, ${vec3i(a[1])}, ${vec3i(a[2])})`;
  },
  fof: (_node, a) => {
    expectArgCount("fof", a, [2]);
    return `_q_fof3(${vec3i(a[0])}, ${vec3i(a[1])})`;
  },
  // idx / crd convert between a coordinate and whole cell steps of the grid
  // the expression runs in (its dim and coord_dom), so they are lowered by
  // the field and formation emitters, which know that grid. Reaching the
  // table means a host without one.
  idx: () => { throw new Error("idx() needs a field or formation grid; it is lowered by the expression emitter."); },
  crd: () => { throw new Error("crd() needs a field or formation grid; it is lowered by the expression emitter."); },
  // pick(i, e0, e1, …): see the FLOAT table. The index is a fixed-point
  // value, so it is converted to f32 before rounding.
  pick: (_node, a) => {
    expectMinArgCount("pick", a, 2);
    const k = `clamp(i32(round(_iq_to_f32_3(${vec3i(a[0])}).x)), 0, ${a.length - 2})`;
    let out = vec3i(a[1]);
    for (let j = 2; j < a.length; j++) out = `select(${out}, ${vec3i(a[j])}, ${k} == ${j - 1})`;
    return out;
  },
  flr: (_node, a) => emitUnaryVec3i("flr", a, (x) => `_qfloor3(${x})`),
  cil: (_node, a) => emitUnaryVec3i("cil", a, (x) => `_qceil3(${x})`),
  rnd: (_node, a) => emitUnaryVec3i("rnd", a, (x) => `_qround3(${x})`),
  abs: (_node, a) => emitUnaryVec3i("abs", a, (x) => `abs(${x})`),
  sgn: (_node, a) => emitUnaryVec3i("sgn", a, (x) => `_qsign3(${x})`),

  sum: (_node, a) => {
    expectArgCount("sum", a, [1]);
    return `_qsum3(${vec3i(a[0])})`;
  },
  avg: (_node, a) => {
    return averageVec3i("avg", a);
  },
  min: (_node, a) => {
    expectMinArgCount("min", a, 1);
    if (a.length === 1) return `_qmin_reduce3(${vec3i(a[0])})`;
    return foldCallVec3i("min", a, "min");
  },
  max: (_node, a) => {
    expectMinArgCount("max", a, 1);
    if (a.length === 1) return `_qmax_reduce3(${vec3i(a[0])})`;
    return foldCallVec3i("max", a, "max");
  },

  clp: (_node, a) => {
    if (a.length === 2) {
      return `clamp(${vec3i(a[0])}, vec3<i32>(0, 0, 0), ${vec3i(a[1])})`;
    }
    if (a.length === 3) {
      return `clamp(${vec3i(a[0])}, ${vec3i(a[1])}, ${vec3i(a[2])})`;
    }
    throw new Error(
      `[WGSLRegistry_i32] clp() expected 2 or 3 args, got ${a.length}`
    );
  },

  mix: (_node, a) => {
    expectArgCount("mix", a, [3]);
    return `_qmix3(${vec3i(a[0])}, ${vec3i(a[1])}, ${vec3i(a[2])})`;
  },
  rmp: (_node, a) => rampVec3i("rmp", a),
  stp: (_node, a) => emitBinaryVec3i("stp", a, (edge, x) => `_qstep3(${edge}, ${x})`),

  // ---- Trig (radians) --------------------------------------------
  sin: (_node, a) => emitUnaryVec3i("sin", a, (x) => `_qsin3(${x})`),
  cos: (_node, a) => emitUnaryVec3i("cos", a, (x) => `_qcos3(${x})`),
  tan: (_node, a) => emitUnaryVec3i("tan", a, (x) => `_qtan3(${x})`),
  asn: (_node, a) => emitUnaryVec3i("asn", a, (x) => `_qasin3(${x})`),
  acs: (_node, a) => emitUnaryVec3i("acs", a, (x) => `_qacos3(${x})`),
  atn: (_node, a) => {
    if (a.length === 1) return `_qatan3(${vec3i(a[0])})`;
    if (a.length === 2) return `_qatan2_3(${vec3i(a[0])}, ${vec3i(a[1])})`;
    throw new Error(`atn expects 1 or 2 arguments, got ${a.length}`);
  },

  // ---- Normalized 0..1 domain trig -------------------------------
  // One full cycle on [0,1].
  sin01: (_node, a) => emitUnaryVec3i("sin01", a, (x) => `_qsin013(${x})`),
  cos01: (_node, a) => emitUnaryVec3i("cos01", a, (x) => `_qcos013(${x})`),
  tan01: (_node, a) => emitUnaryVec3i("tan01", a, (x) => `_qtan013(${x})`),

  asn01: (_node, a) => emitUnaryVec3i("asn01", a, (x) => `_qasin013(${x})`),
  acs01: (_node, a) => emitUnaryVec3i("acs01", a, (x) => `_qacos013(${x})`),
  atn01: (_node, a) => emitUnaryVec3i("atn01", a, (x) => `_qatan013(${x})`),

  // ---- Comparisons ------------------------------------------------
  // Return vec3<i32> booleans: false -> 0, true -> Q.
  //
  // NOTE (deliberate divergence from float mode): float comparisons use a
  // 0.0001 epsilon to absorb FP rounding error. Fixed-point values are
  // exact, so int comparisons are EXACT (no epsilon) -- this is faithful to
  // the intent (deterministic discrete compare) rather than to the float
  // error-workaround. eql therefore matches only on identical fixed-point
  // values.
  eql: (_node, a) => emitBinaryVec3i("eql", a, (x, y) => `_qeq3(${x}, ${y})`),
  lrg: (_node, a) => emitBinaryVec3i("lrg", a, (x, y) => `_qgt3(${x}, ${y})`),
  sml: (_node, a) => emitBinaryVec3i("sml", a, (x, y) => `_qlt3(${x}, ${y})`),

  // ---- Vector ops -------------------------------------------------
  //
  //   vec(a)        -> a (already vec3)
  //   vec(a, b)     -> vec3<i32>(a.x, b.x, 0)
  //   vec(a, b, c)  -> vec3<i32>(a.x, b.x, c.x)
  vec: (_node, a) => {
    if (a.length === 1) {
      return vec3i(a[0]);
    }
    if (a.length === 2) {
      return `vec3<i32>(${scalari(a[0])}, ${scalari(a[1])}, 0)`;
    }
    if (a.length === 3) {
      return `vec3<i32>(${scalari(a[0])}, ${scalari(a[1])}, ${scalari(a[2])})`;
    }
    throw new Error(
      `[WGSLRegistry_i32] vec() expected 1, 2, or 3 args, got ${a.length}`
    );
  },

  // dot and dst are scalar in standard math. Under strict vec3 they
  // splat their result back to a vec3 (matching float mode).
  dot: (_node, a) => emitBinaryVec3i("dot", a, (x, y) => `vec3<i32>(_qdot3(${x}, ${y}))`),
  dst: (_node, a) => emitBinaryVec3i("dst", a, (x, y) => `vec3<i32>(_qdistance3(${x}, ${y}))`),

  len: (_node, a) => emitUnaryVec3i("len", a, (x) => `vec3<i32>(_qlength3(${x}))`),

  nrm: (_node, a) => emitUnaryVec3i("nrm", a, (x) => `_qnormalize3(${x})`),

  x: (_node, a) => emitUnaryVec3i("x", a, (v) => `(${v}).xxx`),
  y: (_node, a) => emitUnaryVec3i("y", a, (v) => `(${v}).yyy`),
  z: (_node, a) => emitUnaryVec3i("z", a, (v) => `(${v}).zzz`),

  //   convert a direction vector into an Euler rotation vec3 in radians,
  // using Utomata's current cone/instance convention.
  aim: (_node, a) => emitUnaryVec3i("aim", a, (x) => `_q_aim_from_dir(${x})`),

  // ---- Random -----------------------------------------------------
  // Native integer hash path. Returns vec3<i32> in [0, Q), mirroring the
  // float rand's [0, 1).
  rand: (node, a) => {
    if (a.length === 1) {
      return `_qrand_core(${vec3i(a[0])}, ix, iy, iz)`;
    }
    if (a.length === 3) {
      return `_qrand_core(vec3<i32>(${scalari(a[0])}, ${scalari(a[1])}, ${scalari(a[2])}), ix, iy, iz)`;
    }
    console.warn(
      `[WGSLRegistry_i32] rand() called with ${a.length} args ` +
      `(expected 1 or 3) in`,
      node
    );
    return `_qrand_core(${a[0] ? vec3i(a[0]) : "vec3<i32>(0, 0, 0)"}, ix, iy, iz)`;
  },

  // Signed random: qrand [0,Q) remapped to [-Q,Q) (i.e. [-1,1) in Q).
  srand: (node, a) => {
    if (a.length === 1) {
      return `(_qrand_core(${vec3i(a[0])}, ix, iy, iz) * 2 - vec3<i32>(Q))`;
    }
    if (a.length === 3) {
      return `(_qrand_core(vec3<i32>(${scalari(a[0])}, ${scalari(a[1])}, ${scalari(a[2])}), ix, iy, iz) * 2 - vec3<i32>(Q))`;
    }
    console.warn(
      `[WGSLRegistry_i32] srand() called with ${a.length} args ` +
      `(expected 1 or 3) in`,
      node
    );
    return `(_qrand_core(${a[0] ? vec3i(a[0]) : "vec3<i32>(0, 0, 0)"}, ix, iy, iz) * 2 - vec3<i32>(Q))`;
  },

  // Colour conversions: compute in f32 and round-trip through Q
  // (API parity with float mode; see header note).
  hsl: (_node, a) => `_f32_to_iq3(_rgb_to_hsl(_iq_to_f32_3(${colorVec3i("hsl", a)})))`,
  rgb: (_node, a) => `_f32_to_iq3(_hsl_to_rgb(_iq_to_f32_3(${colorVec3i("rgb", a)})))`,
};


// =========================================================
// Int-mode preamble
// =========================================================
//
// Signed fixed-point WGSL helpers backing the int function table.
//
// Storage convention:
//   - Native field texture is rgba32sint (signed -> negatives are stored
//     directly; no offset encoding).
//   - The field profile's persistVec3 clamps to the field's state domain at
//     the textureStore boundary (UNIT -> [0,Q], SIGNED -> [-Q,Q]).
//   - Stored representation: 0 = 0.0, Q = 1.0, -Q = -1.0.
//
// Expression domain:
//   - Kernel calculations use signed fixed-point i32.
//   - Q = 1.0. Values may be negative or exceed |Q| during intermediate
//     computation. Clamping happens only at explicit clp() or at the
//     storage write boundary.
//
// Q is injected per-kernel: the value below is overwritten with
// Field.scale by buildFieldPreamble() in WGSLProfiles.js.

export const WGSL_PREAMBLE_INT = /* wgsl */ `

const PI  : f32 = 3.14159265359;
const TAU : f32 = 6.28318530718;
const TWO_PI : f32 = 6.28318530718;
const HALF_PI : f32 = 1.57079632679;

const Q  : i32 = 65536;
const QU : u32 = 65536u;

// Per-channel comparison tolerance for eql/lrg/sml, in Q-units. Default is
// round(1e-4 · Q); field kernels overwrite it from Field.eps via
// buildFieldPreamble() (round(eps·Q)).
const CMP_EPS : vec3<i32> = vec3<i32>(7, 7, 7);

// =========================================================
// Fixed-point <-> float conversion
// =========================================================

fn _f32_to_iq(x:f32)->i32{
  return i32(round(x * f32(Q)));
}

fn _f32_to_iq3(v:vec3<f32>)->vec3<i32>{
  return vec3<i32>(
    _f32_to_iq(v.x),
    _f32_to_iq(v.y),
    _f32_to_iq(v.z)
  );
}

fn _iq_to_f32(x:i32)->f32{
  return f32(x) / f32(Q);
}

fn _iq_to_f32_3(v:vec3<i32>)->vec3<f32>{
  return vec3<f32>(
    _iq_to_f32(v.x),
    _iq_to_f32(v.y),
    _iq_to_f32(v.z)
  );
}

// =========================================================
// State-domain storage clamps (used by the field profile)
// =========================================================

fn _iqclamp013(a:vec3<i32>)->vec3<i32>{
  return clamp(a, vec3<i32>(0, 0, 0), vec3<i32>(Q, Q, Q));
}

fn _iqclamp_signed3(a:vec3<i32>)->vec3<i32>{
  return clamp(a, vec3<i32>(-Q, -Q, -Q), vec3<i32>(Q, Q, Q));
}

// =========================================================
// Float-domain helpers (shared by bridge math)
// =========================================================

fn _safe_atan2(y:f32, x:f32)->f32{
  let eps = 0.000001;
  return atan2(y, select(x, eps, abs(x) < eps && abs(y) < eps));
}

fn _aim_from_dir_f(v:vec3<f32>)->vec3<f32>{
  let eps = 0.000001;
  let h = max(length(vec2<f32>(v.x, v.z)), eps);

  // +HALF_PI bakes in Utomata's +Y-forward primitive convention (see the float
  // registry note). aim() needs no manual (HALF_PI,0,0) add.
  let pitch = -_safe_atan2(v.y, h) + HALF_PI;
  let yaw   =  _safe_atan2(v.x, v.z);

  return vec3<f32>(pitch, yaw, 0.0);
}

// =========================================================
// Scalar native integer arithmetic (exact, deterministic)
// =========================================================

fn _qadd(a:i32, b:i32)->i32{
  return a + b;
}

fn _qsub(a:i32, b:i32)->i32{
  return a - b;
}

fn _qmod(a:i32, b:i32)->i32{
  // Mirror float a % b (remainder takes the sign of the dividend). Guarded
  // against b == 0 to avoid undefined behaviour; float mode leaves it to the
  // hardware, but a guard here is harmless and keeps int kernels well-defined.
  let bb = select(1, b, b != 0);
  return a % bb;
}

fn _qsign(a:i32)->i32{
  return select(
    select(0, Q, a > 0),
    -Q,
    a < 0
  );
}

fn _qstep(edge:i32, x:i32)->i32{
  return select(0, Q, x >= edge);
}

// =========================================================
// Scalar float-bridge arithmetic (exact-in-range, deterministic)
// =========================================================

fn _qmul(a:i32, b:i32)->i32{
  return _f32_to_iq(_iq_to_f32(a) * _iq_to_f32(b));
}

fn _qdiv(a:i32, b:i32)->i32{
  let denom = select(
    1.0 / f32(Q),
    _iq_to_f32(b),
    abs(b) > 0
  );
  return _f32_to_iq(_iq_to_f32(a) / denom);
}

fn _qfract(a:i32)->i32{
  // Mirror float fract(x) = x - floor(x), in [0,1) even for negatives.
  return _f32_to_iq(fract(_iq_to_f32(a)));
}

fn _qfloor(a:i32)->i32{
  return _f32_to_iq(floor(_iq_to_f32(a)));
}

fn _qceil(a:i32)->i32{
  return _f32_to_iq(ceil(_iq_to_f32(a)));
}

fn _qround(a:i32)->i32{
  return _f32_to_iq(round(_iq_to_f32(a)));
}

fn _qmix(a:i32, b:i32, t:i32)->i32{
  // Mirror float mix(a, b, t) = a + (b - a) * t.
  return _qadd(a, _qmul(_qsub(b, a), t));
}

// =========================================================
// Scalar float-bridge math (NOT bit-exact; API parity)
// =========================================================

fn _qpow(a:i32, b:i32)->i32{
  return _f32_to_iq(pow(_iq_to_f32(a), _iq_to_f32(b)));
}

fn _qsqrt(a:i32)->i32{
  return _f32_to_iq(sqrt(max(_iq_to_f32(a), 0.0)));
}

fn _qlog(a:i32)->i32{
  return _f32_to_iq(log(max(_iq_to_f32(a), 1.0 / f32(Q))));
}

fn _qsin(a:i32)->i32{
  return _f32_to_iq(sin(_iq_to_f32(a)));
}

fn _qcos(a:i32)->i32{
  return _f32_to_iq(cos(_iq_to_f32(a)));
}

fn _qtan(a:i32)->i32{
  return _f32_to_iq(tan(_iq_to_f32(a)));
}

fn _qasin(a:i32)->i32{
  return _f32_to_iq(asin(clamp(_iq_to_f32(a), -1.0, 1.0)));
}

fn _qacos(a:i32)->i32{
  return _f32_to_iq(acos(clamp(_iq_to_f32(a), -1.0, 1.0)));
}

fn _qatan(a:i32)->i32{
  return _f32_to_iq(atan(_iq_to_f32(a)));
}

fn _qatan2(y:i32, x:i32)->i32{
  return _f32_to_iq(_safe_atan2(_iq_to_f32(y), _iq_to_f32(x)));
}

fn _qsin01(a:i32)->i32{
  return _f32_to_iq(sin(_iq_to_f32(a) * TAU));
}

fn _qcos01(a:i32)->i32{
  return _f32_to_iq(cos(_iq_to_f32(a) * TAU));
}

fn _qtan01(a:i32)->i32{
  return _f32_to_iq(tan(_iq_to_f32(a) * TAU));
}

fn _qasin01(a:i32)->i32{
  return _f32_to_iq(asin(clamp(_iq_to_f32(a), -1.0, 1.0)) / TAU);
}

fn _qacos01(a:i32)->i32{
  return _f32_to_iq(acos(clamp(_iq_to_f32(a), -1.0, 1.0)) / TAU);
}

fn _qatan01(a:i32)->i32{
  return _f32_to_iq(atan(_iq_to_f32(a)) / TAU);
}

// =========================================================
// Vector native integer arithmetic
// =========================================================

fn _qadd3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qadd(a.x,b.x), _qadd(a.y,b.y), _qadd(a.z,b.z));
}

fn _qsub3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qsub(a.x,b.x), _qsub(a.y,b.y), _qsub(a.z,b.z));
}

fn _qmod3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qmod(a.x,b.x), _qmod(a.y,b.y), _qmod(a.z,b.z));
}

fn _qsign3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qsign(a.x), _qsign(a.y), _qsign(a.z));
}

fn _qstep3(edge:vec3<i32>, x:vec3<i32>)->vec3<i32>{
  return vec3<i32>(
    _qstep(edge.x,x.x),
    _qstep(edge.y,x.y),
    _qstep(edge.z,x.z)
  );
}

// Per-channel comparisons with CMP_EPS tolerance (Q-units), mirroring the
// float registry: eql = |a-b| < eps; lrg = a >= b+eps; sml = b >= a+eps.
fn _qeq3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return select(vec3<i32>(0), vec3<i32>(Q), abs(a - b) < CMP_EPS);
}

fn _qgt3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return select(vec3<i32>(0), vec3<i32>(Q), a >= b + CMP_EPS);
}

fn _qlt3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return select(vec3<i32>(0), vec3<i32>(Q), b >= a + CMP_EPS);
}

fn _qsum3(v:vec3<i32>)->vec3<i32>{
  let s = _qadd(_qadd(v.x, v.y), v.z);
  return vec3<i32>(s, s, s);
}

fn _qavg3(v:vec3<i32>)->vec3<i32>{
  let s = _qadd(_qadd(v.x, v.y), v.z) / 3;
  return vec3<i32>(s, s, s);
}

fn _qmin_reduce3(v:vec3<i32>)->vec3<i32>{
  let s = min(min(v.x, v.y), v.z);
  return vec3<i32>(s, s, s);
}

fn _qmax_reduce3(v:vec3<i32>)->vec3<i32>{
  let s = max(max(v.x, v.y), v.z);
  return vec3<i32>(s, s, s);
}

// =========================================================
// Vector float-bridge arithmetic
// =========================================================

fn _qmul3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qmul(a.x,b.x), _qmul(a.y,b.y), _qmul(a.z,b.z));
}

fn _qdiv3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qdiv(a.x,b.x), _qdiv(a.y,b.y), _qdiv(a.z,b.z));
}

// =========================================================
// 64-bit sums (SUM and AVG reducers)
// =========================================================

// What adding val does to the high word, given the new low word.
fn _qcarry3(low:vec3<i32>, val:vec3<i32>)->vec3<i32>{
  let carry = bitcast<vec3<u32>>(low) < bitcast<vec3<u32>>(val);
  return (val >> vec3<u32>(31u)) + select(vec3<i32>(0), vec3<i32>(1), carry);
}

// The sum as one i32, stopping at the end of the range.
fn _qwide_sum(hi:i32, lo:i32)->i32{
  let limit = select(2147483647, -2147483647, hi < 0);
  return select(limit, lo, hi == (lo >> 31u));
}

fn _qwide_sum3(hi:vec3<i32>, lo:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qwide_sum(hi.x, lo.x), _qwide_sum(hi.y, lo.y), _qwide_sum(hi.z, lo.z));
}

fn _qwide_avg(hi:i32, lo:i32, count:i32)->i32{
  // The common case: the sum fits one i32, and so does count * Q.
  if (hi == (lo >> 31u) && count <= 2147483647 / Q) {
    return _qdiv(lo, count * Q);
  }

  // Long division of the magnitude, rounded to nearest.
  let negative = hi < 0;
  var h = bitcast<u32>(hi);
  var l = bitcast<u32>(lo);
  if (negative) {
    l = ~l + 1u;
    h = ~h + select(0u, 1u, l == 0u);
  }
  let n = u32(count);
  var rem = h % n;
  var quot = 0u;
  for (var i = 0u; i < 32u; i = i + 1u) {
    rem = (rem << 1u) | (l >> 31u);
    l = l << 1u;
    quot = quot << 1u;
    if (rem >= n) {
      rem = rem - n;
      quot = quot | 1u;
    }
  }
  if (rem >= n - rem) { quot = quot + 1u; }
  let q = i32(min(quot, 2147483647u));
  return select(q, -q, negative);
}

fn _qwide_avg3(hi:vec3<i32>, lo:vec3<i32>, count:i32)->vec3<i32>{
  return vec3<i32>(_qwide_avg(hi.x, lo.x, count), _qwide_avg(hi.y, lo.y, count), _qwide_avg(hi.z, lo.z, count));
}

fn _qfract3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qfract(a.x), _qfract(a.y), _qfract(a.z));
}

fn _qfloor3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qfloor(a.x), _qfloor(a.y), _qfloor(a.z));
}

fn _qceil3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qceil(a.x), _qceil(a.y), _qceil(a.z));
}

fn _qround3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qround(a.x), _qround(a.y), _qround(a.z));
}

fn _q_dom_idx3(p:vec3<i32>, span:vec3<i32>)->vec3<i32>{
  return _qfloor3(_qdiv3(p, span));
}

fn _q_dom_phs3(p:vec3<i32>, span:vec3<i32>)->vec3<i32>{
  return _qsub3(p, _qmul3(_q_dom_idx3(p, span), span));
}

fn _q_dom_del3(a:vec3<i32>, b:vec3<i32>, span:vec3<i32>)->vec3<i32>{
  let half = _qdiv3(span, vec3<i32>(2 * Q));
  return _qsub3(_q_dom_phs3(_qadd3(_qsub3(b, a), half), span), half);
}

fn _q_fof3(d:vec3<i32>, r:vec3<i32>)->vec3<i32>{
  let safe_r = max(r, vec3<i32>(1));
  let w = clamp(_qdiv3(_qsub3(r, d), safe_r), vec3<i32>(0), vec3<i32>(Q));
  return select(vec3<i32>(0), w, r > vec3<i32>(0));
}

fn _qmix3(a:vec3<i32>, b:vec3<i32>, t:vec3<i32>)->vec3<i32>{
  return vec3<i32>(
    _qmix(a.x,b.x,t.x),
    _qmix(a.y,b.y,t.y),
    _qmix(a.z,b.z,t.z)
  );
}

// =========================================================
// Vector float-bridge math (NOT bit-exact)
// =========================================================

fn _qpow3(a:vec3<i32>, b:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qpow(a.x,b.x), _qpow(a.y,b.y), _qpow(a.z,b.z));
}

fn _qsqrt3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qsqrt(a.x), _qsqrt(a.y), _qsqrt(a.z));
}

fn _qlog3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qlog(a.x), _qlog(a.y), _qlog(a.z));
}

fn _qsin3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qsin(a.x), _qsin(a.y), _qsin(a.z));
}

fn _qcos3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qcos(a.x), _qcos(a.y), _qcos(a.z));
}

fn _qtan3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qtan(a.x), _qtan(a.y), _qtan(a.z));
}

fn _qasin3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qasin(a.x), _qasin(a.y), _qasin(a.z));
}

fn _qacos3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qacos(a.x), _qacos(a.y), _qacos(a.z));
}

fn _qatan3(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qatan(a.x), _qatan(a.y), _qatan(a.z));
}

fn _qatan2_3(y:vec3<i32>, x:vec3<i32>)->vec3<i32>{
  return vec3<i32>(
    _qatan2(y.x, x.x),
    _qatan2(y.y, x.y),
    _qatan2(y.z, x.z)
  );
}

fn _qsin013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qsin01(a.x), _qsin01(a.y), _qsin01(a.z));
}

fn _qcos013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qcos01(a.x), _qcos01(a.y), _qcos01(a.z));
}

fn _qtan013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qtan01(a.x), _qtan01(a.y), _qtan01(a.z));
}

fn _qasin013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qasin01(a.x), _qasin01(a.y), _qasin01(a.z));
}

fn _qacos013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qacos01(a.x), _qacos01(a.y), _qacos01(a.z));
}

fn _qatan013(a:vec3<i32>)->vec3<i32>{
  return vec3<i32>(_qatan01(a.x), _qatan01(a.y), _qatan01(a.z));
}

// =========================================================
// Geometric helpers
// =========================================================

fn _qdot3(a:vec3<i32>, b:vec3<i32>)->i32{
  return _qadd(_qadd(_qmul(a.x, b.x), _qmul(a.y, b.y)), _qmul(a.z, b.z));
}

fn _qlength3(v:vec3<i32>)->i32{
  return _qsqrt(_qdot3(v, v));
}

fn _qdistance3(a:vec3<i32>, b:vec3<i32>)->i32{
  return _qlength3(_qsub3(a, b));
}

fn _qnormalize3(a:vec3<i32>)->vec3<i32>{
  return _f32_to_iq3(normalize(_iq_to_f32_3(a)));
}

fn _q_aim_from_dir(v:vec3<i32>)->vec3<i32>{
  return _f32_to_iq3(_aim_from_dir_f(_iq_to_f32_3(v)));
}

// =========================================================
// Hash + random
// =========================================================

// Project RNG salt. Set from sim.seed at the top of main(); default [0,0,0]
// is an identity salt. The runtime replicates the scalar project seed across
// xyz so rand(1) remains greyscale. See WGSLRegistry_f32 for the rationale.
var<private> _uto_seed_salt : vec3<u32> = vec3<u32>(0u, 0u, 0u);

fn _hash_u32(x:u32)->u32{
  var v=x;
  v^=v>>17u; v*=0xed5ad4bbu; v^=v>>11u;
  v*=0xac4c1b51u; v^=v>>15u; v*=0x31848babu; v^=v>>14u;
  return v;
}

fn _q_seed_u32(s:i32)->u32{
  let a = abs(s);
  return select(u32(a), 1u, a == 0);
}

fn _qrand1(seed:u32, ix:u32, iy:u32, iz:u32)->i32{
  let idx = (ix * 374761393u) ^ (iy * 668265263u) ^ (iz * 2654435761u) ^ (seed * 362437u);
  let h = _hash_u32(idx);
  // [0, Q), mirroring the float rand's [0, 1).
  return i32(h % QU);
}

fn _qrand_core(seed:vec3<i32>, ix:u32, iy:u32, iz:u32)->vec3<i32>{
  // Project seed XORed in as a global salt; default [0,0,0] no-op.
  let sx = _q_seed_u32(seed.x) ^ _uto_seed_salt.x;
  let sy = _q_seed_u32(seed.y) ^ _uto_seed_salt.y;
  let sz = _q_seed_u32(seed.z) ^ _uto_seed_salt.z;

  return vec3<i32>(
    _qrand1(sx, ix, iy, iz),
    _qrand1(sy, ix, iy, iz),
    _qrand1(sz, ix, iy, iz)
  );
}

// =========================================================
// FLOAT-TABLE SUPPORT FOR COORD ROLE
// =========================================================
// Coordinate expressions are f32 in BOTH modes: the emitter lowers COORD-role calls through
// the FLOAT function table even inside an INT kernel. That table references
// these float-preamble helpers, so the INT preamble must carry f32-parity
// copies (kept verbatim from WGSLRegistry_f32.js; _safe_atan2 and _hash_u32
// already exist above and are shared).

fn _vec_sum3(v: vec3<f32>) -> vec3<f32> {
  let s = v.x + v.y + v.z;
  return vec3<f32>(s);
}

fn _vec_avg3(v: vec3<f32>) -> vec3<f32> {
  let s = (v.x + v.y + v.z) / 3.0;
  return vec3<f32>(s);
}

fn _vec_min3(v: vec3<f32>) -> vec3<f32> {
  let s = min(min(v.x, v.y), v.z);
  return vec3<f32>(s);
}

fn _vec_max3(v: vec3<f32>) -> vec3<f32> {
  let s = max(max(v.x, v.y), v.z);
  return vec3<f32>(s);
}

fn _safe_atan2v(y: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
  let eps = vec3<f32>(0.000001);
  let useEps = (abs(x) < eps) & (abs(y) < eps);
  return atan2(y, select(x, eps, useEps));
}

fn _aim_from_dir(v: vec3<f32>) -> vec3<f32> {
  return _aim_from_dir_f(v);
}

// ---- Colour space: RGB <-> HSL (channels in [0,1]; hue is a 0..1 turn) ----
fn _rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
  let mx = max(max(c.r, c.g), c.b);
  let mn = min(min(c.r, c.g), c.b);
  let d  = mx - mn;
  let l  = (mx + mn) * 0.5;
  var h  = 0.0;
  var s  = 0.0;
  if (d > 0.000001) {
    s = d / (1.0 - abs(2.0 * l - 1.0));
    if (mx == c.r) {
      h = (c.g - c.b) / d;
      if (c.g < c.b) { h = h + 6.0; }
    } else if (mx == c.g) {
      h = (c.b - c.r) / d + 2.0;
    } else {
      h = (c.r - c.g) / d + 4.0;
    }
    h = h / 6.0;
  }
  return vec3<f32>(h, s, l);
}

fn _hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
  let t = fract(t_in);
  if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
  if (t < 0.5)       { return q; }
  if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
  return p;
}

fn _hsl_to_rgb(c: vec3<f32>) -> vec3<f32> {
  let h = c.x;
  let s = c.y;
  let l = c.z;
  if (s <= 0.000001) { return vec3<f32>(l, l, l); }
  let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
  let p = 2.0 * l - q;
  return vec3<f32>(
    _hue_to_rgb(p, q, h + 1.0 / 3.0),
    _hue_to_rgb(p, q, h),
    _hue_to_rgb(p, q, h - 1.0 / 3.0)
  );
}

fn _seed_u32(s:f32)->u32{
  let q=u32(abs(s)*4093.0);
  return select(q,1u,q==0u);
}

fn _rand1(seed:u32,ix:u32,iy:u32,iz:u32)->f32{
  let idx=(ix*374761393u)^(iy*668265263u)^(iz*2654435761u)^(seed*362437u);
  let h=_hash_u32(idx);
  return f32(h)/4294967295.0;
}

fn _rand_core(seed:vec3<f32>,ix:u32,iy:u32,iz:u32)->vec3<f32>{
  let sx=_seed_u32(seed.x)^_uto_seed_salt.x;
  let sy=_seed_u32(seed.y)^_uto_seed_salt.y;
  let sz=_seed_u32(seed.z)^_uto_seed_salt.z;
  return vec3<f32>(
    _rand1(sx,ix,iy,iz),
    _rand1(sy,ix,iy,iz),
    _rand1(sz,ix,iy,iz)
  );
}
`;
