/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import { liftWGSL } from "../lang/lift.js";

// WGSLRegistry_f32.js
// Float-mode WGSL lowering registry for Utomata.
//
// LANGUAGE POLICY: STRICT VEC3
// ============================
// Every Utomata value is a vec3<f32>. Scalars and 2-vectors do not exist as
// types; they are surface conveniences that lift to vec3 at the leaves:
//
//   1.0           -> vec3<f32>(1.0, 1.0, 1.0)
//   -0.24         -> vec3<f32>(-0.24, -0.24, -0.24)
//   vec(1.)       -> vec3<f32>(1.0, 1.0, 1.0)
//   vec(1,2)      -> vec3<f32>(1.0, 2.0, 0.0)        // 2-arg vec is explicit
//   foo.x         -> foo.xxx
//   foo.xy        -> foo.xyy                          // replicate last
//   foo.xyz       -> foo.xyz
//
// Consequences:
// - Every entry in the function table is vec3-in, vec3-out.
// - Operators that are mathematically scalar (dot, dst) splat their result
//   to vec3 with equal components. The language has no scalar type.
// - 2D field lookups remain a backend concern (the lookup mechanism ignores
//   z for 2D fields), independent of the swizzle replication rule.
//
// CONTRACT WITH THE EMITTER (typed args)
// ======================================
// The emitter passes arguments to each function-table entry as typed
// objects of the form:
//
//   { expr: "<wgsl-string>", isVec3: <boolean> }
//
// `isVec3` tells the registry whether `expr` is already a vec3-shaped
// WGSL expression. The registry uses vec3f() / scalarf() to coerce.
//
// LANGUAGE INVARIANT (assumed by the emitter)
// ===========================================
// All local symbols introduced by the backend are vec3<f32>. The Utomata
// language has no user-defined variable system; every built-in identifier
// (cell, field, N, NC, P, D, R, etc.) is a vec3, and every user-defined
// uniform is a vec3.


// =========================================================
// Typed-arg helpers
// =========================================================

/**
 * Coerce a typed argument {expr, isVec3} to a vec3<f32> WGSL expression.
 */
export function vec3f(arg) {
  if (arg && arg.isVec3) return arg.expr;
  const s = arg ? arg.expr : "0.0";
  return `vec3<f32>(${s}, ${s}, ${s})`;
}

/**
 * Coerce a typed argument {expr, isVec3} to a scalar f32 WGSL expression
 * by extracting .x from vec3 args, passing through scalars as-is.
 */
export function scalarf(arg) {
  if (!arg) return "0.0";
  if (arg.isVec3) return `(${arg.expr}).x`;
  return arg.expr;
}

function foldVec3f(name, args, op) {
  if (!Array.isArray(args) || args.length < 1) {
    throw new Error(
      `[WGSLRegistry_f32] ${name}() expected at least 1 args, got ${args?.length ?? 0}`
    );
  }
  return args.map(vec3f).reduce((acc, expr) => `(${acc} ${op} ${expr})`);
}

function expectArgCount(name, args, counts) {
  if (counts.includes(args.length)) return;
  throw new Error(
    `[WGSLRegistry_f32] ${name}() expected ${counts.join(" or ")} args, got ${args.length}`
  );
}

function expectMinArgCount(name, args, min) {
  if (Array.isArray(args) && args.length >= min) return;
  throw new Error(
    `[WGSLRegistry_f32] ${name}() expected at least ${min} args, got ${args?.length ?? 0}`
  );
}

function emitUnaryVec3f(name, args, emit) {
  expectArgCount(name, args, [1]);
  return emit(vec3f(args[0]));
}

function emitBinaryVec3f(name, args, emit) {
  expectArgCount(name, args, [2]);
  return emit(vec3f(args[0]), vec3f(args[1]));
}

function foldCallVec3f(name, args, fn) {
  expectMinArgCount(name, args, 1);
  return args.map(vec3f).reduce((acc, expr) => `${fn}(${acc}, ${expr})`);
}

function averageVec3f(name, args) {
  expectMinArgCount(name, args, 1);
  if (args.length === 1) return `_vec_avg3(${vec3f(args[0])})`;
  const sum = args.map(vec3f).reduce((acc, expr) => `(${acc} + ${expr})`);
  return `(${sum} / vec3<f32>(${args.length}.0))`;
}

function colorVec3f(name, args) {
  if (args.length === 1) return vec3f(args[0]);
  if (args.length === 3) {
    return `vec3<f32>(${scalarf(args[0])}, ${scalarf(args[1])}, ${scalarf(args[2])})`;
  }
  throw new Error(
    `[WGSLRegistry_f32] ${name}() expected 1 or 3 args, got ${args.length}`
  );
}

function rampVec3f(name, args) {
  expectMinArgCount(name, args, 3);

  const stops = args.slice(1).map(vec3f);
  const p = `clamp(${scalarf(args[0])}, 0.0, 1.0)`;
  const segments = stops.length - 1;
  if (segments === 1) {
    return `mix(${stops[0]}, ${stops[1]}, vec3<f32>(${p}))`;
  }

  const t = `(${p} * ${segments}.0)`;
  const segment = (i) => {
    const u = `clamp((${t} - ${i}.0), 0.0, 1.0)`;
    return `mix(${stops[i]}, ${stops[i + 1]}, vec3<f32>(${u}))`;
  };

  let expr = segment(segments - 1);
  for (let i = segments - 2; i >= 0; i--) {
    expr = `select(${segment(i)}, ${expr}, ${t} >= ${i + 1}.0)`;
  }
  return expr;
}


// =========================================================
// Float-mode function table
// =========================================================

export const WGSL_FUNCTIONS_FLOAT = {
  // ---- Arithmetic ------------------------------------------------
  add: (_node, a) => foldVec3f("add", a, "+"),
  sub: (_node, a) => {
    if (a.length === 1) return vec3f(a[0]);
    return emitBinaryVec3f("sub", a, (x, y) => `(${x} - ${y})`);
  },
  mlt: (_node, a) => foldVec3f("mlt", a, "*"),
  div: (_node, a) => {
    if (a.length === 1) return vec3f(a[0]);
    return emitBinaryVec3f("div", a, (x, y) => `(${x} / ${y})`);
  },

  // ---- Basic math ------------------------------------------------
  pow: (_node, a) => emitBinaryVec3f("pow", a, (x, y) => `pow(${x}, ${y})`),
  sqt: (_node, a) => emitUnaryVec3f("sqt", a, (x) => `sqrt(${x})`),
  log: (_node, a) => emitUnaryVec3f("log", a, (x) => `log(${x})`),
  mod: (_node, a) => emitBinaryVec3f("mod", a, (x, y) => `_uto_mod3(${x}, ${y})`),
  frc: (_node, a) => emitUnaryVec3f("frc", a, (x) => `fract(${x})`),
  dom_idx: (_node, a) => {
    expectArgCount("dom_idx", a, [2]);
    return `_uto_dom_idx3(${vec3f(a[0])}, ${vec3f(a[1])})`;
  },
  dom_phs: (_node, a) => {
    expectArgCount("dom_phs", a, [2]);
    return `_uto_dom_phs3(${vec3f(a[0])}, ${vec3f(a[1])})`;
  },
  wrp: (_node, a) => {
    expectArgCount("wrp", a, [2]);
    return `_uto_dom_phs3(${vec3f(a[0])}, ${vec3f(a[1])})`;
  },
  dom_del: (_node, a) => {
    expectArgCount("dom_del", a, [3]);
    return `_uto_dom_del3(${vec3f(a[0])}, ${vec3f(a[1])}, ${vec3f(a[2])})`;
  },
  fof: (_node, a) => {
    expectArgCount("fof", a, [2]);
    return `_uto_fof3(${vec3f(a[0])}, ${vec3f(a[1])})`;
  },
  // idx / crd convert between a coordinate and whole cell steps of the grid
  // the expression runs in (its dim and coord_dom), so they are lowered by
  // the field and formation emitters, which know that grid. Reaching the
  // table means a host without one.
  idx: () => { throw new Error("idx() needs a field or formation grid; it is lowered by the expression emitter."); },
  crd: () => { throw new Error("crd() needs a field or formation grid; it is lowered by the expression emitter."); },
  // pick(i, e0, e1, …): e_k with k = round(i.x), clamped to the choices.
  // A select() chain, not arithmetic, so a NaN in an unchosen branch can't
  // reach the result. Every branch is still evaluated.
  pick: (_node, a) => {
    expectMinArgCount("pick", a, 2);
    const k = `clamp(i32(round((${vec3f(a[0])}).x)), 0, ${a.length - 2})`;
    let out = vec3f(a[1]);
    for (let j = 2; j < a.length; j++) out = `select(${out}, ${vec3f(a[j])}, ${k} == ${j - 1})`;
    return out;
  },
  flr: (_node, a) => emitUnaryVec3f("flr", a, (x) => `floor(${x})`),
  cil: (_node, a) => emitUnaryVec3f("cil", a, (x) => `ceil(${x})`),
  rnd: (_node, a) => emitUnaryVec3f("rnd", a, (x) => `round(${x})`),
  abs: (_node, a) => emitUnaryVec3f("abs", a, (x) => `abs(${x})`),
  sgn: (_node, a) => emitUnaryVec3f("sgn", a, (x) => `sign(${x})`),

  sum: (_node, a) => {
    expectArgCount("sum", a, [1]);
    return `_vec_sum3(${vec3f(a[0])})`;
  },
  avg: (_node, a) => {
    return averageVec3f("avg", a);
  },
  min: (_node, a) => {
    expectMinArgCount("min", a, 1);
    if (a.length === 1) return `_vec_min3(${vec3f(a[0])})`;
    return foldCallVec3f("min", a, "min");
  },
  max: (_node, a) => {
    expectMinArgCount("max", a, 1);
    if (a.length === 1) return `_vec_max3(${vec3f(a[0])})`;
    return foldCallVec3f("max", a, "max");
  },

  clp: (_node, a) => {
    if (a.length === 2) {
      return `clamp(${vec3f(a[0])}, vec3<f32>(0.0, 0.0, 0.0), ${vec3f(a[1])})`;
    }
    if (a.length === 3) {
      return `clamp(${vec3f(a[0])}, ${vec3f(a[1])}, ${vec3f(a[2])})`;
    }
    throw new Error(
      `[WGSLRegistry_f32] clp() expected 2 or 3 args, got ${a.length}`
    );
  },

  mix: (_node, a) => {
    expectArgCount("mix", a, [3]);
    return `mix(${vec3f(a[0])}, ${vec3f(a[1])}, ${vec3f(a[2])})`;
  },
  rmp: (_node, a) => rampVec3f("rmp", a),
  stp: (_node, a) => emitBinaryVec3f("stp", a, (edge, x) => `step(${edge}, ${x})`),

  // ---- Trig (radians) --------------------------------------------
  sin: (_node, a) => emitUnaryVec3f("sin", a, (x) => `sin(${x})`),
  cos: (_node, a) => emitUnaryVec3f("cos", a, (x) => `cos(${x})`),
  tan: (_node, a) => emitUnaryVec3f("tan", a, (x) => `tan(${x})`),
  asn: (_node, a) => emitUnaryVec3f("asn", a, (x) => `asin(${x})`),
  acs: (_node, a) => emitUnaryVec3f("acs", a, (x) => `acos(${x})`),
  atn: (_node, a) => {
    if (a.length === 1) return `atan(${vec3f(a[0])})`;
    if (a.length === 2) return `_safe_atan2v(${vec3f(a[0])}, ${vec3f(a[1])})`;
    throw new Error(`atn expects 1 or 2 arguments, got ${a.length}`);
  },

  // ---- Normalized 0..1 domain trig -------------------------------
  // One full cycle on [0,1].
  sin01: (_node, a) => emitUnaryVec3f("sin01", a, (x) => `sin(${x} * TAU)`),
  cos01: (_node, a) => emitUnaryVec3f("cos01", a, (x) => `cos(${x} * TAU)`),
  tan01: (_node, a) => emitUnaryVec3f("tan01", a, (x) => `tan(${x} * TAU)`),

  asn01: (_node, a) => emitUnaryVec3f("asn01", a, (x) => `(asin(${x}) / TAU)`),
  acs01: (_node, a) => emitUnaryVec3f("acs01", a, (x) => `(acos(${x}) / TAU)`),
  atn01: (_node, a) => emitUnaryVec3f("atn01", a, (x) => `(atan(${x}) / TAU)`),

  // ---- Comparisons ------------------------------------------------
  // Return vec3<f32> booleans: false -> 0.0, true -> 1.0.
  eql: (_node, a) =>
    emitBinaryVec3f("eql", a, (x, y) =>
      `(vec3<f32>(1.0) - step(CMP_EPS, abs((${x}) - (${y}))))`
    ),

  lrg: (_node, a) =>
    emitBinaryVec3f("lrg", a, (x, y) =>
      `step((${y}) + CMP_EPS, (${x}))`
    ),

  sml: (_node, a) =>
    emitBinaryVec3f("sml", a, (x, y) =>
      `step((${x}) + CMP_EPS, (${y}))`
    ),

  // ---- Vector ops -------------------------------------------------
  //
  //   vec(a)        -> a (already vec3)
  //   vec(a, b)     -> vec3<f32>(a.x, b.x, b.x)
  //   vec(a, b, c)  -> vec3<f32>(a.x, b.x, c.x)
  vec: (_node, a) => {
    if (a.length === 1) {
      return vec3f(a[0]);
    }
    if (a.length === 2 || a.length === 3) return liftWGSL(a.map(scalarf), "f32");
    throw new Error(
      `[WGSLRegistry_f32] vec() expected 1, 2, or 3 args, got ${a.length}`
    );
  },

  // dot and dst are scalar in standard math. Under strict vec3 they
  // splat their result back to a vec3.
  dot: (_node, a) => emitBinaryVec3f("dot", a, (x, y) => `vec3<f32>(dot(${x}, ${y}))`),
  dst: (_node, a) => emitBinaryVec3f("dst", a, (x, y) => `vec3<f32>(distance(${x}, ${y}))`),

  len: (_node, a) => emitUnaryVec3f("len", a, (x) => `vec3<f32>(length(${x}))`),

  nrm: (_node, a) => emitUnaryVec3f("nrm", a, (x) => `normalize(${x})`),

  x: (_node, a) => emitUnaryVec3f("x", a, (v) => `(${v}).xxx`),
  y: (_node, a) => emitUnaryVec3f("y", a, (v) => `(${v}).yyy`),
  z: (_node, a) => emitUnaryVec3f("z", a, (v) => `(${v}).zzz`),

  //   convert a direction vector into an Euler rotation vec3 in radians,
  // using Utomata’s current cone/instance convention.
  aim: (_node, a) => emitUnaryVec3f("aim", a, (x) => `_aim_from_dir(${x})`),

  // ---- Random -----------------------------------------------------
  // `cell`: the three u32 indexes of the cell it is random for.
  rand: (node, a, cell = "ix, iy, iz") => {
    if (a.length === 1) {
      return `_rand_core(${vec3f(a[0])}, ${cell})`;
    }
    if (a.length === 3) {
      return `_rand_core(vec3<f32>(${scalarf(a[0])}, ${scalarf(a[1])}, ${scalarf(a[2])}), ${cell})`;
    }
    console.warn(
      `[WGSLRegistry_f32] rand() called with ${a.length} args ` +
      `(expected 1 or 3) in`,
      node
    );
    return `_rand_core(${a[0] ? vec3f(a[0]) : "vec3<f32>(0.0)"}, ${cell})`;
  },

  // Signed random: rand remapped from [0,1) to [-1,1). Same seed semantics.
  srand: (node, a, cell = "ix, iy, iz") => {
    if (a.length === 1) {
      return `(_rand_core(${vec3f(a[0])}, ${cell}) * 2.0 - 1.0)`;
    }
    if (a.length === 3) {
      return `(_rand_core(vec3<f32>(${scalarf(a[0])}, ${scalarf(a[1])}, ${scalarf(a[2])}), ${cell}) * 2.0 - 1.0)`;
    }
    console.warn(
      `[WGSLRegistry_f32] srand() called with ${a.length} args ` +
      `(expected 1 or 3) in`,
      node
    );
    return `(_rand_core(${a[0] ? vec3f(a[0]) : "vec3<f32>(0.0)"}, ${cell}) * 2.0 - 1.0)`;
  },

  // Colour space conversions (channels in [0,1]). hsl: RGB -> (H,S,L);
  // rgb: (H,S,L) -> RGB. Hue is a 0..1 turn.
  hsl: (_node, a) => `_rgb_to_hsl(${colorVec3f("hsl", a)})`,
  rgb: (_node, a) => `_hsl_to_rgb(${colorVec3f("rgb", a)})`,
};


// =========================================================
// Float-mode preamble
// =========================================================

/** For mod, dom_* and fof. I32 kernels need them too, for coordinates and counters. */
export const WGSL_SPAN_HELPERS = /* wgsl */ `
// A GPU division may be off in its last digit: 41 / 41 can fall just short of 1.
// The remainder shows it, so these correct the quotient by one where needed.

/** The remainder with the sign of x, always smaller than y. */
fn _uto_mod3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
  let a = abs(x);
  let b = abs(y);
  var r = a - trunc(a / b) * b;
  r = select(r, r + b, r < vec3<f32>(0.0));
  r = select(r, r - b, r >= b);
  return select(r, -r, x < vec3<f32>(0.0));
}

fn _uto_dom_idx3(p: vec3<f32>, span: vec3<f32>) -> vec3<f32> {
  let q = floor(p / span);
  let s = sign(span);
  let r = (p - q * span) * s;
  return select(select(q, q - 1.0, r < vec3<f32>(0.0)), q + 1.0, r >= abs(span));
}

fn _uto_dom_phs3(p: vec3<f32>, span: vec3<f32>) -> vec3<f32> {
  let b = abs(span);
  let s = sign(span);
  var r = (p - floor(p / span) * span) * s;
  r = select(r, r + b, r < vec3<f32>(0.0));
  r = select(r, r - b, r >= b);
  return r * s;
}

fn _uto_dom_del3(a: vec3<f32>, b: vec3<f32>, span: vec3<f32>) -> vec3<f32> {
  let half = span * 0.5;
  return _uto_dom_phs3((b - a) + half, span) - half;
}

fn _uto_fof3(d: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
  let eps = vec3<f32>(0.000001);
  let safe_r = max(r, eps);
  let w = clamp((r - d) / safe_r, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(vec3<f32>(0.0), w, r > eps);
}
`;

export const WGSL_PREAMBLE_FLOAT = /* wgsl */ `

const PI  : f32 = 3.14159265359;
const TAU : f32 = 6.28318530718;
const TWO_PI : f32 = 6.28318530718;
const HALF_PI  : f32 = 1.57079632679;

// Per-channel comparison tolerance for eql/lrg/sml. Default 1e-4; field
// kernels overwrite it from Field.eps via buildFieldPreamble(). Formation
// kernels share this preamble and keep the default.
const CMP_EPS : vec3<f32> = vec3<f32>(0.0001, 0.0001, 0.0001);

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

// Hash + random ------------------------------------------------
// Project RNG salt. Field kernels set this from sim.seed at the top of main();
// shaders that share this preamble but have no sim binding (formations) leave
// it at [0,0,0], an identity salt. The runtime replicates the scalar project
// seed across xyz so rand(1) remains greyscale. Decouples the shared preamble
// from sim.
var<private> _uto_seed_salt : vec3<u32> = vec3<u32>(0u, 0u, 0u);

fn _hash_u32(x:u32)->u32{
  var v=x;
  v^=v>>17u; v*=0xed5ad4bbu; v^=v>>11u;
  v*=0xac4c1b51u; v^=v>>15u; v*=0x31848babu; v^=v>>14u;
  return v;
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
  // Project seed XORed in as a global salt; default [0,0,0] leaves output
  // bit-identical to no seed.
  let sx=_seed_u32(seed.x)^_uto_seed_salt.x;
  let sy=_seed_u32(seed.y)^_uto_seed_salt.y;
  let sz=_seed_u32(seed.z)^_uto_seed_salt.z;
  return vec3<f32>(
    _rand1(sx,ix,iy,iz),
    _rand1(sy,ix,iy,iz),
    _rand1(sz,ix,iy,iz)
  );
}

fn _safe_atan2(y: f32, x: f32) -> f32 {
  let eps = 0.000001;
  return atan2(y, select(x, eps, abs(x) < eps && abs(y) < eps));
}

fn _safe_atan2v(y: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
  let eps = vec3<f32>(0.000001);
  let useEps = (abs(x) < eps) & (abs(y) < eps);
  return atan2(y, select(x, eps, useEps));
}

fn _aim_from_dir(v: vec3<f32>) -> vec3<f32> {
  let eps = 0.000001;
  let h = max(length(vec2<f32>(v.x, v.z)), eps);

  // +HALF_PI bakes in Utomata's +Y-forward primitive convention: instance
  // geometry points +Y by default, while the look-at math is +Z-forward. The
  // pitch offset reconciles them so aim() needs no manual (HALF_PI,0,0) add.
  let pitch = -_safe_atan2(v.y, h) + HALF_PI;
  let yaw   =  _safe_atan2(v.x, v.z);

  return vec3<f32>(pitch, yaw, 0.0);
}

${WGSL_SPAN_HELPERS}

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
`;
