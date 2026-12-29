/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LattCoord.js
// =============================================================================
// The coordinate of a LATT, computed so that it stays exact far from the
// origin (the GLOBAL tag).
//
// An f32 has about 7 digits. At 1,000,000 cells it can only step by 1/16 of a
// cell, and noise turns into blocks. Here a coordinate is a whole cell (i32)
// plus a fraction of a cell (u32, in 1/2^32), equally fine everywhere within
// two billion cells.
//
// The arithmetic the coordinate is written with (add, sub, mlt, div, minus,
// vectors, swizzles) runs on that pair. Anything else in it, such as C, a
// uniform, `step` or a lookup, is an f32 and enters as it is.
// =============================================================================

import { vec3f } from "../WGSLRegistry_f32.js";

export const LATT_COORD_WGSL = `
struct _Fx { i: vec3<i32>, f: vec3<u32> }

// Split without its sign: x - floor(x) would round for a negative x.
fn _fx(x: vec3<f32>) -> _Fx {
  let u = abs(x);
  let q = floor(u);
  let a = _Fx(vec3<i32>(q), vec3<u32>((u - q) * 4294967296.0));
  return _fx_flip(a, x < vec3<f32>(0.0));
}

fn _fx_fract(a: _Fx) -> vec3<f32> { return vec3<f32>(a.f) * 2.3283064365386963e-10; }

fn _fx_f32(a: _Fx) -> vec3<f32> { return vec3<f32>(a.i) + _fx_fract(a); }

fn _fx_vec(x: _Fx, y: _Fx, z: _Fx) -> _Fx {
  return _Fx(vec3<i32>(x.i.x, y.i.x, z.i.x), vec3<u32>(x.f.x, y.f.x, z.f.x));
}

fn _fx_neg(a: _Fx) -> _Fx {
  return _Fx(~a.i + vec3<i32>(a.f == vec3<u32>(0u)), ~a.f + vec3<u32>(1u));
}

fn _fx_add(a: _Fx, b: _Fx) -> _Fx {
  let f = a.f + b.f;
  return _Fx(a.i + b.i + vec3<i32>(f < a.f), f);
}

fn _fx_sub(a: _Fx, b: _Fx) -> _Fx { return _fx_add(a, _fx_neg(b)); }

// High word of a 32 x 32 bit product.
fn _fx_mulhi(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
  let m = vec3<u32>(0xffffu);
  let s = vec3<u32>(16u);
  let al = a & m; let ah = a >> s;
  let bl = b & m; let bh = b >> s;
  let t = ah * bl + ((al * bl) >> s);
  let u = al * bh + (t & m);
  return ah * bh + (t >> s) + (u >> s);
}

// The signed 96-bit number (p2, p1, p0) / 2^n as a coordinate, rounded down.
fn _fx_scale(p2: vec3<u32>, p1: vec3<u32>, p0: vec3<u32>, n: vec3<i32>) -> _Fx {
  let o = vec3<u32>(0u);
  let one = vec3<u32>(1u);
  let r = vec3<u32>(abs(n));
  let w = r >> vec3<u32>(5u);
  let s = r & vec3<u32>(31u);
  let c = vec3<u32>(31u) - s;
  let w0 = w == o; let w1 = w == one; let w2 = w == vec3<u32>(2u);

  // n >= 0: down
  let e = bitcast<vec3<u32>>(bitcast<vec3<i32>>(p2) >> vec3<u32>(31u));   // the sign, repeated
  let q0 = select(select(select(e, p2, w2), p1, w1), p0, w0);
  let q1 = select(select(e, p2, w1), p1, w0);
  let q2 = select(e, p2, w0);
  let df = (q0 >> s) | ((q1 << one) << c);
  let di = (q1 >> s) | ((q2 << one) << c);

  // n < 0: up
  let g0 = select(o, p0, w0);
  let g1 = select(select(o, p0, w1), p1, w0);
  let uf = g0 << s;
  let ui = (g1 << s) | ((g0 >> one) >> c);

  let up = n < vec3<i32>(0);
  return _Fx(bitcast<vec3<i32>>(select(di, ui, up)), select(df, uf, up));
}

fn _fx_flip(a: _Fx, flip: vec3<bool>) -> _Fx {
  let b = _fx_neg(a);
  return _Fx(select(a.i, b.i, flip), select(a.f, b.f, flip));
}

// An f32 as mantissa * 2^(exponent - 150).
fn _fx_mantissa(x: vec3<f32>) -> vec3<u32> {
  let b = bitcast<vec3<u32>>(x);
  let normal = ((b >> vec3<u32>(23u)) & vec3<u32>(255u)) != vec3<u32>(0u);
  return select(vec3<u32>(0u), (b & vec3<u32>(0x7fffffu)) | vec3<u32>(0x800000u), normal);
}
fn _fx_exponent(x: vec3<f32>) -> vec3<i32> {
  return vec3<i32>((bitcast<vec3<u32>>(x) >> vec3<u32>(23u)) & vec3<u32>(255u));
}

// coordinate * number
fn _fx_mulf(a: _Fx, k: vec3<f32>) -> _Fx {
  let i = bitcast<vec3<u32>>(a.i);
  let m = _fx_mantissa(k);
  let l = i * m;
  let p1 = l + _fx_mulhi(a.f, m);
  let p2 = _fx_mulhi(i, m) - select(vec3<u32>(0u), m, a.i < vec3<i32>(0)) + vec3<u32>(p1 < l);
  return _fx_flip(_fx_scale(p2, p1, a.f * m, vec3<i32>(150) - _fx_exponent(k)), k < vec3<f32>(0.0));
}

// coordinate * whole number, 0 to 65535
fn _fx_muln(a: _Fx, k: u32) -> _Fx {
  let s = vec3<u32>(16u);
  let hi = (a.f >> s) * k + (((a.f & vec3<u32>(0xffffu)) * k) >> s);
  return _Fx(a.i * i32(k) + vec3<i32>(hi >> s), a.f * k);
}

// number * number, without rounding the product to an f32
fn _fx_mulff(a: vec3<f32>, b: vec3<f32>) -> _Fx {
  let x = _fx_mantissa(a);
  let y = _fx_mantissa(b);
  return _fx_flip(_fx_scale(vec3<u32>(0u), _fx_mulhi(x, y), x * y,
    vec3<i32>(268) - _fx_exponent(a) - _fx_exponent(b)), (a < vec3<f32>(0.0)) != (b < vec3<f32>(0.0)));
}

// coordinate * coordinate
fn _fx_mul(a: _Fx, b: _Fx) -> _Fx {
  let whole = _Fx(a.i * b.i, vec3<u32>(0u));
  let x = _fx_scaled(a.i, b.f);
  let y = _fx_scaled(b.i, a.f);
  return _fx_add(_fx_add(whole, _Fx(vec3<i32>(0), _fx_mulhi(a.f, b.f))), _fx_add(x, y));
}
// integer * fraction
fn _fx_scaled(i: vec3<i32>, f: vec3<u32>) -> _Fx {
  let u = bitcast<vec3<u32>>(i);
  let hi = _fx_mulhi(u, f) - select(vec3<u32>(0u), f, i < vec3<i32>(0));
  return _Fx(bitcast<vec3<i32>>(hi), u * f);
}
`.trim();

/** .x -> xxx, .xy -> xyy: a swizzle fills all three components, as everywhere. */
const widen = (swizzle) => {
   const s = String(swizzle).replace(/[rgb]/g, (c) => "xyz"["rgb".indexOf(c)]);
   return s.padEnd(3, s.at(-1));
};

/**
 * A coordinate AST as a `_Fx` WGSL expression.
 * @param {(node) => { expr: string, isVec3: boolean }} leaf how the host emits any node, as f32
 */
export function emitExactCoord(node, leaf) {
   const fx = (e) => (e.fx ? e.expr : `_fx(${e.expr})`);
   const f32 = (e) => (e.fx ? `_fx_f32(${e.expr})` : e.expr);
   const exact = (expr) => ({ fx: true, expr });

   const ops = {
      add: (a, b) => exact(`_fx_add(${fx(a)}, ${fx(b)})`),
      sub: (a, b) => exact(`_fx_sub(${fx(a)}, ${fx(b)})`),
      mlt: (a, b) => {
         if (b.fx && !a.fx) return ops.mlt(b, a);
         if (a.fx && b.whole) return exact(`_fx_muln(${a.expr}, ${b.whole}u)`);
         if (a.fx && b.fx) return exact(`_fx_mul(${a.expr}, ${b.expr})`);
         if (a.fx) return exact(`_fx_mulf(${a.expr}, ${b.expr})`);
         return exact(`_fx_mulff(${a.expr}, ${b.expr})`);
      },
      div: (a, b) => ops.mlt(a, { fx: false, expr: `(vec3<f32>(1.0) / ${f32(b)})` }),
   };

   // Does a node do arithmetic? If not, all of it is one f32 leaf.
   const known = new Map();
   const isExact = (n) => {
      if (!known.has(n)) known.set(n, decide(n));
      return known.get(n);
   };
   const decide = (n) => {
      if (n?.type === "unary") return n.op === "-" && isExact(n.operand);
      if (n?.type === "vector") return n.elements.length <= 3 && n.elements.some(isExact);
      return n?.type === "call" && Object.hasOwn(ops, n.name) && n.args.length > 0;
   };

   const walk = (n) => {
      if (!isExact(n)) {
         const value = n?.type === "scalar" ? Number(n.value) : NaN;
         const whole = Number.isInteger(value) && value > 0 && value < 65536 ? value : 0;
         return { fx: false, expr: vec3f(leaf(n)), whole };
      }
      const e = arithmetic(n);
      return n.swizzle ? exact(`_fx_${widen(n.swizzle)}(${e.expr})`) : e;
   };

   const arithmetic = (n) => {
      if (n.type === "unary") return exact(`_fx_neg(${fx(walk(n.operand))})`);
      if (n.type === "vector") {
         const parts = n.elements.map((e) => fx(walk(e)));
         if (parts.length === 1) return exact(`_fx_xxx(${parts[0]})`);
         return exact(`_fx_vec(${parts[0]}, ${parts[1]}, ${parts[2] ?? "_fx(vec3<f32>(0.0))"})`);
      }
      return exact(fx(n.args.map(walk).reduce(ops[n.name])));
   };

   return fx(walk(node));
}

/** The swizzle functions an expression from emitExactCoord uses. */
export function exactSwizzles(expr) {
   return [...new Set(expr.match(/\b_fx_[xyz]{3}(?=\()/g))].map((name) => {
      const s = name.slice(4);
      return `fn ${name}(a: _Fx) -> _Fx { return _Fx(a.i.${s}, a.f.${s}); }`;
   });
}
