/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-wgsl-registry.mjs
// =============================================================================
// Focused contract tests for WGSL lowering registries. These stay at registry
// level because arity, scalar lifting, and variadic operator shape are owned by
// the function tables rather than a separate parser/typechecker pass.
// =============================================================================

import assert from "node:assert/strict";

import { WGSL_FUNCTIONS_FLOAT, WGSL_PREAMBLE_FLOAT } from "../../src/wgsl/WGSLRegistry_f32.js";
import { WGSL_FUNCTIONS_INT, WGSL_PREAMBLE_INT } from "../../src/wgsl/WGSLRegistry_i32.js";

const sf = (expr) => ({ expr, isVec3: false });
const vf = (expr) => ({ expr, isVec3: true });
const si = (expr) => ({ expr, isVec3: false });
const vi = (expr) => ({ expr, isVec3: true });

function call(table, name, args) {
   return table[name]({ type: "call", name, args: [] }, args);
}

for (const [label, table, vector] of [
   ["float", WGSL_FUNCTIONS_FLOAT, vf("a")],
   ["int", WGSL_FUNCTIONS_INT, vi("a")],
]) {
   assert.equal(call(table, "x", [vector]), "(a).xxx", `${label} x() splats x`);
   assert.equal(call(table, "y", [vector]), "(a).yyy", `${label} y() splats y`);
   assert.equal(call(table, "z", [vector]), "(a).zzz", `${label} z() splats z`);
   assert.throws(
      () => call(table, "x", []),
      /x\(\) expected 1 args, got 0/,
      `${label} x() requires one argument`
   );
   assert.throws(
      () => call(table, "z", [vector, vector]),
      /z\(\) expected 1 args, got 2/,
      `${label} z() rejects extra arguments`
   );
}

// Coordinates and counters are f32 in an I32 kernel too, so every helper that the
// float table calls must be in the I32 preamble.
{
   const defined = (wgsl) => new Set([...wgsl.matchAll(/^\s*fn (\w+)/gm)].map((m) => m[1]));
   const float = defined(WGSL_PREAMBLE_FLOAT), int = defined(WGSL_PREAMBLE_INT);
   let seen = 0;
   for (const [name, emit] of Object.entries(WGSL_FUNCTIONS_FLOAT)) {
      for (const count of [1, 2, 3, 4, 5]) {
         let wgsl;
         try { wgsl = emit({ type: "call", name, args: [] }, Array(count).fill(vf("a"))); } catch { continue; }
         for (const [, helper] of wgsl.matchAll(/\b(\w+)\(/g)) {
            if (!float.has(helper)) continue;
            seen++;
            assert.ok(int.has(helper), `${name}() calls ${helper}, which the I32 preamble lacks`);
         }
      }
   }
   assert.ok(seen > 20, `the table calls helpers, saw ${seen}`);
}

// pick(i, e0, e1, …): a select() chain on round(i.x), clamped to the
// choices. idx / crd need the grid, so the tables refuse them (the field
// and formation emitters lower them).
for (const [label, table, v] of [
   ["float", WGSL_FUNCTIONS_FLOAT, vf],
   ["int", WGSL_FUNCTIONS_INT, vi],
]) {
   const out = call(table, "pick", [v("i"), v("e0"), v("e1"), v("e2")]);
   assert.equal((out.match(/select\(/g) || []).length, 2, `${label} pick of 3 is two selects`);
   assert.ok(out.includes(", 0, 2) == 1)") && out.includes(", 0, 2) == 2)"), `${label} pick clamps to the choices`);
   assert.ok(/^select\(select\(\(?e0/.test(out), `${label} pick starts from the first choice`);
   assert.equal(call(table, "pick", [v("i"), v("e0")]), label === "int" ? "e0" : "e0", `${label} pick of one choice is that choice`);
   assert.throws(() => call(table, "pick", [v("i")]), /pick\(\) expected at least 2 args/, `${label} pick needs a choice`);
   assert.throws(() => call(table, "idx", [v("a")]), /idx\(\) needs a field or formation grid/, `${label} idx is emitter-lowered`);
   assert.throws(() => call(table, "crd", [v("a")]), /crd\(\) needs a field or formation grid/, `${label} crd is emitter-lowered`);
}

assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "avg", [vf("a")]),
   "_vec_avg3(a)",
   "float avg(one vec) keeps component-average reduce"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "avg", [vf("a"), sf("b"), vf("c")]),
   "(((a + vec3<f32>(b, b, b)) + c) / vec3<f32>(3.0))",
   "float avg(many) averages per channel and lifts scalars"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "min", [vf("a")]),
   "_vec_min3(a)",
   "float min(one vec) keeps component-min reduce"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "min", [vf("a"), sf("b"), vf("c")]),
   "min(min(a, vec3<f32>(b, b, b)), c)",
   "float min(many) folds per-channel min and lifts scalars"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "max", [vf("a"), sf("b"), vf("c")]),
   "max(max(a, vec3<f32>(b, b, b)), c)",
   "float max(many) folds per-channel max and lifts scalars"
);

assert.equal(
   call(WGSL_FUNCTIONS_INT, "avg", [vi("a")]),
   "_qavg3(a)",
   "int avg(one vec) keeps fixed-point component-average reduce"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "avg", [vi("a"), si("b"), vi("c")]),
   "(_qadd3(_qadd3(a, vec3<i32>(b, b, b)), c) / vec3<i32>(3))",
   "int avg(many) averages fixed-point stored values by plain count"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "min", [vi("a")]),
   "_qmin_reduce3(a)",
   "int min(one vec) keeps component-min reduce"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "min", [vi("a"), si("b"), vi("c")]),
   "min(min(a, vec3<i32>(b, b, b)), c)",
   "int min(many) folds per-channel min and lifts scalars"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "max", [vi("a"), si("b"), vi("c")]),
   "max(max(a, vec3<i32>(b, b, b)), c)",
   "int max(many) folds per-channel max and lifts scalars"
);

assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "rand", [sf("seed")]),
   "_rand_core(vec3<f32>(seed, seed, seed), ix, iy, iz)",
   "float rand(one) includes the z coordinate in its hash"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "srand", [sf("seed")]),
   "(_rand_core(vec3<f32>(seed, seed, seed), ix, iy, iz) * 2.0 - 1.0)",
   "float srand(one) includes the z coordinate in its hash"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "rand", [si("seed")]),
   "_qrand_core(vec3<i32>(seed, seed, seed), ix, iy, iz)",
   "int rand(one) includes the z coordinate in its hash"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "srand", [si("seed")]),
   "(_qrand_core(vec3<i32>(seed, seed, seed), ix, iy, iz) * 2 - vec3<i32>(Q))",
   "int srand(one) includes the z coordinate in its hash"
);

assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "rmp", [sf("p"), vf("a"), vf("b")]),
   "mix(a, b, vec3<f32>(clamp(p, 0.0, 1.0)))",
   "float rmp(two stops) lowers to a clamped mix"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "rmp", [vf("p"), vf("a"), sf("b"), vf("c")]),
   "select(mix(a, vec3<f32>(b, b, b), vec3<f32>(clamp(((clamp((p).x, 0.0, 1.0) * 2.0) - 0.0), 0.0, 1.0))), mix(vec3<f32>(b, b, b), c, vec3<f32>(clamp(((clamp((p).x, 0.0, 1.0) * 2.0) - 1.0), 0.0, 1.0))), (clamp((p).x, 0.0, 1.0) * 2.0) >= 1.0)",
   "float rmp(three stops) selects the active linear segment"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "rmp", [si("p"), vi("a"), vi("b")]),
   "_qmix3(a, b, vec3<i32>(clamp(p, 0, Q), clamp(p, 0, Q), clamp(p, 0, Q)))",
   "int rmp(two stops) lowers to a clamped fixed-point mix"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "rmp", [vi("p"), vi("a"), si("b"), vi("c")]),
   "select(_qmix3(a, vec3<i32>(b, b, b), vec3<i32>(clamp(((clamp((p).x, 0, Q) * 2) - 0 * Q), 0, Q), clamp(((clamp((p).x, 0, Q) * 2) - 0 * Q), 0, Q), clamp(((clamp((p).x, 0, Q) * 2) - 0 * Q), 0, Q))), _qmix3(vec3<i32>(b, b, b), c, vec3<i32>(clamp(((clamp((p).x, 0, Q) * 2) - 1 * Q), 0, Q), clamp(((clamp((p).x, 0, Q) * 2) - 1 * Q), 0, Q), clamp(((clamp((p).x, 0, Q) * 2) - 1 * Q), 0, Q))), (clamp((p).x, 0, Q) * 2) >= 1 * Q)",
   "int rmp(three stops) selects the active fixed-point segment"
);
assert.throws(
   () => call(WGSL_FUNCTIONS_FLOAT, "rmp", [sf("p"), vf("a")]),
   /rmp\(\) expected at least 3 args, got 2/,
   "float rmp(one stop) rejects missing second stop"
);
assert.throws(
   () => call(WGSL_FUNCTIONS_INT, "rmp", [si("p"), vi("a")]),
   /rmp\(\) expected at least 3 args, got 2/,
   "int rmp(one stop) rejects missing second stop"
);

assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "rgb", [vf("h"), sf("s"), sf("l")]),
   "_hsl_to_rgb(vec3<f32>((h).x, s, l))",
   "float rgb(three) builds an HSL triplet before conversion"
);
assert.equal(
   call(WGSL_FUNCTIONS_FLOAT, "hsl", [vf("r"), sf("g"), sf("b")]),
   "_rgb_to_hsl(vec3<f32>((r).x, g, b))",
   "float hsl(three) builds an RGB triplet before conversion"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "rgb", [vi("h"), si("s"), si("l")]),
   "_f32_to_iq3(_hsl_to_rgb(_iq_to_f32_3(vec3<i32>((h).x, s, l))))",
   "int rgb(three) builds a fixed-point HSL triplet before conversion"
);
assert.equal(
   call(WGSL_FUNCTIONS_INT, "hsl", [vi("r"), si("g"), si("b")]),
   "_f32_to_iq3(_rgb_to_hsl(_iq_to_f32_3(vec3<i32>((r).x, g, b))))",
   "int hsl(three) builds a fixed-point RGB triplet before conversion"
);
assert.throws(
   () => call(WGSL_FUNCTIONS_FLOAT, "rgb", [sf("h"), sf("s")]),
   /rgb\(\) expected 1 or 3 args, got 2/,
   "float rgb(two) rejects ambiguous color input"
);
assert.throws(
   () => call(WGSL_FUNCTIONS_INT, "hsl", [si("r"), si("g")]),
   /hsl\(\) expected 1 or 3 args, got 2/,
   "int hsl(two) rejects ambiguous color input"
);

for (const [label, table] of [
   ["float", WGSL_FUNCTIONS_FLOAT],
   ["int", WGSL_FUNCTIONS_INT],
]) {
   const scalarArg = label === "float" ? sf("a") : si("a");
   const unaryIdentity = label === "float"
      ? "vec3<f32>(a, a, a)"
      : "vec3<i32>(a, a, a)";
   assert.equal(
      call(table, "add", [scalarArg]),
      unaryIdentity,
      `${label} add(one) is identity`
   );
   assert.equal(
      call(table, "sub", [scalarArg]),
      unaryIdentity,
      `${label} sub(one) is identity`
   );
   assert.equal(
      call(table, "mlt", [scalarArg]),
      unaryIdentity,
      `${label} mlt(one) is identity`
   );
   assert.equal(
      call(table, "div", [scalarArg]),
      unaryIdentity,
      `${label} div(one) is identity`
   );
   assert.throws(
      () => call(table, "add", []),
      /add\(\) expected at least 1 args, got 0/,
      `${label} add(zero) rejects empty calls`
   );
   assert.throws(
      () => call(table, "mlt", []),
      /mlt\(\) expected at least 1 args, got 0/,
      `${label} mlt(zero) rejects empty calls`
   );
   assert.throws(
      () => call(table, "mix", [vf("a"), vf("b")]),
      /mix\(\) expected 3 args, got 2/,
      `${label} mix(two) rejects missing third arg`
   );
   assert.throws(
      () => call(table, "avg", []),
      /avg\(\) expected at least 1 args, got 0/,
      `${label} avg(zero) rejects empty calls`
   );
}

console.log("ok  WGSL registry operators: variadic avg/min/max/rmp and arity guards");
