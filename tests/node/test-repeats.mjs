/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// What an expression repeats is written once, and the size of a program with its
// macros pasted in is known.

import assert from "node:assert/strict";
import { hoistAll, hoistCalls } from "../../src/wgsl/hoistCalls.js";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";

const LONG = "sin((cell * 3.123456789) + (vec3<f32>(1.0, 2.0, 3.0) * 0.123456789))";
const count = (text, part) => text.split(part).length - 1;

/** The expression a result stands for: every name put back. */
function unfold({ decls, expr }) {
   for (const [, name, value] of [...decls.matchAll(/let (\w+) = (.*);/g)].reverse()) {
      expr = expr.replace(new RegExp(`\\b${name}\\b`, "g"), () => value);
   }
   return expr;
}

// A repeat becomes one `let`, also as a part of a larger repeat.
{
   const pair = `mix(${LONG}, (${LONG} * 2.0), 0.5)`;
   const source = `(${pair} + cos(${pair}))`;
   const out = hoistCalls(source);
   assert.equal(count(out.decls + out.expr, "sin("), 1);
   assert.equal(count(out.decls, "let "), 2);
   assert.equal(unfold(out), source);
}

// Also a sum in parentheses, with no function name, and with subscripts, commas and generics inside.
{
   const sum = "((cell.x * 1.0000001) + (table[min(3, 4)] * 2.0000002) + f32(vec2<i32>(1, 2).x))";
   const source = `max(${sum}, abs(${sum}))`;
   const out = hoistCalls(source);
   assert.equal(count(out.decls + out.expr, "2.0000002"), 1);
   assert.equal(unfold(out), source);
}

// What comes once, or is short, stays as it is.
for (const source of [LONG, `(${LONG} + 1.0)`, "(sin(cell) + sin(cell))", "cell", ""]) {
   assert.deepEqual(hoistCalls(source), { decls: "", expr: source });
}

// Helpers always get a name, also inside something short.
assert.equal(hoistCalls("(_reduce_0(a) + _reduce_0(a))").expr, "(_reduce_0_v + _reduce_0_v)");

// Several expressions share.
{
   const { decls, exprs } = hoistAll([`(${LONG} + 1.0)`, "cell", `(${LONG} + 2.0)`]);
   assert.equal(count(decls, "sin("), 1);
   assert.deepEqual(exprs, ["(_same_v + 1.0)", "cell", "(_same_v + 2.0)"]);
}

// In a pick: inside the choice when only that one needs it, in front when two do.
{
   const pick = (a, b, c) => hoistCalls(`_uto_pick_f(k, ${a}, ${b}, ${c})`).decls;
   const one = pick("_reduce_0(a)", `(${LONG} * ${LONG})`, "cell");
   assert.ok(one.indexOf("let _same_v") > one.indexOf("_i == 1"), one);
   const two = pick("_reduce_0(a)", `(${LONG} * 2.0)`, `(${LONG} * 3.0)`);
   assert.ok(two.indexOf("let _same_v") < two.indexOf("if ("), two);
}

// Doubling a million times over takes no time, and no text.
{
   let text = LONG;
   for (let i = 0; i < 13; i++) text = `(sin(${text}) + (cos(${text}) * 0.5))`;
   const start = performance.now();
   const { decls, expr } = hoistCalls(text);
   assert.ok(text.length > 5e5 && decls.length + expr.length < 3000, `${decls.length + expr.length}`);
   assert.ok(performance.now() - start < 2000);
}

const doubling = (n) => "&m0 = mlt(C, 3);\n"
   + Array.from({ length: n }, (_, i) => `&m${i + 1} = add(sin(&m${i}), mlt(cos(&m${i}), 0.5));`).join("\n")
   + `\n#a { run = &m${n}; }\n~b { color = 1; }`;
const compile = (text) => new UtoCompiler().compileUtoProgram(text, null);

// Sizes of the blocks.
{
   const { sizes, errors } = compile("&m = add(1, 2);\n#a { run = add(&m, &m); }\n~b { color = 1; }");
   assert.deepEqual(errors, []);
   assert.deepEqual(sizes.map(({ entityKind, name, written, pasted }) => [entityKind, name, written, pasted]),
      [["field", "a", 25, 25 + 2 * ("add(1, 2)".length - 2)], ["formation", "b", 17, 17]]);
}

// A large block is a warning, one beyond all limits an error; neither takes long.
{
   const large = compile(doubling(16));
   assert.deepEqual(large.errors.map((e) => [e.code, e.severity, e.name]), [["LARGE_BLOCK", "warning", "a"]]);
   const start = performance.now();
   for (const n of [24, 60]) {
      const { errors, sizes } = compile(doubling(n));
      const error = errors.find((e) => e.code === "MACRO_TOO_LARGE");
      assert.ok(error?.severity === "error", errors.map((e) => e.code).join());
      assert.ok(sizes[0].pasted < 1e7);
   }
   assert.ok(performance.now() - start < 8000);
   const wide = compile(`${doubling(16).split("\n#a")[0]}\n#a { run = add(&m16, &m16, &m16, &m16, &m16, &m16, &m16, &m16); }`);
   assert.ok(wide.errors.some((e) => e.code === "MACRO_TOO_LARGE"));
}

console.log("ok  repeats are written once, sizes are known, runaway macros are refused");
