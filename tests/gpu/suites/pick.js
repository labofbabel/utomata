/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/pick.js — idx(), xdi() and pick().
//
//   idx(a)  the cell a coordinate falls in, per axis, in whole steps from 0,
//           using the running field's dim and coord_dom. idx(C) is the cell.
//   xdi(a)  the centre of cell a, in the field's coord_dom; xdi(idx(C)) = C.
//   pick(i, e0, e1, …)  e_k for k = round(i.x), clamped to the choices; a
//           NaN in an unchosen branch can't leak. Costly choices are only
//           computed where they are chosen; the values are the same.
//
// A one-cell axis (y of a 1D field, z of a 2D field) is index 0 at its
// layer's centre, like everywhere else.

import { runSketch } from "../harness.js";

export const title = "idx, xdi and pick";

const SHAPES = { d1: [5, 1, 1], d2: [5, 4, 1], d3: [4, 3, 5] };
const DOMS = ["SIGNED", "UNIT"];
const dimsText = ([w, h, d]) => (d > 1 ? `(${w}, ${h}, ${d})` : `(${w}, ${h})`);

function cellCoord(t, n, dom) {
   return [0, 1, 2].map((a) => {
      const u = (t[a] + 0.5) / n[a];
      return dom === "SIGNED" ? u * 2 - 1 : u;
   });
}

function eachCell(n, fn) {
   for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let i = 0; i < n[0]; i++) fn([i, j, k]);
}

const near3 = (a, b, eps = 1e-4) => a.every((v, i) => Math.abs(v - b[i]) <= eps);

export default async function pickSuite({ check }) {
   // ---- idx and xdi, every shape and coord_dom ---------------------------
   {
      const lines = [];
      const want = {};
      for (const [sk, n] of Object.entries(SHAPES)) {
         for (const dom of DOMS) {
            const base = `dim = ${dimsText(n)}; coord_dom = ${dom}; val_dom = REAL;`;
            lines.push(`#idx_${sk}_${dom} { ${base} run = idx(C); }`);
            lines.push(`#xdi_${sk}_${dom} { ${base} run = xdi(idx(C)); }`);
            lines.push(`#lit_${sk}_${dom} { ${base} run = xdi((1, 2, 3)); }`);
            want[`idx_${sk}_${dom}`] = (t) => t;
            want[`xdi_${sk}_${dom}`] = (t) => cellCoord(t, n, dom);
            want[`lit_${sk}_${dom}`] = () => cellCoord([1, 2, 3], n, dom);
         }
      }
      const names = Object.keys(want);
      const { fields, rejected } = await runSketch(lines.join("\n"), { ticks: 2, read: names });
      for (const name of names) {
         const [op, sk, dom] = name.split("_");
         const n = SHAPES[sk];
         const label = `${op === "lit" ? "xdi((1, 2, 3))" : op === "xdi" ? "xdi(idx(C)) = C" : "idx(C) = the cell"} on ${sk} ${dimsText(n)}, ${dom}`;
         if (rejected[name]) { check(false, label, `rejected: ${rejected[name][0]}`); continue; }
         let bad = null;
         eachCell(n, (t) => {
            if (bad) return;
            const got = fields[name].at(...t);
            const w = want[name](t);
            if (!near3(got, w)) bad = `cell (${t}) got ${got.map((v) => +v.toFixed(4))}, want ${w.map((v) => +v.toFixed(4))}`;
         });
         check(!bad, label, bad ?? "");
      }
   }

   // ---- idx and xdi by the size of another field ------------------------------
   {
      const src = `
#big { dim = (7, 5); val_dom = REAL; set = add(idx(C), 1); }
#cube { dim = (4, 3, 5); val_dom = REAL; set = add(idx(C), 1); }
#row { dim = 6; val_dom = REAL; set = add(idx(C), 1); }
#one { dim = (3, 4); val_dom = REAL; run = #big[xdi((5, 2, 0), #big.dim)]; }
#deep { dim = 2; val_dom = REAL; run = #cube[xdi((3, 1, 4), #cube.dim)]; }
#line { dim = (2, 3, 2); val_dom = REAL; run = #row[xdi(4, #row.dim)]; }
#each { dim = (7, 5); val_dom = REAL; run = sub(#big[xdi(idx(C), #big.dim)], #big); }
#back { dim = (3, 3); val_dom = REAL; run = idx(xdi((5, 2, 0), #big.dim), #big.dim); }
#own { dim = (7, 5); val_dom = REAL; run = sub(xdi(idx(C)), xdi(idx(C, #.dim), #.dim)); }
#int { dim = (3, 4); mode = I32; run = mlt(#big[xdi((5, 2, 0), #big.dim)], 0.1); }
#within { dim = 1; val_dom = REAL; run = #big.SUM[-1, 1]{ mlt(eql(idx(U, #big.dim).x, 5), eql(idx(U, #big.dim).y, 2), V) }; }
#number { dim = 1; val_dom = REAL; run = (xdi(5, 7).x, idx(xdi(5, 7), 7).x, xdi(0, 0).x); }
#seen { dim = 1; val_dom = REAL; run = ^v.position; }
^v { position = #big[xdi((5, 2, 0), #big.dim)]; }
~f { type = INSTANCE; dim = 2; position = #big[xdi((5, 2, 0), #big.dim)]; i_position = xdi(idx(C, #big.dim), #big.dim); }`;
      const { fields, rejected } = await runSketch(src, { ticks: 4, read: ["one", "deep", "line", "each", "back", "own", "int", "within", "number", "seen"] });
      check(!Object.keys(rejected).length, "a second argument compiles in fields, formations and viewports", JSON.stringify(rejected));
      for (const [name, label, want] of [
         ["one", "#A[xdi(k, #A.dim)] is cell k of a 2D field", [6, 3, 1]], ["deep", "... of a 3D field", [4, 2, 5]], ["line", "... of a 1D field, from a 3D one", [5, 1, 1]],
         ["back", "idx(xdi(k, size), size) = k", [5, 2, 0]], ["int", "in an I32 field", [0.6, 0.3, 0.1]], ["within", "idx(U, #A.dim) in a reducer", [6, 3, 1]],
         ["number", "a plain number as size; 0 counts as 1", [4 / 7, 5, 0]], ["seen", "in a viewport", [6, 3, 1]],
      ]) check(near3(fields[name]?.at(0, 0, 0) ?? [], want, 1e-3) && fields[name], label, `got ${fields[name]?.at(0, 0, 0)}, want ${want}`);
      for (const name of ["each", "own"]) {
         let bad = null;
         eachCell([7, 5, 1], (t) => { const got = fields[name].at(...t); if (!near3(got, [0, 0, 0])) bad ??= `cell (${t}) got ${got}`; });
         check(!bad, name === "each" ? "every cell finds itself in a field of its size" : "#.dim is the default size", bad ?? "");
      }
   }

   // ---- numbers of any size -----------------------------------------------------
   {
      const { fields, rejected } = await runSketch(`
#large { dim = 1; val_dom = REAL; run = (div(1000000000000000000000, 1000000000000000000000), div(3000000000000000000000000, 1000000000000000000000000), 0.0000001); }
#over { dim = 1; val_dom = REAL; run = sml(1, 1${"0".repeat(45)}); }
#coord { dim = 1; val_dom = REAL; run = sml(C, 1000000000000000000000); }
#int { dim = 1; mode = I32; run = sml(0.5, 1000000000000000000000); }
~f { type = INSTANCE; dim = 1; i_scale = div(1, 1000000000000000000000); }`, { ticks: 2, read: ["large", "over", "coord", "int"] });
      check(!Object.keys(rejected).length, "numbers from 1e21 on compile", JSON.stringify(rejected));
      check(near3(fields.large?.at(0, 0) ?? [], [1, 3, 1e-7], 1e-6), "... and have their value", `${fields.large?.at(0, 0)}`);
      check(["over", "coord", "int"].every((n) => near3(fields[n]?.at(0, 0) ?? [], [1, 1, 1], 1e-3)), "... also beyond what the GPU can hold", `${["over", "coord", "int"].map((n) => fields[n]?.at(0, 0))}`);
   }

   // ---- pick ----------------------------------------------------------------
   {
      const src = `
#layer { dim = (2, 2, 5); val_dom = REAL; run = pick(idx(C).z, (10), (20), (30)); }
#nan { dim = (2, 2, 3); val_dom = REAL; run = pick(idx(C).z, (1), sqt(sub(x(C), 5)), (3)); }
#neg { dim = (2, 2); val_dom = REAL; run = pick((-2), (7), (8)); }
#half { dim = (2, 2); val_dom = REAL; run = pick((0.6), (7), (8)); }
#int { dim = (3, 4); mode = I32; run = pick(idx(C).y, (0.25), (0.5), (0.75)); }
#intidx { dim = (3, 4); mode = I32; run = mlt(idx(C), 0.25); }`;
      const read = ["layer", "nan", "neg", "half", "int", "intidx"];
      const { fields, rejected } = await runSketch(src, { ticks: 2, read });
      const cases = [
         ["layer", "pick(idx(C).z, 10, 20, 30) by layer; layers past the last choice take the last",
            [2, 2, 5], (t) => [10, 20, 30, 30, 30][t[2]]],
         ["nan", "a NaN in an unchosen branch doesn't reach the chosen layers",
            [2, 2, 3], (t) => (t[2] === 1 ? null : [1, null, 3][t[2]])],
         ["neg", "a negative index takes the first choice", [2, 2, 1], () => 7],
         ["half", "the index rounds to the nearest choice", [2, 2, 1], () => 8],
         ["int", "pick in an I32 field", [3, 4, 1], (t) => [0.25, 0.5, 0.75, 0.75][t[1]]],
         ["intidx", "idx(C) in an I32 field", [3, 4, 1], null],
      ];
      for (const [name, label, n, w] of cases) {
         if (rejected[name]) { check(false, label, `rejected: ${rejected[name][0]}`); continue; }
         let bad = null;
         eachCell(n, (t) => {
            if (bad) return;
            const got = fields[name].at(...t);
            const want = w ? w(t) : [t[0] * 0.25, t[1] * 0.25, 0];
            if (want === null) return;
            const wv = Array.isArray(want) ? want : [want, want, want];
            if (!near3(got, wv, 1e-3)) bad = `cell (${t}) got ${got.map((v) => +v.toFixed(4))}, want ${wv}`;
         });
         check(!bad, label, bad ?? "");
      }
   }

   // ---- costly choices: the same values as one field for each ---------------
   {
      const R = ["#src.AVG((-1, -1), (1, 1))", "#src.MAX((-2, 0), (2, 0))", "LATT[mlt(C, 5)]{ R }", "mlt(0.4, add(#src.AVG((-1, -1), (1, 1)), #src.MAX((-2, 0), (2, 0))))"];
      const BY = {
         "the whole field": "2", cells: "mod(add(idx(C).x, idx(C).y), 4)", random: "flr(mlt(rand(step), 3.999))", "another field": "#which",
         "a costly index": "mlt(#which.MAX((-1, 0), (1, 0)), 1)",
      };
      const SHAPE = {
         "alone": (i) => `pick(${i}, ${R.join(", ")})`,
         "used twice, and a choice outside it": (i) => `mlt(0.2, add(pick(${i}, ${R.join(", ")}), mlt(pick(${i}, ${R.join(", ")}), 2), ${R[0]}))`,
         "one inside another": (i) => `pick(${i}, ${R[0]}, pick(sub(${i}, 1), ${R[1]}, ${R[2]}), ${R[2]}, pick(${i}, 0, 0, 0, ${R[3]}))`,
         "inside a coordinate": (i) => `#src(pick(${i}, ${R.join(", ")}))`,
         "in the arguments of a reducer": (i) => `#src.AVG((-1, -1), pick(${i}, (1, 1), #src.MAX((-1, -1), (1, 1)), (2, 2), 0))`,
         "inside a reducer": (i) => `#src.SUM((-1, -1), (1, 1)){ mlt(V, 0.03, pick(add(idx(C).x, U.x), 1, 2, #src.AVG[-1, 1], 3)) }`,
         "between sums": (i) => `mlt(0.5, sub(pick(${i}, ${R.join(", ")}), 1)).zyx`,
      };
      // The same with every choice a field of its own, and a pick() of plain reads.
      const plain = (text) => R.toReversed().reduce((t, r, k) => t.replaceAll(r, `#r${R.length - 1 - k}`), text);
      for (const mode of ["F32", "I32"]) {
         const own = mode === "I32" ? (t) => t.replaceAll(R[2], "sin(mlt(C, 5))") : (t) => t;
         const base = "dim = (13, 9); value_domain = " + (mode === "I32" ? "SIGNED" : "REAL") + ";";
         const lines = [
            `#src { dim = (13, 9); set = rand(3); run = #; }`,
            `#which { dim = (13, 9); value_domain = REAL; set = flr(mlt(rand(5), 3.999)); run = #; }`,
            ...R.map((r, k) => `#r${k} { ${base} mode = ${mode}; run = ${own(r)}; }`),
         ];
         const names = [];
         for (const [shape, make] of Object.entries(SHAPE)) {
            for (const [by, index] of Object.entries(BY)) {
               const n = names.length;
               names.push([`p${n}`, `${mode}: pick by ${by}, ${shape}`]);
               const text = make(index), random = by === "random";
               lines.push(`#p${n} { ${base} mode = ${mode}; run = ${own(text)}; }`, `#q${n} { ${base} mode = ${mode}; run = ${plain(text)}; }`);
               if (random) lines.push(`@freeze${n}(step == 5) { stop(#q${n}); stop(#p${n}); }`);
            }
         }
         const { fields, rejected } = await runSketch(lines.join("\n").replaceAll("rand(step)", "rand(9)"), { ticks: 4, read: names.flatMap(([p]) => [p, p.replace("p", "q")]) });
         for (const [p, label] of names) {
            const q = p.replace("p", "q");
            const refused = rejected[p] ?? rejected[q];
            if (refused) { check(false, label, `rejected: ${refused[0]}`); continue; }
            let bad = null, seen = new Set();
            eachCell([13, 9, 1], (t) => {
               const a = fields[p].at(...t), b = fields[q].at(...t);
               seen.add(a.map((v) => v.toFixed(3)).join());
               if (!bad && !near3(a, b, 1e-3)) bad = `cell (${t}) got ${a.map((v) => +v.toFixed(4))}, want ${b.map((v) => +v.toFixed(4))}`;
            });
            check(!bad && seen.size > 3, label, bad ?? `only ${seen.size} different values`);
         }
      }
   }

   // ---- long tables ----------------------------------------------------------
   {
      const N = [245, 256, 257, 1000, 3000];
      const entry = (k) => [k % 200, (k * 7) % 100, -(k % 13)];
      const table = (n) => Array.from({ length: n }, (_, k) => `(${entry(k).join(", ")})`).join(", ");
      const { fields, rejected } = await runSketch(N.map((n) =>
         `#t${n} { dim = (60, 60); value_domain = REAL; run = pick(add(idx(C).x, mlt(idx(C).y, 60)).x, ${table(n)}); }`).join("\n"), { ticks: 2, read: N.map((n) => `t${n}`) });
      for (const n of N) {
         let bad = rejected[`t${n}`]?.[0] ?? null;
         eachCell([60, 60, 1], (t) => {
            if (bad) return;
            const got = fields[`t${n}`].at(...t), want = entry(Math.min(t[0] + 60 * t[1], n - 1));
            if (!near3(got, want)) bad = `cell (${t}) got ${got}, want ${want}`;
         });
         check(!bad, `a table of ${n} vectors`, bad ?? "");
      }
   }

   // ---- a formation uses its own grid ------------------------------------
   {
      const src = `
~s { dim = (2, 2, 1); col = pick(idx(C).x, (0.2), (0.8)); }
^v { light = (0); fill = (1); }
#img { dim = (9, 9); val_dom = UNIT; run = ^v; }`;
      const grey = (p) => Math.abs(p[2] - p[0]) < 0.05;
      const { fields, rejected } = await runSketch(src, {
         ticks: 4, read: ["img"], until: (f) => f.img && grey(f.img.at(2, 4)) && grey(f.img.at(6, 4)),
      });
      const label = "pick(idx(C).x, …) on a formation follows the formation's own dim";
      if (rejected.img) check(false, label, `rejected: ${rejected.img[0]}`);
      else {
         const l = fields.img.at(2, 4)[0], r = fields.img.at(6, 4)[0];
         check(Math.abs(l - 0.2) < 2 / 255 && Math.abs(r - 0.8) < 2 / 255, label, `left ${l.toFixed(3)}, right ${r.toFixed(3)}; want 0.2, 0.8`);
      }
   }
}
