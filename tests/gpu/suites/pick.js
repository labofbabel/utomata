/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/pick.js — idx(), crd() and pick().
//
//   idx(a)  the cell a coordinate falls in, per axis, in whole steps from 0,
//           using the running field's dim and coord_dom. idx(C) is the cell.
//   crd(a)  the centre of cell a, in the field's coord_dom; crd(idx(C)) = C.
//   pick(i, e0, e1, …)  e_k for k = round(i.x), clamped to the choices; a
//           select() chain, so a NaN in an unchosen branch can't leak.
//
// A one-cell axis (y of a 1D field, z of a 2D field) is index 0 at its
// layer's centre, like everywhere else.

import { runSketch } from "../harness.js";

export const title = "idx, crd and pick";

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
   // ---- idx and crd, every shape and coord_dom ---------------------------
   {
      const lines = [];
      const want = {};
      for (const [sk, n] of Object.entries(SHAPES)) {
         for (const dom of DOMS) {
            const base = `dim = ${dimsText(n)}; coord_dom = ${dom}; val_dom = REAL;`;
            lines.push(`#idx_${sk}_${dom} { ${base} run = idx(C); }`);
            lines.push(`#crd_${sk}_${dom} { ${base} run = crd(idx(C)); }`);
            lines.push(`#lit_${sk}_${dom} { ${base} run = crd((1, 2, 3)); }`);
            want[`idx_${sk}_${dom}`] = (t) => t;
            want[`crd_${sk}_${dom}`] = (t) => cellCoord(t, n, dom);
            want[`lit_${sk}_${dom}`] = () => cellCoord([1, 2, 3], n, dom);
         }
      }
      const names = Object.keys(want);
      const { fields, rejected } = await runSketch(lines.join("\n"), { ticks: 2, read: names });
      for (const name of names) {
         const [op, sk, dom] = name.split("_");
         const n = SHAPES[sk];
         const label = `${op === "lit" ? "crd((1, 2, 3))" : op === "crd" ? "crd(idx(C)) = C" : "idx(C) = the cell"} on ${sk} ${dimsText(n)}, ${dom}`;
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
