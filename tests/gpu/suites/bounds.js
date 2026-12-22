/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/bounds.js — `bound` on every read, on every axis.
//
// A source field #S holds its own coordinate C (SIGNED, val_dom = REAL), so
// any texel's value is known here. Each read below is computed on the CPU by
// the language's rules and compared cell by cell:
//
//   WRAP  — the index wraps around the field
//   CLAMP — the index stops at the edge
//   ZERO  — outside the field reads 0
//   and on an axis with one cell, every index is that cell (all bounds).
//
// Covers relative lookups, absolute lookups and reducer windows (relative
// and absolute), along x, y and z, for 1D (5,1), 2D (5,4) and 3D (4,3,5).

import { fmt, near, runSketch } from "../harness.js";

export const title = "Bounds";

const BOUNDS = ["WRAP", "CLAMP", "ZERO"];
const SHAPES = { d1: [5, 1, 1], d2: [5, 4, 1], d3: [4, 3, 5] };
const AXES = ["x", "y", "z"];

const dimsText = ([w, h, d]) => (d > 1 ? `(${w}, ${h}, ${d})` : `(${w}, ${h})`);

// C at texel (i, j, k) of a SIGNED field; a flat field's z is its layer's centre (0).
const cOf = (n, idx) => idx.map((t, a) => (a === 2 && n[2] === 1 ? 0 : ((t + 0.5) / n[a]) * 2 - 1));

// Index on one axis under a bound; null = outside under ZERO.
function resolve(t, n, bound) {
   if (n === 1) return 0;
   if (t >= 0 && t < n) return t;
   if (bound === "WRAP") return ((t % n) + n) % n;
   if (bound === "CLAMP") return Math.min(n - 1, Math.max(0, t));
   return null;
}

// Value of #S at a raw texel index under a bound.
function read(n, idx, bound) {
   const r = idx.map((t, a) => resolve(t, n[a], bound));
   return r.includes(null) ? [0, 0, 0] : cOf(n, r);
}

// Absolute coordinate (SIGNED) → texel index under a bound, like the engine.
function absIndex(p, n, bound) {
   let u = p * 0.5 + 0.5;
   if (bound === "WRAP") u -= Math.floor(u);
   if (bound === "CLAMP") u = Math.min(Math.max(u, 0), 0.999999);
   return Math.floor(u * n);
}

const add3 = (a, b) => a.map((v, i) => v + b[i]);

function* cells(n) {
   for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let i = 0; i < n[0]; i++) yield [i, j, k];
}

// Compare a field with expect(cell) everywhere; one check per field.
function compare(check, label, field, n, expect) {
   if (!field) { check(false, label, "no field (rejected?)"); return; }
   for (const c of cells(n)) {
      const got = field.at(...c);
      const want = expect(c);
      if (!got.every((v, i) => near(v, want[i]))) {
         check(false, label, `cell (${c}) got ${fmt(got)}, want ${fmt(want)}`);
         return;
      }
   }
   check(true, label);
}

export default async function bounds({ check }) {
   for (const [sk, n] of Object.entries(SHAPES)) {
      const axes = AXES.filter((_, a) => a < 2 || n[2] > 1);
      const lines = [`#S { dim = ${dimsText(n)}; val_dom = REAL; run = C; }`];
      const tests = [];
      const field = (name, params, run, label, expect) => {
         lines.push(`#${name} { dim = ${dimsText(n)}; val_dom = REAL; ${params} run = ${run}; }`);
         tests.push({ name, label, expect });
      };

      for (const bound of BOUNDS) {
         const p = `bound = ${bound};`;

         for (const [a, ax] of axes.entries()) {
            for (const step of [-1, 1]) {
               const o = [0, 0, 0]; o[a] = step;
               // Relative lookup.
               field(`L${ax}${step < 0 ? "m" : "p"}_${bound}`, p, `#S${bound}(${o.join(", ")})`,
                  `${sk} relative lookup ${ax}${step < 0 ? "−1" : "+1"} ${bound}`,
                  (c) => read(n, add3(c, o), bound));
            }

            // Absolute lookup past the far edge on this axis (1.3 → unit 1.15;
            // chosen off every cell edge so float rounding can't pick the cell).
            const q = [0.1, 0.1, 0.1]; q[a] = 1.3;
            field(`A${ax}_${bound}`, p, `#S${bound}[${q.join(", ")}]`,
               `${sk} absolute lookup ${ax} = 1.3 ${bound}`,
               () => read(n, q.map((v, i) => (i === 2 && n[2] === 1 ? 0 : absIndex(v, n[i], bound))), bound));

            // Relative window along this axis.
            const lo = [0, 0, 0], hi = [0, 0, 0]; lo[a] = -1; hi[a] = 1;
            field(`W${ax}_${bound}`, p, `#S${bound}.SUM((${lo.join(",")}),(${hi.join(",")})){V}`,
               `${sk} SUM window along ${ax} ${bound}`,
               (c) => {
                  if (n[a] === 1) return read(n, c, bound);       // one cell: one slice
                  let s = [0, 0, 0];
                  for (const d of [-1, 0, 1]) { const t = [...c]; t[a] += d; s = add3(s, read(n, t, bound)); }
                  return s;
               });
         }

         // Absolute window hanging off the low x edge: x in [-1.5, -0.5].
         if (n[2] === 1) {
            field(`B_${bound}`, p, `#S${bound}.SUM[(-1.5,-1,0),(-0.5,1,0)]{V}`,
               `${sk} absolute SUM window off the x edge ${bound}`,
               () => {
                  const x0 = absIndex(-1.5, n[0], "ZERO"), x1 = absIndex(-0.5, n[0], "ZERO");
                  const y0 = Math.floor(0 * n[1]), y1 = Math.floor(1 * n[1]);
                  const cx = Math.max(0, Math.min(x1 - x0 + 1, n[0]));
                  const cy = Math.max(0, Math.min(y1 - y0 + 1, n[1]));
                  let s = [0, 0, 0];
                  for (let y = 0; y < cy; y++) for (let x = 0; x < cx; x++) s = add3(s, read(n, [x0 + x, y0 + y, 0], bound));
                  return s;
               });
         }
      }

      // One source per bound: SOURCE sampling (the default) steps in #S's grid
      // with #S's bound, so each bound needs its own copy of #S.
      const src = lines.shift();
      for (const bound of BOUNDS) lines.unshift(src.replace("#S {", `#S${bound} {`).replace("run = C;", `bound = ${bound}; run = C;`));

      const { fields, rejected } = await runSketch(lines.join("\n"), { ticks: 3, read: tests.map((t) => t.name) });
      for (const t of tests) {
         if (rejected[t.name]) { check(false, t.label, `rejected: ${rejected[t.name][0].slice(0, 300)}`); continue; }
         compare(check, t.label, fields[t.name], n, t.expect);
      }
   }

   // INT (I32) fields read an i32 texture, through their own guarded load.
   // (No val_dom = REAL here: it turns an I32 field into a float one.) The
   // field shifts right one cell per tick from C, with zeros coming in.
   {
      const { fields, rejected, wgsl } = await runSketch(
         "#L { dim = (5, 1); mode = I32; bound = ZERO; set = C; run = #(-1, 0); }",
         { ticks: 3, read: ["L"] });
      const got = fields.L ? [0, 1, 2, 3, 4].map((i) => fields.L.at(i)[0]) : null;
      const want = [0, 0, -0.8, -0.4, 0];
      check(!rejected.L && got && got.every((v, i) => near(v, want[i])) && wgsl.L.includes("fn _uto_load0_2i"),
         "I32 relative lookup ZERO: zeros come in from the edge",
         rejected.L?.[0] ?? `got ${fmt(got ?? [])}, want ${fmt(want)}`);
   }
}
