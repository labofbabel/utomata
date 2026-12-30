/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/reducers.js — reducer known answers.
//
// Counts: a body of 0.01 makes each cell 0.01 × (cells visited), so every
// window's sample count is read straight off the field. Values: sums of a
// coordinate field against the same sum computed here. Fields use
// val_dom = REAL so nothing clamps.

import { fmt, near, runSketch } from "../harness.js";

export const title = "Reducers";

export default async function reducers({ check }) {
   // ---- 1. Window sample counts ------------------------------------------------
   // One rule on every axis: an axis whose walked grid holds one cell contributes
   // one slice. SUM((-1),(1)) = 3 cells on 1D, 9 on 2D, 27 on 3D.

   const COUNTS = [
      // name, dims, source (null = self), window, sample, expected count
      ["b1",   "(5, 1)",    null, ".SUM((-1),(1))",   "SOURCE", 3],
      ["b2",   "(5, 4)",    null, ".SUM((-1),(1))",   "SOURCE", 9],
      ["b3",   "(4, 3, 5)", null, ".SUM((-1),(1))",   "SOURCE", 27],
      ["r1",   "(5, 1)",    null, ".SUM.RAD(1.7)",    "SOURCE", 3],
      ["r2",   "(5, 4)",    null, ".SUM.RAD(1.7)",    "SOURCE", 9],
      ["r3",   "(4, 3, 5)", null, ".SUM.RAD(1.7)",    "SOURCE", 19],
      ["n1",   "(5, 1)",    null, ".SUM.RAD(1.25)",   "SOURCE", 3],
      ["n2",   "(5, 4)",    null, ".SUM.RAD(1.25)",   "SOURCE", 5],
      ["n3",   "(4, 3, 5)", null, ".SUM.RAD(1.25)",   "SOURCE", 7],
      ["x1",   "(5, 1)",    null, ".SUM((-2,0,0),(2,0,0))", "SOURCE", 5],
      // Another field: SOURCE walks the source's grid, DEST the running field's.
      ["d1s2S", "(5, 1)",   "S2", ".SUM((-1),(1))",   "SOURCE", 9],
      ["d1s2D", "(5, 1)",   "S2", ".SUM((-1),(1))",   "DEST",   3],
      ["d2s1S", "(5, 4)",   "S1", ".SUM((-1),(1))",   "SOURCE", 3],
      ["d2s1D", "(5, 4)",   "S1", ".SUM((-1),(1))",   "DEST",   9],
      ["d2s1R", "(5, 4)",   "S1", ".SUM.RAD(1.7)",    "SOURCE", 3],
      // Absolute: a whole 1D field, one row.
      ["a1",   "(5, 1)",    null, ".SUM[(-1),(1)]",   "SOURCE", 5],
   ];

   {
      const lines = [
         "#S1 { dim = (5, 1); run = C; }",
         "#S2 { dim = (5, 4); run = C; }",
      ];
      for (const [name, dims, src, win, sample] of COUNTS) {
         for (const bound of ["WRAP", "CLAMP", "ZERO"]) {
            lines.push(`#${name}_${bound} { dim = ${dims}; val_dom = REAL; bound = ${bound}; sample = ${sample}; run = ${src ? `#${src}` : "#"}${win}{0.01}; }`);
         }
      }
      const read = COUNTS.flatMap(([n]) => ["WRAP", "CLAMP", "ZERO"].map((b) => `${n}_${b}`));
      const { fields, rejected } = await runSketch(lines.join("\n"), { read });

      for (const [name, dims, src, win, sample, want] of COUNTS) {
         for (const bound of ["WRAP", "CLAMP", "ZERO"]) {
            const key = `${name}_${bound}`;
            const label = `${dims} ${src ? `over #${src} ${sample}` : "self"} ${win} ${bound}: ${want} cells`;
            if (rejected[key]) { check(false, label, `rejected: ${rejected[key][0]}`); continue; }
            const f = fields[key];
            const counts = new Set();
            for (let z = 0; z < f.depth; z++)
               for (let y = 0; y < f.height; y++)
                  for (let x = 0; x < f.width; x++) counts.add(Math.round(f.at(x, y, z)[0] * 100));
            check(counts.size === 1 && counts.has(want), label, `got ${[...counts].join(" / ")}`);
         }
      }
   }

   // ---- 2. Sums of real values ------------------------------------------------
   // #S1 holds C (SIGNED x: -0.8 … 0.8). A window sum at each cell, per bound.

   {
      const xs = [-0.8, -0.4, 0, 0.4, 0.8];
      const expect = (bound) => xs.map((_, i) => {
         let s = 0;
         for (const d of [-1, 0, 1]) {
            const j = i + d;
            if (j >= 0 && j < 5) s += xs[j];
            else if (bound === "WRAP") s += xs[(j + 5) % 5];
            else if (bound === "CLAMP") s += xs[Math.min(4, Math.max(0, j))];
            // ZERO: contributes 0
         }
         return s;
      });
      const lines = ["#S1 { dim = (5, 1); val_dom = REAL; run = C; }"];
      for (const bound of ["WRAP", "CLAMP", "ZERO"]) {
         lines.push(`#V_${bound} { dim = (5, 1); val_dom = REAL; bound = ${bound}; run = #.SUM((-1),(1)){V}; set = C; }`);
      }
      const { fields } = await runSketch(lines.join("\n"), { ticks: 2, read: ["V_WRAP", "V_CLAMP", "V_ZERO"] });
      for (const bound of ["WRAP", "CLAMP", "ZERO"]) {
         const got = Array.from({ length: 5 }, (_, i) => fields[`V_${bound}`].at(i)[0]);
         const want = expect(bound);
         check(got.every((v, i) => near(v, want[i])), `1D self SUM((-1),(1)){V} ${bound} = ${fmt(want)}`, `got ${fmt(got)}`);
      }
   }

   // ---- 3. z of a flat field ---------------------------------------------------
   // A flat field's z is the centre of its one layer, like y on a 1D field:
   // UNIT 0.5, SIGNED 0. Reading a volume bare from a flat field lands on the
   // volume's middle plane in both.

   {
      const { fields } = await runSketch(`
   #Z2u { dim = (4, 3); coord_dom = UNIT; run = C; }
   #Z2s { dim = (4, 3); coord_dom = SIGNED; run = C; }
   #Z1u { dim = (4, 1); coord_dom = UNIT; run = C; }
   #Vol { dim = (3, 4, 5); coord_dom = UNIT; run = C; }
   #Ru  { dim = (3, 4); coord_dom = UNIT; run = #Vol; }
   #Rs  { dim = (3, 4); coord_dom = SIGNED; run = #Vol; }
   `, { ticks: 3, read: ["Z2u", "Z2s", "Z1u", "Ru", "Rs"] });
      check(near(fields.Z2u.at(1, 1)[2], 0.5), "2D UNIT C.z = 0.5", `got ${fmt(fields.Z2u.at(1, 1))}`);
      check(near(fields.Z2s.at(1, 1)[2], 0), "2D SIGNED C.z = 0", `got ${fmt(fields.Z2s.at(1, 1))}`);
      check(near(fields.Z1u.at(1)[1], 0.5) && near(fields.Z1u.at(1)[2], 0.5), "1D UNIT C.y = C.z = 0.5", `got ${fmt(fields.Z1u.at(1))}`);
      check(near(fields.Ru.at(1, 1)[2], 0.5), "UNIT flat field reads a volume's middle plane", `got z ${fmt(fields.Ru.at(1, 1)[2])}`);
      check(near(fields.Rs.at(1, 1)[2], 0.5), "SIGNED flat field reads a volume's middle plane", `got z ${fmt(fields.Rs.at(1, 1)[2])}`);
   }

   // ---- 4. Bare numbers where a vec3 lands ------------------------------------

   {
      const { fields, rejected } = await runSketch(`
   #One  { dim = (3, 1); val_dom = REAL; run = 1; }
   #Neg  { dim = (3, 1); val_dom = REAL; run = -0.25; }
   #Body { dim = (3, 1); val_dom = REAL; run = #.SUM((-1),(1)){0.5}; }
   `, { ticks: 2, read: ["One", "Neg", "Body"] });
      check(!rejected.One && fmt(fields.One?.at(1)) === "1, 1, 1", "run = 1 is (1, 1, 1)", rejected.One?.[0] ?? fmt(fields.One?.at(1)));
      check(!rejected.Neg && fmt(fields.Neg?.at(1)) === "-0.25, -0.25, -0.25", "run = -0.25 is (-0.25, -0.25, -0.25)", rejected.Neg?.[0] ?? fmt(fields.Neg?.at(1)));
      check(!rejected.Body && fmt(fields.Body?.at(1)) === "1.5, 1.5, 1.5", "a reducer body of 0.5 sums per cell", rejected.Body?.[0] ?? fmt(fields.Body?.at(1)));
   }

   // ---- Reducers inside reducer bodies -------------------------------------------
   // Each reducer has its own V, and reads around the running cell.
   {
      const W = 5, H = 4;
      const at = (i, n) => -1 + (2 * (((i % n) + n) % n) + 1) / n;
      const A = (x, y) => at(x, W) + 2 * at(y, H);
      const B = (x, y) => at(x, W) * at(y, H);
      const near9 = (f) => [-1, 0, 1].flatMap((j) => [-1, 0, 1].map((i) => f(i, j)));
      const sum = (values) => values.reduce((a, b) => a + b, 0);
      const WINDOW = "((-1, -1), (1, 1))";
      const CASES = {
         same: [`#A.SUM${WINDOW}{ #A.SUM${WINDOW} }`,
            (x, y) => 9 * sum(near9((i, j) => A(x + i, y + j)))],
         ownV: [`#A.SUM${WINDOW}{ mlt(V, #B.SUM${WINDOW}{ mlt(V, V) }) }`,
            (x, y) => sum(near9((i, j) => A(x + i, y + j))) * sum(near9((i, j) => B(x + i, y + j) ** 2))],
         other: [`#A.SUM${WINDOW}{ mlt(V, #A.MAX${WINDOW}) }`,
            (x, y) => sum(near9((i, j) => A(x + i, y + j))) * Math.max(...near9((i, j) => A(x + i, y + j)))],
         three: [`#A.SUM${WINDOW}{ #B.SUM${WINDOW}{ add(V, #A.SUM${WINDOW}{ V }) } }`,
            (x, y) => 9 * (sum(near9((i, j) => B(x + i, y + j))) + 9 * sum(near9((i, j) => A(x + i, y + j))))],
      };
      const { fields } = await runSketch([
         `#A { dim = (${W}, ${H}); val_dom = REAL; run = add(C.x, mlt(C.y, 2)); }`,
         `#B { dim = (${W}, ${H}); val_dom = REAL; run = mlt(C.x, C.y); }`,
         ...Object.entries(CASES).map(([name, [run]]) => `#${name} { dim = (${W}, ${H}); val_dom = REAL; run = ${run}; }`),
      ].join("\n"), { read: Object.keys(CASES) });
      for (const [name, [, want]] of Object.entries(CASES)) {
         let off = 0;
         for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) off = Math.max(off, Math.abs(fields[name].at(x, y)[0] - want(x, y)));
         check(off < 1e-3, `nested reducers: ${name}`, `off by ${off}`);
      }
   }
}
