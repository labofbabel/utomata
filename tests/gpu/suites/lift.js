/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/lift.js — a short value repeats its last number, wherever
// it is written: a = (a) = (a, a) = (a, a, a), and (a, b) = (a, b, b).

import { runSketch, near } from "../harness.js";

export const title = "one to three numbers";

const OUT = "dim = (8, 8, 8); value_domain = REAL;";
const PLACES = {
   "an expression": (v) => `#B { ${OUT} run = ${v}; }`,
   "an I32 field": (v) => `#B { dim = (8, 8, 8); mode = I32; value_domain = UNIT; run = ${v}; }`,
   "computed parts": (v) => `#B { ${OUT} run = ${v.replace(/0\.25/g, "add(0.25, mlt(step, 0))")}; }`,
   "vec()": (v) => `#B { ${OUT} run = vec${v.startsWith("(") ? v : `(${v})`}; }`,
   "a macro": (v) => `&m = ${v}; #B { ${OUT} run = &m; }`,
   "a uniform": (v) => `$u = ${v}; #B { ${OUT} run = $u; }`,
   "an offset": (v) => `#B { ${OUT} run = #A(mlt(${v}, 4)); }`,
   "an offset's parts": (v) => `#B { ${OUT} run = #A(${bare(v)}); }`,
   "a position": (v) => `#B { ${OUT} run = #A[${v}]; }`,
   "a position's parts": (v) => `#B { ${OUT} run = #A[${bare(v)}]; }`,
   "reducer bounds": (v) => `#B { ${OUT} run = #A.MAX[-1, ${v}]; }`,
   "noise": (v) => `#B { ${OUT} run = LATT[mlt(${v}, 9)]{ R }; }`,
};
const bare = (v) => (v.startsWith("(") ? v.slice(1, -1) : v);

export default async function liftSuite({ check }) {
   const read = async (source) => {
      const { fields, rejected } = await runSketch(`#A { ${OUT} set = idx(C); } ${source}`, { ticks: 3, read: ["B"] });
      return rejected.B ? null : fields.B.at(2, 3, 5);
   };
   for (const [place, make] of Object.entries(PLACES)) {
      const one = await read(make("(0.25, 0.25, 0.25)"));
      const two = await read(make("(0.25, 0.75, 0.75)"));
      const same = (got, want) => got && want && got.every((v, i) => near(v, want[i]));
      for (const v of ["0.25", "(0.25)", "(0.25, 0.25)"]) {
         const got = await read(make(v));
         check(same(got, one), `${place}: ${v}`, `${got} ≠ ${one}`);
      }
      const got = await read(make("(0.25, 0.75)"));
      check(same(got, two), `${place}: (0.25, 0.75)`, `${got} ≠ ${two}`);
   }
}
