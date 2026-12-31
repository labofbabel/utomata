/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */


// tests/gpu/suites/whole-numbers.js: mod, dom_idx and dom_phs are exact on whole
// numbers. A GPU division can fall just short, and mod(41, 41) was 41.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Whole numbers: mod, dom_idx, dom_phs";

const N = 1000;
const X = "idx(C).x";
const Y = "add(idx(C).y, 1).x";
const wrap = (k, n) => ((k % n) + n) % n;

// [label, expression, value at k = 0..N-1, row n = 1..N]
const CASES = [
   ["mod(k, n)", `mod(${X}, ${Y})`, (k, n) => k % n],
   ["mod(-k, n) keeps the sign", `mod(mlt(${X}, -1), ${Y})`, (k, n) => -(k % n)],
   ["mod(k, -n)", `mod(${X}, mlt(${Y}, -1))`, (k, n) => k % n],
   ["dom_phs(k, n)", `dom_phs(${X}, ${Y})`, (k, n) => k % n],
   ["dom_phs(-k, n)", `dom_phs(mlt(${X}, -1), ${Y})`, (k, n) => wrap(-k, n)],
   ["dom_phs(-k, -n)", `dom_phs(mlt(${X}, -1), mlt(${Y}, -1))`, (k, n) => -(k % n)],
   ["dom_idx(k, n)", `dom_idx(${X}, ${Y})`, (k, n) => Math.floor(k / n)],
   ["dom_idx(-k, n)", `dom_idx(mlt(${X}, -1), ${Y})`, (k, n) => Math.floor(-k / n)],
   ...[3, 41, 47, 60, 97, 107].map((m) => [`mod(k, ${m}) up to a million`, `mod(add(${X}, mlt(idx(C).y, ${N})).x, ${m})`, (k, n) => (k + (n - 1) * N) % m]),
];

export default async function wholeNumbers(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   u.setOutput("read", { format: "RAW", onData() {} });

   const values = async (expression) => {
      const found = problems(u.compile(`#A { dim = (${N}, ${N}); value_domain = REAL; run = ${expression}; }`, { set: true }));
      if (found.length) throw new Error(found[0].message);
      await u.whenCompiled();
      await u.runBatch({ ticks: 2 });
      return [await u.emit("read", "#A", {})].flat()[0].values;
   };

   for (const [label, expression, want] of CASES) {
      const got = await values(expression);
      let wrong = 0, first = "";
      for (let y = 0; y < N; y++) {
         for (let k = 0; k < N; k++) {
            const value = got[4 * (y * N + k)];
            if (value === want(k, y + 1) || value === 0 && want(k, y + 1) === 0) continue;
            if (!wrong++) first = `k = ${k}, n = ${y + 1}: ${value}, not ${want(k, y + 1)}`;
         }
      }
      check(label, wrong === 0, `${wrong} wrong, first ${first}`);
   }

   // Fractions: always below n, and k = index * n + rest.
   const span = `mlt(${Y}, 0.1)`;
   const at = `mlt(sub(${X}, 500), 0.1)`;
   for (const [label, expression, ok] of [
      ["mod of fractions stays below n", `sub(abs(mod(${at}, ${span})), ${span})`, (v) => v < 0],
      ["dom_phs of fractions is in [0, n)", `add(sml(dom_phs(${at}, ${span}), 0), sub(1, sml(sub(dom_phs(${at}, ${span}), ${span}), 0.0001)))`, (v) => v === 0],
      ["index and rest belong together", `sub(add(mlt(dom_idx(${at}, ${span}), ${span}), dom_phs(${at}, ${span})), ${at})`, (v) => Math.abs(v) < 1e-4],
   ]) {
      const got = await values(expression);
      let wrong = 0, first = "";
      for (let i = 0; i < N * N; i++) if (!ok(got[4 * i])) if (!wrong++) first = `k = ${i % N}, n = ${Math.floor(i / N) + 1}: ${got[4 * i]}`;
      check(label, wrong === 0, `${wrong} wrong, first ${first}`);
   }
   u.destroy();
}
