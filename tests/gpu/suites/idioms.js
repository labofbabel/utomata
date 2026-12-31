/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/idioms.js — the recipes of the manual's Idioms page do what it says.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "idioms";

export default async function idiomsSuite({ check }) {
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   const start = async (source, ticks = 4) => {
      const errors = problems(u.compile(source, { set: true })).filter((e) => !/nothing feeds/.test(e.message)).map((e) => e.message).join();
      await u.whenCompiled();
      if (ticks) await u.runBatch({ ticks });
      check(!errors, `compiles: ${source.trim().slice(0, 40).replaceAll("\n", " ")}`, errors);
   };
   const read = (name, format = "BIN") => u.read(`#${name}`, format, { print: false });

   // A smaller copy: each window is one block, no cell twice.
   for (const [k, lo, hi] of [[2, -1, 0], [3, -1, 1], [4, -2, 1], [8, -4, 3], [16, -8, 7]]) {
      const n = 5;
      await start(`#big { dim = (${n * k}, ${n * k}); set = rand(3); } #small { dim = (${n}, ${n}); value_domain = REAL; run = #big.AVG((${lo}, ${lo}), (${hi}, ${hi})); }`);
      const { values: big } = await read("big"), { values: small } = await read("small");
      let off = 0;
      for (let i = 0; i < n * n; i++) {
         let sum = 0;
         for (let j = 0; j < k * k; j++) sum += big[((Math.floor(i / n) * k + Math.floor(j / k)) * n * k + (i % n) * k + j % k) * 4];
         off = Math.max(off, Math.abs(sum / k / k - small[i * 4]));
      }
      check(off < 1e-6, `${k} times smaller: each cell is the average of its block`, off);
   }
   await start("#big { dim = (8, 8, 8); set = rand(3); } #small { dim = (4, 4, 4); value_domain = REAL; run = #big.SUM((-1, -1, -1), (0, 0, 0)); } #all { dim = 1; value_domain = REAL; run = #big.SUM[-1, 1]; } #sum { dim = 1; value_domain = REAL; run = #small.SUM[-1, 1]; }", 6);
   check(Math.abs((await read("all")).values[0] - (await read("sum")).values[0]) < 1e-3, "in 3D too");

   // One number in two hops, and in the step it belongs to.
   const HOPS = (limit) => `#A { dim = (64, 64); set = rand(1); value_domain = REAL; run = mlt(#, 1.1); }
      #small { dim = (8, 8); value_domain = REAL; ${limit} run = #A.AVG((-4, -4), (3, 3)); }
      #mean { dim = 1; value_domain = REAL; ${limit} run = #small.AVG[-1, 1]; }`;
   const mean = async () => { const { values } = await read("A"); let s = 0; for (let i = 0; i < values.length; i += 4) s += values[i]; return s / (values.length / 4); };
   for (const [what, source, late] of [["two hops, two steps late", HOPS(""), 2], ["in the same step, with a trigger", `${HOPS("limit = 0;")}\n@now(step % 1 == 0) { step(#small); step(#mean); }`, 0]]) {
      await start(source, 12);
      const [want, got] = [await mean() / 1.1 ** late, (await read("mean")).values[0]];
      check(Math.abs(got / want - 1) < 1e-5, what, `${got}, not ${want}`);
   }

   // A number for every cell, and back.
   for (const [w, h] of [[7, 5], [1, 9], [1000, 600]]) {
      await start(`&number = add(idx(C).x, mlt(idx(C).y, #.dim.x));
         &cell = (mod(#A.x, #A.dim.x), dom_idx(#A.x, #A.dim.x), 0);
         #A { dim = (${w}, ${h}); value_domain = REAL; run = &number; }
         #back { dim = (${w}, ${h}); value_domain = REAL; run = sub(&cell, idx(C)).xy; }
         #there { dim = (${w}, ${h}); value_domain = REAL; run = sub(#A[xdi(&cell, #A.dim)], #A); }`);
      check((await read("A")).values.every((v, i) => i % 4 || v === i / 4), `(${w}, ${h}): cells are counted row by row`);
      for (const name of ["back", "there"]) check((await read(name)).values.every((v, i) => i % 4 === 3 || v === 0), `(${w}, ${h}): ${name} again`);
   }

   // From a saved field, or from random cells without one; then it goes on as if it never stopped.
   for (const mode of ["U8", "F16", "F32", "I32"]) {
      for (const format of ["BIN", "JSONL"]) {
         u.deleteStream("saved");
         await start(`#A { dim = (32, 32); mode = ${mode}; value_domain = UNIT; set = pick(lrg(<saved>.dim.x, 1), rand(1), <saved>); run = mod(add(mlt(#.AVG((-1, -1), (1, 1)), 1.7), 0.13), 1); }`, 21);
         const half = await read("A", format);
         await u.runBatch({ ticks: 20 });
         const { values: want } = await read("A");
         u.setStreamData("saved", format === "BIN" ? half.bytes : JSON.parse(JSON.stringify(half.value)));
         await u.whenCompiled();
         u.reset();
         await u.runBatch({ ticks: 21 });
         const { values: got } = await read("A");
         check(new Set(want).size > 100 && got.every((v, i) => v === want[i]), `${mode} from ${format}: goes on as if it never stopped`);
      }
   }
   u.destroy();
}
