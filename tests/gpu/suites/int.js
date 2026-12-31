/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/int.js: an I32 field gives the same answers as F32 for
// counters (`step`, `dim`) and for sums too large for one 32-bit word. Also:
// init() twice, and destroy() during a batch.
//
// An I32 field stores values within -1..1, so larger results are scaled down
// inside the expression.

import { Utomata } from "../../../src/index.js";
import { fmt, gpuDevice, near, runSketch } from "../harness.js";

const near3 = (a, b, eps) => a.every((v, i) => near(v, b[i], eps));
const isI32 = (wgsl) => /texture_storage_2d<rgba32sint/.test(wgsl ?? "");

export const title = "I32 values, init and destroy";

export default async function ({ check }) {
   const field = (mode, run, dim = "(8, 4)") => `#A { dim = ${dim}; mode = ${mode}; val_dom = SIGNED; set = 0; run = ${run}; }`;

   // The last of 4 ticks computes with step = 3.
   const COUNTERS = [
      ["div(step, 4)", [0.75, 0.75, 0.75]],
      ["mlt(add(step, C), 0)", [0, 0, 0]],
      ["mlt(step, 0.1)", [0.3, 0.3, 0.3]],
      ["eql(step, 3)", [1, 1, 1]],
      ["lrg(mod(step, 2), 0.5)", [1, 1, 1]],
      ["mlt(dom_phs(add(step, 1000), 41), 0.01)", [0.19, 0.19, 0.19]],
      ["mlt(dom_idx(step, 2), 0.5)", [0.5, 0.5, 0.5]],
      ["mlt(dom_del(1, step, 5), 0.1)", [0.2, 0.2, 0.2]],
      ["fof(step, 6)", [0.5, 0.5, 0.5]],
      ["mlt(#.step, 0.25)", [0.75, 0.75, 0.75]],
      ["div(#.dim, 10)", [0.8, 0.4, 0.1]],
      ["div(1, #.dim)", [0.125, 0.25, 1]],
      ["add(mlt(step, 0.1), 0.5)", [0.8, 0.8, 0.8]],
      ["add(#A, div(1, #.dim.x))", [0.375, 0.375, 0.375]],
      ["mlt(mod(add(step, 100000), 7), 0.1)", [0.1, 0.1, 0.1].map((v) => v * ((100003 % 7)))],
      ["mlt((step, #.dim.y, 2), 0.1)", [0.3, 0.4, 0.2]],
      ["#A(eql(step, 99))", [0, 0, 0]],
      ["min(40000, 1)", [1, 1, 1]],
   ];
   for (const [expr, want] of COUNTERS) {
      for (const mode of ["F32", "I32"]) {
         const { fields, rejected, wgsl } = await runSketch(field(mode, expr), { ticks: 4, read: ["A"] });
         const got = fields.A?.at(1, 1);
         check(Boolean(got) && isI32(wgsl.A) === (mode === "I32") && near3(got, want, 1e-4), `${mode} ${expr}`, rejected.A?.[0] ?? `got ${fmt(got)}, want ${fmt(want)}`);
      }
   }

   // Sums past 2^31 (32768 cells of 1), negative and large values, an uneven average.
   const SOURCES = [
      ["(0.5, -0.5, 1)", 1, [0.5, -0.5, 1]],
      ["(1, -1, 0.0125)", 100, [100, -100, 1.25]],
      ["(1, -1, 0)", 30000, [30000, -30000, 0]],
      ["mod(idx(C).x, 2)", 1, [0.5, 0.5, 0.5]],
   ];
   for (const [src, k, avg] of SOURCES) {
      const { fields, rejected, wgsl } = await runSketch(
         `#B { dim = (256, 256); mode = I32; val_dom = SIGNED; set = ${src}; run = ${src}; }
#A { dim = (1, 1); mode = I32; val_dom = SIGNED; set = 0; run = div(#B.AVG[(-1, -1), (1, 1)]{mlt(V, ${k})}, ${k}); }
#S { dim = (1, 1); mode = I32; val_dom = SIGNED; set = 0; run = div(#B.SUM[(-1, -1), (1, 1)]{mlt(V, ${k})}, 32768); }`,
         { ticks: 3, read: ["A", "S"] });
      const got = fields.A?.at(0), want = avg.map((v) => v / k);
      check(Boolean(got) && isI32(wgsl.A) && near3(got, want, 1e-4), `I32 AVG over 65536 cells of ${src} * ${k}`, rejected.A?.[0] ?? `got ${fmt(got)}, want ${fmt(want)}`);
      const sum = avg.map((v) => Math.max(-1, Math.min(1, v * 2)));
      const s = fields.S?.at(0);
      check(Boolean(s) && isI32(wgsl.S) && near3(s, sum, 1e-4), `I32 SUM stops at the end of its range, ${src}`, rejected.S?.[0] ?? `got ${fmt(s)}, want ${fmt(sum)}`);
   }

   const u = new Utomata({ device: await gpuDevice() });
   const first = u.init();
   check(await first === await u.init(), "init() twice gives the same result", "a second setup ran");
   u.compile("#A { dim = (8, 8); run = 1; }", { set: true });
   await u.whenCompiled();
   const batch = u.runBatch({ ticks: 5000 });
   setTimeout(() => u.destroy(), 5);
   const r = await batch.catch((err) => ({ threw: err.message }));
   check(r.destroyed === true && r.ok === false && r.ticks < 5000, "destroy() during a batch ends it cleanly", JSON.stringify(r));
}
