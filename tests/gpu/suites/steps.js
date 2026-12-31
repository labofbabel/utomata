/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/steps.js: `#A.step` read outside #A. It must be the step #A
// is on, whatever moves #A and in whatever order the fields are written.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "#A.step in other fields";

const T = 24;
const cell = (name, props) => `#${name} { dim = (1, 1); value_domain = REAL; ${props} }`;
const log = (name, value) => `#${name} { dim = (${T}, 1); value_domain = REAL; run = pick(eql(idx(C).x, step), #${name}, ${value}); }`;

// #A's step on each tick: every third, reset at 9, stopped at 14, one by hand at 18.
const FIELDS = [cell("A", "every = 3; run = add(#A[0, 0], 1);"), log("H", "(#A.step, #.step, step)")];
const TRIGGERS = `
@reset(step == 9) { set(#A); }
@hold(step == 14) { stop(#A); }
@one(step == 18) { step(#A); }
`;
//             0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
const WANT = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

export default async function steps(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const engine = async (source, options = {}) => {
      const u = new Utomata({ device, ...options });
      await u.init();
      const found = problems(u.compile(source, { set: true })).filter((m) => m.severity === "error");
      if (found.length) check("compiles", false, found[0].message);
      await u.whenCompiled();
      u.setOutput("read", { format: "BIN", onData() {} });
      return u;
   };
   const read = async (u, name) => [...[await u.emit("read", `#${name}`, {})].flat()[0].values];
   const channel = (values, c) => values.filter((_, i) => i % 4 === c);

   for (const [order, fields] of [["#A first", FIELDS], ["#A last", [...FIELDS].reverse()]]) {
      for (const way of ["a batch", "single steps"]) {
         const u = await engine(fields.join("\n") + TRIGGERS);
         if (way === "a batch") await u.runBatch({ ticks: T });
         else for (let i = 0; i < T; i++) await u.stepOnce();
         const got = await read(u, "H");
         check(`every, set, stop and step, ${order}, ${way}`, channel(got, 0).join() === WANT.join(), channel(got, 0).join());
         check(`the field's own step and the clock, ${order}, ${way}`,
            [1, 2].every((c) => channel(got, c).every((v, i) => v === i)), channel(got, 1).join());
         u.destroy();
      }
   }

   // More steps than one vec4 holds, each field with its own.
   {
      const names = ["A", "B", "D", "E", "F", "G"];
      const u = await engine(names.map((n, i) => cell(n, `every = ${i + 1}; run = 1;`)).join("\n")
         + `\n${cell("S", "run = (#A.step, #B.step, #D.step);")}\n${cell("R", "run = (#E.step, #F.step, #G.step);")}`
         + `\n${cell("Q", `run = add(${names.map((n) => `#${n}.step`).join(", ")});`)}`);
      await u.runBatch({ ticks: 21 });
      const got = [...(await read(u, "S")).slice(0, 3), ...(await read(u, "R")).slice(0, 3)];
      check("six fields", got.join() === "20,10,6,5,4,3", got.join());
      check("six in one expression", (await read(u, "Q"))[0] === 48, `${(await read(u, "Q"))[0]}`);
      // Fewer again: the kernel must follow the edit.
      u.compile(`${cell("A", "every = 2; run = 1;")}\n${cell("Q", "run = #A.step;")}`, { set: true });
      await u.whenCompiled();
      await u.runBatch({ ticks: 7 });
      check("after an edit", (await read(u, "Q"))[0] === 3, `${(await read(u, "Q"))[0]}`);
      u.destroy();
   }

   const A = cell("A", "every = 4; run = 1;");
   for (const [label, field, want] of [
      ["in a reducer", cell("B", "run = #A.SUM(0, 0){ #A.step };"), 5],
      ["in a lattice", cell("B", "run = LATT.MAX[C]{ #A.step };"), 5],
      ["in a field of three dimensions", "#B { dim = (2, 2, 2); value_domain = REAL; run = #A.step; }", 5],
      ["in an I32 field", "#B { dim = (1, 1); mode = I32; value_domain = REAL; run = #A.step; }", 5],
      ["as a coordinate", "#D { dim = (8, 1); value_domain = REAL; set = idx(C); }\n" + cell("B", "run = #D[xdi(#A.step).x, 0];").replace("(1, 1)", "(8, 1)"), 5],
   ]) {
      const u = await engine(`${A}\n${field}`);
      await u.runBatch({ ticks: 21 });
      const got = (await read(u, "B"))[0];
      check(label, got === want, `${got}, not ${want}`);
      u.destroy();
   }

   // `set` runs before the first tick; after a reset it must not see the old step.
   {
      const u = await engine(`${cell("B", "set = #A.step;")}\n${A}`);
      await u.runBatch({ ticks: 21 });
      u.reset();
      const got = (await read(u, "B"))[0];
      check("in set, after a reset", got === 0, `${got}`);
      u.destroy();
   }

   // A picture drawn within a step shows #A as of the step before, whatever the order.
   for (const order of ["ABV", "VBA"]) {
      const part = {
         A: cell("A", "every = 4; run = add(#A[0, 0], 1);"), B: cell("B", "run = 1;"),
         V: "#V { dim = (8, 8); value_domain = REAL; run = mlt(^cam, 20); }",
      };
      const u = await engine([...order].map((k) => part[k]).join("\n")
         + "\n~s { scale = 9; color = (div(#A.step, 20), div(#A[0, 0].x, 20), 0); }\n^cam { position = (0, 0, 2); }");
      await u.runBatch({ ticks: 21 });
      const [step, value] = (await read(u, "V")).slice(4 * 36);
      check(`in a picture, fields written ${order}`, Math.abs(step - 4) < 0.05 && Math.abs(value - 4) < 0.05, `step ${step}, value ${value}`);
      u.destroy();
   }

   // A frame runs a step and then draws the canvas, with the same formations.
   // What a field sees of them must not depend on the canvas being drawn.
   for (const type of ["SURFACE", "INSTANCE"]) {
      const seen = {};
      for (const canvas of [false, true]) {
         const u = await engine(`${cell("A", "run = step;")}
~s { type = ${type}; dim = (4, 4); color = (div(step, 50), div(#A.step, 50), mlt(sub(step, #A[0, 0].x), 0.1)); }
^cam { position = (0, 0, 2); background = 0; }
#V { dim = (8, 8); value_domain = REAL; run = ^cam; }`, { clock: "manual" });
         const target = device.createTexture({ size: [8, 8], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
         const colorView = target.createView();
         u._core.renderer = { render: (encoder) => u.getViewport("cam").render(encoder, 0, { colorView, targetWidth: 8, targetHeight: 8 }) };
         u._core.renderEnabled = canvas;
         u.play();
         seen[canvas] = [];
         for (let frame = 0; frame < 12; frame++) {
            u.tick(frame * 1000 / 60 + 1);
            await device.queue.onSubmittedWorkDone();
            const at = u.getField("V").step;
            seen[canvas].push(`${at}: ${(await read(u, "V")).slice(4 * 36, 4 * 36 + 3).map((v) => v.toFixed(3))}`);
         }
         u._core.renderer = null;
         u.destroy();
         target.destroy();
      }
      const [off, on] = [seen[false], seen[true]];
      check(`${type}: a field sees the same with the canvas drawing`, new Set(on).size > 5 && on.join() === off.join(),
         `canvas on: ${on.join(" | ")}\n  off: ${off.join(" | ")}`);
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
