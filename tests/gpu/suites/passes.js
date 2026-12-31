/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/passes.js: step() in a trigger acts at once. Several of them
// are several passes within one tick, however the clock runs.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "step() in place: passes within a tick";

const T = 8;
const field = (name, props, dim = "(1, 1)") => `#${name} { dim = ${dim}; value_domain = REAL; ${props} }\n`;
const every = (body) => `@still(step == 0) { stop(#B); stop(#D); stop(#E); }\n@pass(step % 1 == 0) { ${body} }\n`;
const chain = field("A", "run = step;") + field("B", "set = 7; run = #A[0, 0];")
   + field("D", "set = 7; run = #B[0, 0];") + field("E", "set = 7; run = #D[0, 0];");
const ticks = (f) => Array.from({ length: T }, (_, i) => f(i));

// What cell 0 of a field holds after each tick.
const CASES = [
   ["one after the other: no lag in a chain", chain + every("step(#B); step(#D); step(#E);"), "E", ticks((i) => i)],
   ["backwards: each reads the state before", chain + every("step(#E); step(#D); step(#B);"), "E", ticks((i) => (i < 2 ? 7 : i - 2))],
   // The first step of a field that has not run shows its `set`.
   ["three times, by hand", field("A", "run = add(#, 1);") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A); step(#A); step(#A); }", "A", ticks((i) => 3 * (i + 1))],
   ["three times, by number", field("A", "run = add(#, 1);") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 3); }", "A", ticks((i) => 3 * (i + 1))],
   ["the field's step counts passes", field("A", "run = #.step;") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 3); }", "A", ticks((i) => 3 * (i + 1))],
   ["the global step does not", field("A", "run = step;") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 3); }", "A", ticks((i) => i)],
   ["a field that also runs by itself", field("A", "run = add(#, 1);") + "@go(step % 1 == 0) { step(#A); }", "A", ticks((i) => 2 * i + 1)],
   ["off its beat", field("A", "every = 4; run = add(#, 1);") + "@go(step % 4 == 1) { step(#A); }", "A", [0, 1, 1, 1, 2, 3, 3, 3]],
   ["set, then step", field("A", "set = 5; run = add(#, 1);") + "@off(step == 0) { stop(#A); }\n@go(step == 3) { step(#A, 4); set(#A); step(#A, 3); }", "A", [5, 5, 5, 7, 7, 7, 7, 7]],
   ["another field's step, pass by pass", field("A", "run = 1;") + field("B", "run = add(#, #A.step);") + "@off(step == 0) { stop(#A); stop(#B); }\n@go(step == 2) { step(#A); step(#B); step(#A); step(#B); step(#A); step(#B); }", "B", [0, 0, 6, 6, 6, 6, 6, 6]],
   // limit and loop
   ["limit: then it holds", field("A", "limit = 4; run = add(#, 1);"), "A", [0, 1, 2, 3, 3, 3, 3, 3]],
   ["limit counts steps, not ticks", field("A", "limit = 3; every = 2; run = add(#, 1);"), "A", [0, 0, 1, 1, 2, 2, 2, 2]],
   ["limit = 0 waits to be stepped", field("A", "limit = 0; set = 5; run = add(#, 1);") + "@go(step == 3) { step(#A, 3); }", "A", [5, 5, 5, 7, 7, 7, 7, 7]],
   ["limit = 0, no lag in a chain", field("A", "run = step;") + field("B", "limit = 0; run = #A;") + field("D", "limit = 0; run = #B;") + "@go(step % 1 == 0) { step(#B); step(#D); }", "D", ticks((i) => i)],
   ["three for each step of a slow field that has a limit", field("A", "every = 3; run = 1;") + field("B", "limit = 0; run = add(#, 1);") + "@go(#A.step % 1 == 0) { step(#B, 3); }", "B", [2, 2, 2, 5, 5, 5, 8, 8]],
   ["step() goes past the limit", field("A", "limit = 2; run = add(#, 1);") + "@go(step == 4) { step(#A, 3); }", "A", [0, 1, 1, 1, 4, 4, 4, 4]],
   ["run() does not lift it", field("A", "limit = 2; run = add(#, 1);") + "@go(step == 4) { run(#A); }", "A", [0, 1, 1, 1, 1, 1, 1, 1]],
   ["set() starts the count again", field("A", "limit = 3; run = add(#, 1);") + "@go(step == 4) { set(#A); }", "A", [0, 1, 2, 2, 0, 0, 1, 2]],
   ["loop", field("A", "limit = 3; loop = 1; set = 5; run = add(#, 1);"), "A", [5, 6, 7, 5, 6, 7, 5, 6]],
   ["loop = 0", field("A", "limit = 3; loop = 0; run = add(#, 1);"), "A", [0, 1, 2, 2, 2, 2, 2, 2]],
   ["loop: the step goes round", field("A", "limit = 3; loop = 1; run = #.step;"), "A", [0, 1, 2, 0, 1, 2, 0, 1]],
   ["loop through step()", field("A", "limit = 3; loop = 1; run = add(#, 1);") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 2); }", "A", [2, 1, 0, 2, 1, 0, 2, 1]],
   ["a trigger on each round", field("A", "limit = 3; loop = 1; run = 1;") + field("B", "limit = 0; run = add(#, 1);") + "@go(#A.step == 0) { step(#B); }", "B", [0, 0, 0, 1, 1, 1, 2, 2]],
   ["rounds within one tick", field("A", "limit = 3; loop = 1; run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#A); stop(#B); }\n@go(step == 1) { step(#A, 8); }\n@hit(#A.step == 0) { step(#B); }", "B", [1, 1, 2, 2, 2, 2, 2, 2]],
   // run(#A, rule)
   ["another rule from the next step on", "&ten = add(#, 10);" + field("A", "run = add(#, 1);") + "@go(step == 2) { run(#A, &ten); }", "A", [0, 1, 2, 12, 22, 32, 42, 52]],
   ["and back again", "&one = add(#, 1); &ten = add(#, 10);" + field("A", "run = &one;") + "@a(step % 4 == 1) { run(#A, &ten); }\n@b(step % 4 == 3) { run(#A, &one); }", "A", [0, 1, 11, 21, 22, 23, 33, 43]],
   ["resumes a stopped field", field("A", "run = add(#, 1);") + "@off(step == 1) { stop(#A); }\n@go(step == 4) { run(#A, add(#, 10)); }", "A", [0, 1, 1, 1, 1, 11, 21, 31]],
   ["run(#A) keeps the rule", field("A", "run = add(#, 1);") + "@go(step == 0) { run(#A, add(#, 10)); }\n@off(step == 2) { stop(#A); }\n@on(step == 4) { run(#A); }", "A", [0, 10, 20, 20, 20, 30, 40, 50]],
   ["set(#A) keeps the rule", field("A", "run = add(#, 1);") + "@go(step == 1) { run(#A, add(#, 10)); }\n@re(step == 3) { set(#A); }", "A", [0, 1, 11, 0, 0, 10, 20, 30]],
   ["with step(), pass by pass", field("A", "limit = 0; set = 1; run = add(#, 1);") + "@go(step == 0) { step(#A, 3); run(#A, mlt(#, 2)); step(#A, 2); run(#A, sub(#, 1)); step(#A); }", "A", ticks(() => 11)],
   ["a rule that reads a new field", field("A", "run = 1;") + field("B", "run = add(#, 5);") + "@go(step == 3) { run(#A, #B); }", "A", [0, 1, 1, 1, 15, 20, 25, 30]],
   ["#A.step of another field", field("A", "run = 1;") + field("B", "every = 2; run = 1;") + "@go(step == 3) { run(#A, #B.step); }", "A", [0, 1, 1, 1, 2, 2, 3, 3]],
   ["a field without a run waits for one", field("A", "set = 5;") + "@go(step == 2) { run(#A, add(#, 1)); }", "A", [5, 5, 5, 5, 6, 7, 8, 9]],
   ["chosen by the field's own data", field("A", "run = add(#, 1);") + "@up(#A[0, 0].x > 2.5) { run(#A, sub(#, 1)); }\n@down(#A[0, 0].x < 0.5) { run(#A, add(#, 1)); }", "A", [0, 1, 2, 3, 2, 1, 0, 1]],
   ["the same rule from two triggers", field("A", "run = 0;") + "@a(step == 1) { run(#A, add(#, 1)); }\n@b(step == 3) { run(#A, add(#,  1)); }", "A", [0, 0, 1, 2, 3, 4, 5, 6]],
   ["reducers in both rules", field("A", "run = add(#.MAX((-1, -1), (1, 1)), 1);") + "@go(step == 3) { run(#A, sub(#.MIN((-1, -1), (1, 1)), 1)); }", "A", [0, 1, 2, 3, 2, 1, 0, -1]],
   // A trigger on #A.step fires when #A steps, not while it waits.
   ["three for each step of a slow field", field("A", "every = 3; run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#B); }\n@go(#A.step % 1 == 0) { step(#B, 3); }", "B", [3, 3, 3, 6, 6, 6, 9, 9]],
   ["not while the other is stopped", field("A", "run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#B); }\n@hold(step == 2) { stop(#A); }\n@go(#A.step % 1 == 0) { step(#B); }", "B", [1, 2, 3, 3, 3, 3, 3, 3]],
   ["a field that is stepped by hand counts", field("A", "run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#A); stop(#B); }\n@one(step % 2 == 1) { step(#A); }\n@go(#A.step % 1 == 0) { step(#B); }", "B", [1, 1, 2, 2, 3, 3, 4, 4]],
   ["several steps at a time are tested as one range", field("A", "run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#A); stop(#B); }\n@many(step % 1 == 0) { step(#A, 4); }\n@go(#A.step % 10 == 0) { step(#B); }", "B", [1, 1, 1, 2, 2, 3, 3, 3]],
   ["no step is jumped over", field("A", "run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#A); stop(#B); }\n@many(step % 1 == 0) { step(#A, 4); }\n@go(#A.step == 10) { step(#B); }", "B", [0, 0, 0, 1, 1, 1, 1, 1]],
   ["reached again after a reset", field("A", "run = 1;") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#B); }\n@back(#A.step == 2) { set(#A); }\n@go(#A.step == 2) { step(#B); }", "B", [0, 0, 1, 1, 1, 2, 2, 2]],
   ["after a cell", field("A", "run = add(#, 1);") + field("B", "run = add(#, 1);") + "@off(step == 0) { stop(#B); }\n@go(#A[0, 0].x > 2.5) { step(#B, 5); }", "B", [0, 0, 0, 5, 5, 5, 5, 5]],
   ["in a field of three dimensions", field("A", "run = add(#, 1);", "(2, 2, 2)") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 2); }", "A", ticks((i) => 2 * (i + 1))],
   ["in an I32 field", "#A { dim = (1, 1); mode = I32; run = add(#, 0.03125); }\n@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 2); }", "A", ticks((i) => (i + 1) / 16)],
];

// #P draws a picture of #A, which counts in tenths. #N keeps the sum of what
// #P saw: with each pass its own drawing, 0.1 + 0.2 + 0.3 …
const PICTURE = (shape, trigger) => `${field("A", "run = add(#, 0.1);")}
~s { type = ${shape}; dim = (1, 1); scale = 9; color = (#A[0, 0].x, div(#A.step, 10), 0); }
^cam { position = (0, 0, 2); background = 0; }
#P { dim = (8, 8); value_domain = REAL; run = ^cam; }
#N { dim = (8, 8); value_domain = REAL; run = add(#, #P); }
@off(step == 0) { stop(#A); stop(#P); stop(#N); }
@go(step == 2) { ${trigger} }`;

export default async function passes(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const engine = async (source, options = {}) => {
      const u = new Utomata({ device, ...options });
      await u.init();
      const found = problems(u.compile(source, { set: true }));
      if (found.length) check("compiles", false, found[0].message);
      await u.whenCompiled();
      u.setOutput("read", { format: "BIN", onData() {} });
      return u;
   };
   const cell = async (u, name, at = 0) => [...[await u.emit("read", `#${name}`, {})].flat()[0].values.slice(4 * at, 4 * at + 3)];

   const WAYS = {
      "a batch": async (u, after) => { for (let i = 0; i < T; i++) { await u.runBatch({ ticks: 1 }); await after(); } },
      "single steps": async (u, after) => { for (let i = 0; i < T; i++) { await u.stepOnce(); await after(); } },
      "a host's clock": async (u, after) => {
         const { scheduler } = u._core;
         u.play();
         let time = 1;
         u.tick(time);   // starts counting
         for (let i = 0; i < T; i++) {
            u.tick(time += 1000 / 60 + 0.01);
            for (let k = 0; k < 500 && scheduler._settling; k++) await new Promise((r) => setTimeout(r, 1));
            await after();
         }
      },
   };

   for (const [label, source, name, want] of CASES) {
      for (const [way, go] of Object.entries(WAYS)) {
         const u = await engine(source, way === "a host's clock" ? { clock: "manual" } : {});
         const got = [];
         await go(u, async () => got.push((await cell(u, name))[0]));
         check(`${label}, ${way}`, got.join() === want.join(), `${got}, not ${want}`);
         u.destroy();
      }
      // One batch of many ticks submits them without waiting for each.
      const u = await engine(source);
      await u.runBatch({ ticks: T });
      const got = (await cell(u, name))[0];
      check(`${label}, all ticks in one batch`, got === want[T - 1], `${got}, not ${want[T - 1]}`);
      u.destroy();
   }

   // Several ticks in one frame, each with its passes.
   {
      const u = await engine(field("A", "run = add(#, step);") + "@off(step == 0) { stop(#A); }\n@go(step % 1 == 0) { step(#A, 2); }", { clock: "manual" });
      u.setRate(240);
      u.play();
      for (let i = 0; i < 8; i++) u.tick(i * 1000 / 60 + 1);
      const t = u._core.scheduler.tick;
      const got = (await cell(u, "A"))[0];
      check("many ticks in one frame", t > 20 && got === t * (t + 1), `${got} after ${t}`);
      u.destroy();
   }

   // Every pass draws the picture as it is then, values and steps.
   for (const shape of ["SURFACE", "INSTANCE"]) {
      for (const way of ["a batch", "single steps"]) {
         const u = await engine(PICTURE(shape, "step(#A); step(#P); step(#N); step(#A); step(#P); step(#N); step(#A); step(#P); step(#N);"));
         await WAYS[way](u, async () => {});
         const [value, step] = await cell(u, "N", 36);
         check(`a picture for each pass, ${shape}, ${way}`, Math.abs(value - 0.6) < 0.02 && Math.abs(step - 0.6) < 0.02, `value ${value}, step ${step}`);
         u.destroy();
      }
   }

   // Uniform buffers go back to the pool: a long run does not collect them.
   {
      const u = await engine(field("A", "run = add(#, 1);") + "@go(step % 1 == 0) { step(#A, 5); }");
      await u.runBatch({ ticks: 50 });
      const pool = u.getField("A")._runtime._simBuffers.length;
      check("buffers are used again", pool >= 5 && pool <= 6, `${pool}`);
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
