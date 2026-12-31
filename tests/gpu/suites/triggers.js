/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/triggers.js: a trigger on a cell acts between the tick whose
// value it saw and the next one, however the clock runs.

import { Utomata } from "../../../src/index.js";
import { gpuDevice } from "../harness.js";

export const title = "Cell triggers: on the exact tick, every time";

// #N counts 0, 1, 2 … and must stop on 25; #A must start over on 10,
// which #L, the largest value it saw one tick later, then never sees.
const SOURCE = `
#A { dim = (1, 1); value_domain = REAL; run = add(#A[0, 0], 1); }
#L { dim = (1, 1); value_domain = REAL; run = max(#L[0, 0], #A[0, 0]); }
#N { dim = (1, 1); value_domain = REAL; run = add(#N[0, 0], 1); }
@wrap(#A[0, 0].x > 9.5) { set(#A); }
@stop(#N[0, 0].x > 24.5) { stop(#N); }
`;

export default async function triggers(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const engine = async (source, options = {}) => {
      const u = new Utomata({ device, ...options });
      await u.init();
      u.compile(source, { set: true });
      await u.whenCompiled();
      u.setOutput("read", { format: "BIN", onData() {} });
      return u;
   };
   const read = async (u, name) => [await u.emit("read", `#${name}`, {})].flat()[0].values[0];
   const wait = (ms) => new Promise((r) => setTimeout(r, ms));

   /** Until `n` steps have run; a page in the background gets few frames. */
   const steps = async (u, n) => {
      for (let i = 0; i < 200 && u._core.scheduler.tick < n; i++) await wait(50);
   };

   const run = {
      "a batch": async () => {
         const u = await engine(SOURCE);
         await u.runBatch({ ticks: 60 });
         return u;
      },
      "single steps": async () => {
         const u = await engine(SOURCE);
         for (let i = 0; i < 60; i++) await u.stepOnce();
         return u;
      },
      "the clock, one step per frame": async () => {
         const u = await engine(SOURCE, { clock: "auto" });
         u.setRate(60);
         u.start();
         await steps(u, 60);
         u.pause();
         await wait(80);
         return u;
      },
      "the clock, many steps per frame": async () => {
         const u = await engine(SOURCE, { clock: "auto" });
         u.setRate(400);
         u.start();
         await steps(u, 60);
         u.pause();
         await wait(80);
         return u;
      },
      "a host's clock": async () => {
         const u = await engine(SOURCE, { clock: "manual" });
         u.start();
         for (let i = 0; i < 90; i++) { u.tick(i * 17); await wait(17); }
         u.pause();
         await wait(80);
         return u;
      },
   };

   const batch = [];
   for (const [label, go] of Object.entries(run)) {
      const u = await go();
      const got = [await read(u, "L"), await read(u, "N"), await read(u, "A")];
      if (batch.length < 2) batch.push(got[2]);
      check(`${label}: wraps on 10, stops on 25`, got[0] === 9 && got[1] === 25, `largest #A ${got[0]}, #N ${got[1]}, ${u.getStep?.() ?? ""}`);
      u.destroy();
   }
   check("a batch and single steps end alike", batch[0] === batch[1], batch.join());

   {
      const u = await engine(SOURCE);
      for (let i = 0; i < 3; i++) {
         u.reset();
         await u.runBatch({ ticks: 8 });
      }
      check("a reset starts the triggers afresh", (await read(u, "N")) === 7, `${await read(u, "N")}`);
      u.destroy();
   }

   // Steps that share a frame each read their own `step`.
   {
      const u = await engine("#S { dim = (1, 1); value_domain = REAL; run = add(#S[0, 0], step); }", { clock: "auto" });
      u.setRate(240);
      u.start();
      await steps(u, 60);
      u.pause();
      await wait(50);
      const t = u._core.scheduler.tick;
      const got = await read(u, "S");
      check("many steps in one frame each have their own step", got === t * (t + 1) / 2, `${got} after ${t}`);
      u.destroy();
   }

   // Every step of a run, not just its end: cell k of #H* keeps what it read on
   // step k. All ways of running must record the same.
   {
      const T = 60;
      const history = (name) => `#H${name} { dim = (${T}, 1); value_domain = REAL; run = pick(eql(idx(C).x, step), #H${name}, #${name}[0, 0]); }\n`;
      const count = (name, extra = "") => `#${name} { dim = (1, 1); value_domain = REAL; ${extra} run = add(#${name}[0, 0], 1); }\n`;
      const source = `${count("A") + count("N") + count("M") + count("Q") + count("E", "every = 3;")}
#P { dim = (1, 1); value_domain = REAL; run = eql(mod(step, 7), 3); }
${["A", "N", "M", "Q", "E"].map(history).join("")}
@wrap(#A[0, 0].x > 9.5) { set(#A); }
@stop(#A[0, 0].x > 4.5) { stop(#N); }
@go(#A[0, 0].x < 0.5) { run(#N); }
@pulse(#P[0, 0].x > 0.5) { set(#M); }
@slow(#E[0, 0].x > 5.5) { set(#E); }
@hold(step == 20) { stop(#Q); }
@one(#P[0, 0].x > 0.5) { step(#Q); }
`;
      const until = (u) => steps(u, T);
      const ways = {
         "a batch": (u) => u.runBatch({ ticks: T }),
         "single steps": async (u) => { for (let i = 0; i < T; i++) await u.stepOnce(); },
         "the clock at 60": async (u) => { u.setRate(60); u.start(); await until(u); },
         "the clock at 1000": async (u) => { u.setRate(1000); u.start(); await until(u); },
      };
      let first = null;
      for (const [label, go] of Object.entries(ways)) {
         const u = await engine(source, { clock: "auto" });
         await go(u);
         u.pause();
         await wait(80);
         const got = {};
         for (const name of ["A", "N", "M", "Q", "E"]) {
            const { values } = [await u.emit("read", `#H${name}`, {})].flat()[0];
            got[name] = Array.from({ length: T }, (_, i) => values[i * 4]);
         }
         u.destroy();
         if (!first) {
            first = got;
            // Reset after step 10 (value 10): step 11 is the seed, 12 the first run.
            check("set() acts before the next step", got.A.slice(9, 15).join() === "8,9,0,0,1,2", got.A.join());
            check("stop() and run() act before the next step", got.N.slice(4, 15).join() === "3,4,5,5,5,5,5,5,5,6,7", got.N.join());
            continue;
         }
         const wrong = Object.keys(got).filter((name) => got[name].join() !== first[name].join());
         check(`${label}: every step as in a batch`, wrong.length === 0, wrong.map((name) => `#${name} ${got[name].join()}`).join(" | "));
      }
   }

   // One trigger's action does not change what the next one tests.
   for (const batched of [true, false]) {
      const u = await engine(`#A { dim = (1, 1); value_domain = REAL; run = add(#A[0, 0], 1); }
#N { dim = (1, 1); value_domain = REAL; run = add(#N[0, 0], 1); }
@a(step == 5) { set(#A); }
@b(#A.step == 5) { stop(#N); }`);
      if (batched) await u.runBatch({ ticks: 12 });
      else for (let i = 0; i < 12; i++) await u.stepOnce();
      check(`conditions are tested before any action, ${batched ? "batch" : "single steps"}`, (await read(u, "N")) === 5, `#N ${await read(u, "N")}`);
      u.destroy();
   }

   {
      const u = await engine(`#A { dim = (1, 1); value_domain = REAL; set = (-1); run = add(#A[0, 0], 1); }
@w(#A[0, 0].x > 4.5) { emit(#A, k); set(#A); emit(#A, k); }`);
      const got = [];
      u.setOutput("k", { format: "BIN", onData: (p) => { got.push(p.values[0]); } });
      await u.runBatch({ ticks: 10 });
      check("emit, set, emit reads before and after", got.join() === "5,-1", got.join());
      u.destroy();
   }

   for (const [dim, at] of [["(1, 1)", "[0, 0]"], ["(1, 1)", "[0]"], ["(4, 1)", "[0.3, 0]"], ["(4, 4)", "[0.3, 0.3]"], ["(2, 2, 2)", "[0.5, 0.5, 0.5]"]]) {
      const u = await engine(`#A { dim = ${dim}; value_domain = REAL; set = (1, 2, 3); run = add(#A, 1); }
@e(step == 5) { emit(#A${at}.x, x); emit(#A${at}.z, z); emit(#A${at}, all); emit(#A${at}.y); }`);
      const got = {};
      for (const key of ["x", "z", "all"]) u.setOutput(key, { format: "JSONL", onData: (p) => { got[key] = p.samples[0].value; } });
      u.onSystemEvent("output.text", (e) => { got.y = e.value; });
      const { error } = await u.runBatch({ ticks: 10 }).catch((err) => ({ error: err.message })) ?? {};
      const [x, y, z] = got.all ?? [];
      check(`emit one channel of a cell, dim ${dim}, ${at}`, x > 1 && got.x === x && got.y === y && got.z === z, error?.message ?? error ?? JSON.stringify(got));
      u.destroy();
   }

   for (const [value, test, fires] of [["0.1", "> 0.1", false], ["0.1", "< 0.1", false], ["0.1", "> 0.09", true], ["-2", "< -1.5", true]]) {
      const u = await engine(`#A { dim = (1, 1); value_domain = REAL; set = (${value}); run = (${value}); }
#N { dim = (1, 1); value_domain = REAL; run = add(#N[0, 0], 1); }
@t(#A[0, 0].x ${test}) { stop(#N); }`);
      await u.runBatch({ ticks: 5 });
      check(`a cell of ${value} is ${fires ? "" : "not "}${test}`, ((await read(u, "N")) < 4) === fires, `#N ${await read(u, "N")}`);
      u.destroy();
   }

   {
      const u = await engine(SOURCE);
      u._core.reader.takeCells = async () => { throw new Error("test"); };
      const warn = console.warn;
      console.warn = () => {};
      const r = await u.runBatch({ ticks: 10 }).finally(() => { console.warn = warn; });
      check("a batch that cannot read its cells ends with an error", r.ok === false && r.ticks === 1 && Boolean(r.error), JSON.stringify(r));
      u.destroy();
   }

   // destroy() while a step is being submitted, or its cells read.
   {
      const thrown = [];
      const attempt = async (label, start, delay) => {
         const u = await engine(SOURCE);
         const work = Promise.resolve(start(u)).catch((err) => thrown.push(`${label}: ${err.message}`));
         for (let i = 0; i < delay; i++) await null;
         u.destroy();
         await work;
      };
      for (let delay = 0; delay < 8; delay++) {
         await attempt("stepOnce", (u) => u.stepOnce(), delay);
         await attempt("runBatch", (u) => u.runBatch({ ticks: 20 }), delay);
      }
      check("destroy() during a step or a batch is quiet", thrown.length === 0, thrown.join(" | "));
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
