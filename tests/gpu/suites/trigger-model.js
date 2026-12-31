/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/trigger-model.js: random programs of fields and triggers, run
// by the engine and by the small model below, which is the manual in code. After
// every tick both must hold the same values and steps, however the clock runs.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Triggers against a model: random programs";

const T = 24;
const PROGRAMS = 90;
const NAMES = ["A", "B", "D"];

function random(seed) {   // mulberry32
   let a = seed;
   const next = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
   };
   const int = (n) => Math.floor(next() * n);
   return { int, of: (list) => list[int(list.length)] };
}

const RULES = {
   count: { src: () => "add(#, 1)", run: (v) => v + 1 },
   read: { src: (o) => `#${o}[0, 0]`, run: (_, o) => o },
   mix: { src: (o) => `mod(add(#, #${o}[0, 0], 1), 64)`, run: (v, o) => (v + o + 1) % 64 },
   own: { src: () => "#.step", run: (_v, _o, step) => step },
   clock: { src: () => "step", run: (_v, _o, _s, tick) => tick },
};

function makeProgram(seed) {
   const r = random(seed);
   const fields = NAMES.map((name) => ({
      name, every: r.of([1, 1, 2, 3, 4]), limit: r.of([null, null, 0, 1, 3, 8]), loop: r.int(2) === 1, seed: r.int(5), rule: r.of(Object.keys(RULES)), other: r.of(NAMES),
   }));
   const triggers = Array.from({ length: 2 + r.int(5) }, (_, i) => {
      const kind = r.of(["at", "each", "fieldAt", "fieldEach", "fieldEach", "cell"]);
      const every = 1 + r.int(5);
      return {
         name: `t${i}`, kind, field: r.of(NAMES), every, phase: r.int(every), at: r.int(12),
         above: r.int(2) === 1, threshold: r.int(12) + 0.5,
         actions: Array.from({ length: 1 + r.int(4) }, () => {
            const verb = r.of(["step", "step", "step", "set", "run", "run", "stop"]);
            return { verb, field: r.of(NAMES), count: verb === "step" ? r.of([null, null, 2, 3, 7]) : null, rule: verb === "run" ? r.of([null, ...Object.keys(RULES)]) : null, other: r.of(NAMES) };
         }),
      };
   });
   return { fields, triggers };
}

function write({ fields, triggers }) {
   const test = {
      at: (t) => `step == ${t.at}`,
      each: (t) => `step % ${t.every} == ${t.phase}`,
      fieldAt: (t) => `#${t.field}.step == ${t.at}`,
      fieldEach: (t) => `#${t.field}.step % ${t.every} == ${t.phase}`,
      cell: (t) => `#${t.field}[0, 0].x ${t.above ? ">" : "<"} ${t.threshold}`,
   };
   // Cell k of a log keeps what it reads on tick k: the state after tick k - 1.
   const log = (name, of) => `#${name} { dim = (${T}, 1); value_domain = REAL; run = pick(eql(idx(C).x, step), #, (${NAMES.map(of).join(", ")})); }`;
   return [
      ...fields.map((f) => `#${f.name} { dim = (1, 1); value_domain = REAL; every = ${f.every};${f.limit === null ? "" : ` limit = ${f.limit}; loop = ${f.loop && f.limit ? 1 : 0};`} set = ${f.seed}; run = ${RULES[f.rule].src(f.other)}; }`),
      log("Values", (n) => `#${n}[0, 0].x`),
      log("Steps", (n) => `#${n}.step.x`),
      ...triggers.map((t) => `@${t.name}(${test[t.kind](t)}) { ${t.actions.map(({ verb, field, count, rule, other }) => `${verb}(#${field}${count ? `, ${count}` : rule ? `, ${RULES[rule].src(other)}` : ""});`).join(" ")} }`),
   ].join("\n");
}

/** What the logs must hold. */
function model({ fields, triggers }) {
   const state = new Map(fields.map((f) => [f.name, { ...f, value: f.seed, step: 0, started: false, stopped: false, reached: [] }]));
   const was = new Map();
   const values = [], steps = [];

   const next = (f) => {
      const step = f.started ? f.step + 1 : 0;
      return f.limit && f.loop && step >= f.limit ? 0 : step;
   };
   const advance = (list, tick) => {
      const results = list.map((f) => {
         const step = next(f);
         return [step, step === 0 ? f.seed : RULES[f.rule].run(f.value, state.get(f.other).value, step, tick)];
      });
      list.forEach((f, i) => {
         [f.step, f.value] = results[i];
         f.started = true;
         f.reached.push(f.step);
      });
   };

   for (let tick = 0; tick < T; tick++) {
      const all = [...state.values()];
      const due = all.filter((f) => !f.stopped && tick % f.every === 0 && (f.limit === null || next(f) < f.limit));
      values.push(all.map((f) => f.value));
      steps.push(all.map((f) => (due.includes(f) ? next(f) : f.step)));
      advance(due, tick);

      const firing = triggers.filter((t) => {
         const f = state.get(t.field);
         switch (t.kind) {
            case "at": return tick === t.at;
            case "each": return tick % t.every === t.phase;
            case "fieldAt": return f.reached.includes(t.at);
            case "fieldEach": return f.reached.some((s) => s % t.every === t.phase);
            default: {
               const now = t.above ? f.value > t.threshold : f.value < t.threshold;
               const before = was.get(t.name) ?? false;
               was.set(t.name, now);
               return now && !before;
            }
         }
      });
      for (const f of all) f.reached = [];

      for (const { verb, field, count, rule, other } of firing.flatMap((t) => t.actions)) {
         const f = state.get(field);
         if (verb === "stop") f.stopped = true;
         else if (verb === "run") Object.assign(f, { stopped: false }, rule && { rule, other });
         else if (verb === "set") Object.assign(f, { value: f.seed, step: 0, started: false, reached: [] });
         else for (let i = 0; i < (count ?? 1); i++) advance([f], tick);
      }
   }
   return { values, steps };
}

export default async function triggerModel(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const settled = async (u) => {
      for (let i = 0; i < 1000 && u._core.scheduler._settling; i++) await new Promise((r) => setTimeout(r, 1));
   };
   const WAYS = {
      "a batch": (u) => u.runBatch({ ticks: T }),
      "single steps": async (u) => { for (let i = 0; i < T; i++) await u.stepOnce(); },
      "a clock, one tick per frame": async (u) => {
         u.play();
         u.tick(1);
         for (let i = 1; i <= T; i++) { u.tick(1 + i * 16.67); await settled(u); }
      },
      "a clock, many ticks per frame": async (u) => {
         u.setRate(480);
         u.play();
         u.tick(1);
         for (let i = 1; u._core.scheduler.tick < T - 1 && i < 500; i++) { u.tick(1 + i * 16.67); await settled(u); }
      },
   };

   let fired = 0;
   for (let seed = 1; seed <= PROGRAMS; seed++) {
      const program = makeProgram(seed);
      const source = write(program);
      const want = model(program);
      fired += want.values.at(-1).some((v, i) => v !== program.fields[i].seed) ? 1 : 0;
      const ways = Object.entries(WAYS).filter((_, i) => i === 0 || seed % 3 === i - 1);
      for (const [way, go] of ways) {
         const u = new Utomata({ device, ...(way.startsWith("a clock") ? { clock: "manual" } : {}) });
         await u.init();
         const found = problems(u.compile(source, { set: true }));
         await u.whenCompiled();
         u.setOutput("read", { format: "BIN", onData() {} });
         await go(u);
         let wrong = found[0]?.message ?? null;
         for (const [name, list] of [["Values", want.values], ["Steps", want.steps]]) {
            const got = [await u.emit("read", `#${name}`, {})].flat()[0].values;
            for (let k = 1; k < T && !wrong; k++) {   // on tick 0 the log shows its own seed
               const at = [...got.slice(4 * k, 4 * k + 3)];
               if (at.join() !== list[k].join()) wrong = `${name} read on tick ${k}: ${at}, not ${list[k]}\n${source}`;
            }
         }
         check(`program ${seed}, ${way}`, wrong === null, wrong);
         u.destroy();
      }
   }
   check("the programs do something", fired > PROGRAMS / 3, `${fired} of ${PROGRAMS}`);

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
