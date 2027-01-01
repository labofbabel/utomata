/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/uniforms.js: `$` uniforms of many programs in one engine. They share
// a buffer, and a block that still runs an earlier version reads its own values there.

import { Utomata } from "../../../src/index.js";
import { gpuDevice } from "../harness.js";

export const title = "Uniforms: programs in a row, and blocks that run on";

const REAL = "dim = 2; value_domain = REAL; set = 0;";

export default async function run({ check: report }) {
   const check = (label, ok, detail) => report(ok, label, detail);
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   const warn = console.warn;
   console.warn = () => {};

   const settle = async (text) => {
      if (text !== undefined) u.compile(text);
      const state = await u.whenCompiled();
      for (let i = 0; i < 3; i++) await u.stepOnce();
      return state;
   };
   const first = async (name) => (await u.read(`#${name}`, "JSONL", { print: false })).value[0][0][0];
   const near = (a, b) => Math.abs(a - b) < 1e-3;
   const wrong = (state) => state.blocks.filter((b) => b.state !== "current" || b.messages.length)
      .map((b) => `${b.id} ${b.state} ${b.messages.map((m) => m.message).join()}`).join("; ");
   const is = (label, got, want) => check(label, near(got, want), `${got}, expected ${want}`);

   /** A program of `count` names that no other has, read by a field, a formation and a viewport. */
   const program = (id, count) => {
      const names = Array.from({ length: count }, (_, i) => `$p${id}x${i}`);
      const value = (i) => ((id * 7 + i * 3) % 50) / 100;
      const third = Math.floor(count / 3);
      const sum = (from, to) => names.slice(from, to).reduce((s, _, i) => s + value(from + i), 0);
      const mean = (from, to) => `div(add(${names.slice(from, to).join(", ")}, 0), ${to - from})`;
      return {
         text: `${names.map((n, i) => `${n} = ${value(i)};`).join("\n")}
#sum { ${REAL} run = add(${names.slice(0, third).join(", ")}, 0); }
~sheet { color = ${mean(third, 2 * third)}; shade = NONE; }
^front { position = (0, 0, 1); background = 0; }
^away { position = (50, 50, 1); background = ${mean(2 * third, count)}; }
#sheet { ${REAL} run = ^front[0, 0]; }
#back { ${REAL} run = ^away[0, 0]; }`,
         want: { sum: sum(0, third), sheet: sum(third, 2 * third) / third, back: sum(2 * third, count) / (count - 2 * third) },
      };
   };
   const values = async (label, { want }) => {
      for (const [name, value] of Object.entries(want)) {
         const got = await first(name);
         // Drawings have 8 bits.
         check(`${label}: #${name}`, Math.abs(got - value) < (name === "sum" ? 1e-3 : 0.006), `${got}, expected ${value}`);
      }
   };

   // ---- one after another ------------------------------------------------------
   for (let id = 0; id < 12; id++) {
      const p = program(id, id % 2 ? 30 : 12);
      const state = await settle(p.text);
      check(`program ${id} compiles`, !wrong(state), wrong(state));
      await values(`program ${id}`, p);
   }

   // ---- without waiting for the one before -----------------------------------
   for (let round = 0; round < 4; round++) {
      let last;
      for (let i = 0; i < 6; i++) {
         last = program(100 + round * 10 + i, 30);
         u.compile(last.text);
         if (i % 2) await new Promise((done) => setTimeout(done, i));   // some builds are half way
      }
      const state = await settle();
      check(`in a hurry, round ${round}`, !wrong(state), wrong(state));
      await values(`in a hurry, round ${round}`, last);
   }

   // ---- a block that runs on ---------------------------------------------------
   await settle("");
   const kept = (run) => `#kept { ${REAL} run = ${run}; }`;
   await settle(`$old = 0.375;\n${kept("$old")}`);
   for (let id = 200; id < 208; id++) {
      const p = program(id, 30);
      const state = await settle(`${p.text}\n${kept(id % 2 ? "foo($p200x1)" : "$old")}`);
      const messages = state.blocks.find((b) => b.id === "#kept").messages.map((m) => m.code).join();
      check(`a block that is held back says why (${id})`, messages === (id % 2 ? "UNKNOWN_FUNCTION" : "UNKNOWN_UNIFORM")
         || messages.includes("UNKNOWN_UNIFORM"), messages);
      is(`and keeps its value (${id})`, await first("kept"), 0.375);
      await values(`and the others have theirs (${id})`, p);
   }

   // ---- a name that goes and comes back ----------------------------------------
   await settle("");
   const use = kept("$g");
   await settle(`$g = 0.5;\n${use}`);
   is("a uniform", await first("kept"), 0.5);
   const gone = await settle(use);
   check("gone: it is unknown at once", /Unknown uniform \$g/.test(wrong(gone)), wrong(gone));
   is("gone: what runs keeps the last value", await first("kept"), 0.5);
   const back = await settle(`$g = 0.25;\n${use}`);
   check("back: no message", !wrong(back), wrong(back));
   is("back: the new value", await first("kept"), 0.25);
   u.setUniform("g", 0.125);
   await settle();
   is("set by the host", await first("kept"), 0.125);

   // ---- the limit is for one program -------------------------------------------
   await settle("");
   const many = (n) => `${Array.from({ length: n }, (_, i) => `$m${i} = 0.01;`).join(" ")}
#kept { ${REAL} run = add(${Array.from({ length: n }, (_, i) => `$m${i}`).join(", ")}); }`;
   const full = await settle(many(32));
   check("32 names in one program", !wrong(full), wrong(full));
   is("32 names: their sum", await first("kept"), 0.32);
   const over = await settle(many(33));
   check("33 are refused, with a message", /capacity exceeded \(32\)/.test(wrong(over)), wrong(over));
   is("and what ran before runs on", await first("kept"), 0.32);
   const less = await settle(many(20));
   check("20 again", !wrong(less), wrong(less));
   is("20: their sum", await first("kept"), 0.2);

   // ---- any edit, any moment ---------------------------------------------------
   await settle("");
   let seed = 7;
   const random = (n) => { seed = (seed * 48271) % 2147483647; return seed % n; };
   for (let round = 0; round < 40; round++) {
      const defined = new Map();
      for (let i = 0; i < 12; i++) defined.set(`n${random(60)}`, random(1000) / 1000);
      const names = [...defined.keys()];
      const blocks = ["a", "b", "c", "d"].map((name) => {
         const reads = [names[random(names.length)], random(4) ? names[random(names.length)] : `n${random(60)}`];
         return { name, reads, broken: random(5) === 0 };
      });
      u.compile(`${names.map((n) => `$${n} = ${defined.get(n)};`).join(" ")}
${blocks.map((b) => `#${b.name} { ${REAL} run = ${b.broken ? "foo" : "add"}($${b.reads[0]}, mlt($${b.reads[1]}, 2)); }`).join("\n")}`);
      if (random(3)) continue;   // the next edit comes before this one is built
      const state = await settle();
      for (const { name, reads, broken } of blocks) {
         const block = state.blocks.find((b) => b.id === `#${name}`);
         if (broken || !reads.every((n) => defined.has(n))) { check(`edit ${round}: #${name} says so`, block.messages.length > 0); continue; }
         check(`edit ${round}: #${name} is current`, block.state === "current" && !block.messages.length, wrong(state));
         is(`edit ${round}: #${name}`, await first(name), defined.get(reads[0]) + 2 * defined.get(reads[1]));
      }
   }

   console.warn = warn;
   u.destroy?.();
}
