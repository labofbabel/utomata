/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/live.js: fields change format, readers come and go, while
// the program runs. Storage follows, state is kept, and no reader is left
// behind on an old format.

import { Utomata } from "../../../src/index.js";
import { gpuDevice } from "../harness.js";

export const title = "Field textures: storage and live changes";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function engine(source) {
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   const edit = async (text, ticks = 2, opts) => {
      u.compile(text, opts);
      await u.whenCompiled();
      await u.runBatch({ ticks });
   };
   const read = async (name) => {
      const key = `__read_${name}`;
      u.setOutput(key, { format: "BIN", onData: () => {} });
      const got = await u.emit(key, `#${name}`, {});
      return Array.from((Array.isArray(got) ? got[0] : got).values);
   };
   await edit(source, 2, { set: true });
   return { u, edit, read };
}

export default async function live({ check }) {
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const VIEW = `^cam { eye = (0, 0, 2.5); light = (0); fill = (1); }\n#img { dim = (32, 32); val_dom = UNIT; run = ^cam; }`;

   // ---- storage: two textures only when something reads the field ---------------
   for (const mode of ["F32", "I32"]) {
      for (const dim of ["(8, 8)", "(8, 8, 4)"]) {
         const count = `#A { dim = ${dim}; mode = ${mode}; set = 0; run = mlt(step, 0.125); }`;
         const reader = `\n#B { dim = (8, 8); run = #A; }`;
         const { u, edit, read } = await engine(count);
         const textures = () => u.getField("A")._runtime.getMemoryInfo().textureCount;
         const alone = textures();
         const before = (await read("A"))[0];
         await edit(count + reader, 0);
         const sampled = textures();
         const kept = (await read("A"))[0];
         await edit(count + reader, 1);
         const next = (await read("A"))[0];
         await edit(count, 0);
         const after = textures();
         check(alone === 1 && sampled === 2 && after === 1 && kept === before && next === before + 0.125,
            `${mode} ${dim}: one texture alone, two when read, state kept`,
            `textures ${alone}, ${sampled}, ${after}; value ${before}, ${kept}, then ${next}`);
      }
   }

   // ---- a field changes format while others read it ------------------------------
   {
      const value = [0.25, 0.5, 0.75];
      const src = (mode, dim) => `#S { dim = ${dim}; mode = ${mode}; val_dom = SIGNED; set = (0.25, 0.5, 0.75); run = #; }
#B { dim = (6, 6); run = #S; }
#I { dim = (6, 6); mode = I32; run = #S; }
~v { dim = (4, 4); col = #S; }
${VIEW}`;
      const { u, edit, read } = await engine(src("F32", "(8, 8)"));
      const same = (v) => value.every((x, i) => v[i] === x);
      for (const [mode, dim] of [["I32", "(8, 8)"], ["F32", "(8, 8)"], ["I32", "(8, 8, 4)"], ["F32", "(8, 8, 4)"], ["I32", "(9, 5)"]]) {
         await edit(src(mode, dim), 4);
         for (let i = 0; i < 10; i++) { await wait(20); await u.runBatch({ ticks: 1 }); }
         const [b, i, img] = [await read("B"), await read("I"), await read("img")];
         const mid = img.slice((16 * 32 + 16) * 4).slice(0, 3);
         check(same(b) && same(i) && value.every((x, k) => Math.abs(mid[k] - x) < 1.5 / 255),
            `live change to ${mode} ${dim}: every reader follows`,
            `F32 reader ${b.slice(0, 3)}, I32 reader ${i.slice(0, 3)}, pixel ${mid}`);
      }
      // Changes faster than a compile: the last one wins.
      u.compile(src("F32", "(8, 8)"));
      u.compile(src("I32", "(8, 8, 4)"));
      await u.runBatch({ ticks: 1 });
      u.compile(src("F32", "(8, 8, 4)"));
      await edit(src("I32", "(8, 8)"), 3);
      check(same(await read("B")) && same(await read("I")), "rapid changes: readers end on the last format");
   }

   // ---- an edit during a compile keeps its set ------------------------------------
   {
      const src = ({ mode = "F32", dim = "(8, 8)", set = 0.25, run = "run = #;" }) =>
         `#A { dim = ${dim}; mode = ${mode}; set = ${set}; ${run} }`;
      const cases = {
         "mode twice": [{ mode: "I32" }, { mode: "F16" }],
         "dim twice": [{ dim: "(9, 9)" }, { dim: "(9, 9, 2)", set: 0.75 }],
         "set twice, without run": [{ run: "", set: 0.5 }, { run: "", set: 0.75 }],
         "a mistake in between": [{ mode: "I32" }, { mode: "F16", set: "nope(1" }, { mode: "F16" }],
      };
      for (const [name, edits] of Object.entries(cases)) {
         const { u, edit, read } = await engine(src({ run: edits[0].run }));
         for (const e of edits.slice(0, -1)) {
            u.compile(src(e));
            for (let i = 0; i < 3; i++) await null;   // the build has started, and is not done
         }
         await edit(src(edits.at(-1)), 3);
         const got = (await read("A"))[0], want = edits.at(-1).set ?? 0.25;
         check(got === want, `edited while compiling, ${name}: set runs`, `${got}, expected ${want}`);
      }
   }

   // ---- order of declaration, deletion, and coming back ----------------------------
   {
      const A = `#Z { dim = (8, 8, 4); mode = I32; set = 0.5; run = #; }`;
      const B = `#A { dim = (6, 6); run = #Z; }`;
      const { edit, read } = await engine(`${B}\n${A}`);
      check((await read("A"))[0] === 0.5, "a field reads an I32 volume declared after it");
      await edit(B, 3);
      const gone = (await read("A")).slice(0, 3);
      check(`${gone}` === "1,0,1", "its source deleted, a field reads #default", `${gone}`);
      await edit(`${B}\n${A}`, 3);
      check((await read("A"))[0] === 0.5, "its source back, a field reads it again");
   }

   // ---- a formation edited while it compiles ends on the last edit -------------------
   {
      const src = (c) => `~v { dim = (4, 4); col = (${c}); }\n${VIEW}`;
      const { u, read } = await engine(src("1, 0, 0"));
      u.compile(src("0, 1, 0"));
      await u.runBatch({ ticks: 1 });
      u.compile(src("0, 0, 1"));
      for (let i = 0; i < 15; i++) { await wait(20); await u.runBatch({ ticks: 1 }); }
      const mid = (await read("img")).slice((16 * 32 + 16) * 4).slice(0, 3);
      check(mid[2] > 0.9 && mid[1] < 0.1 && mid[0] < 0.1, "a formation edited while compiling shows the last edit", `${mid}`);
   }

   // ---- a field that stops reading itself ------------------------------------------------
   {
      const { edit, read } = await engine("#A { dim = (8, 8); set = 0.5; run = #; }");
      await edit("#A { dim = (8, 8); set = 0.5; run = 0.25; }", 3);
      check((await read("A"))[0] === 0.25, "a field that stops reading itself keeps running");
   }

   // ---- a rule that a trigger chose, while the text is edited ----------------------------------
   {
      const other = (rule, trigger = "@go", more = "") => `&other = ${rule};\n#A { dim = 1; val_dom = REAL; run = add(#, 1); }${more}\n${trigger}(step == 1) { run(#A, &other); }`;
      const { u, edit, read } = await engine(other("add(#, 10)"));
      let last = (await read("A"))[0];
      const grows = async (label, source, by) => {
         await edit(source, 2);
         const now = (await read("A"))[0];
         check(now - last === 2 * by, `a chosen rule: ${label}`, `grew by ${(now - last) / 2} per step, not ${by}`);
         last = now;
      };
      await grows("goes on", other("add(#, 10)"), 10);
      await grows("follows an edit", other("add(#, 100)"), 100);
      await grows("stays when its trigger gets a new name", other("add(#, 100)", "@fresh"), 100);
      await grows("stays while it has a mistake", other("add(#, foo(1))", "@fresh"), 100);
      await grows("stays when its field is edited", other("add(#, 100)", "@fresh").replace("add(#, 1)", "add(#, 2)"), 100);
      await grows("stays when another trigger comes first", other("add(#, 100)", "@fresh", " @a(step == 900) { run(#A, 7); }"), 100);
      await grows("gives way when it is gone", "#A { dim = 1; val_dom = REAL; run = add(#, 1); }", 1);
      u.reset();
      await edit(other("add(#, 10)"), 2, { set: true });
      check((await read("A"))[0] === 1, "a start begins with the field's own run", `${(await read("A"))[0]}`);
   }

   // ---- sharing a texture with another library ----------------------------------------------
   for (const [mode, format, scale] of [["F32", "rgba32float", 1], ["F16", "rgba16float", 1], ["U8", "rgba8unorm", 1], ["I32", "rgba32sint", 65536]]) {
      const { u } = await engine(`#A { dim = (8, 8); mode = ${mode}; val_dom = UNIT; set = 0.5; run = #; }`);
      const t = u.getFieldTexture("A");
      const field = u.getField("A");
      check(t.format === format && t.scale === scale && t.alternates && t.texture === field.readTex && t.view === field.readView,
         `getFieldTexture ${mode}: ${format}, scale ${scale}, view of the same texture`,
         `${t.format}, scale ${t.scale}`);
   }

   await device.queue.onSubmittedWorkDone();
   await wait(50);
   device.removeEventListener("uncapturederror", onError);
   check(errors.length === 0, "no GPU errors", [...new Set(errors)].slice(0, 3).join("\n").slice(0, 900));
}
