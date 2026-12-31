/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/field-files.js — a field saved as a file and loaded as an
// input: <f> is #f, bit by bit, for every type and shape, wherever it is read.

import { Utomata, decodeFields, encodeField } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "fields as files";

const TYPES = {
   U8: "mode = U8; value_domain = UNIT;",
   F16: "mode = F16; value_domain = REAL;",
   F32: "value_domain = REAL;",
   I32: "mode = I32; value_domain = SIGNED;",
};
const SHAPES = { "one cell": "1", "1D": "7", "a column": "(1, 6)", "2D": "(7, 5)", "3D": "(5, 4, 3)" };

/** Every way to read a field; F is #f or <f>. */
const READS = {
   bare: "F", offset: "F(1, 2)", place: "F[mlt(C, -0.7)]", beyond: "F[mlt(C, 3)]", swizzle: "F.zx",
   size: "mlt(F.dim, 0.01)", sum: "mlt(F.SUM[-1, 1], 0.01)", most: "F.MAX((-1, -1), (1, 1))", round: "F.MIN.RAD(1.5)",
   where: "mlt(F.SUM[-1, 1]{ mlt(U, V) }, 0.01)", cell: "F[xdi(1, F.dim)]", number: "mlt(idx(C, F.dim), 0.01)",
};

export default async function fieldFilesSuite({ check }) {
   const device = await gpuDevice();
   const hasImages = typeof document !== "undefined";   // Deno has no canvas
   const engine = async () => {
      const u = new Utomata({ device });
      await u.init();
      return u;
   };
   const save = async (u, name, options) => (await u.read(`#${name}`, "BIN", { print: false, ...options })).bytes;
   const load = async (u, name) => decodeFields(await save(u, name))[0];
   const bits = (frame) => new Uint8Array(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength);
   const equal = (a, b) => a.data.length > 0 && a.data.length === b.data.length && bits(a).every((v, i) => v === bits(b)[i]);
   const start = async (u, source, ticks = 1) => {
      now = source.trim().slice(0, 60);
      const errors = problems(u.compile(source, { set: true })).map((e) => e.message).join();
      await u.whenCompiled();
      await u.runBatch({ ticks });
      return errors;
   };
   let now = "";
   const gpuErrors = [];
   device.addEventListener("uncapturederror", (e) => gpuErrors.push(`${now}: ${e.error.message}`));

   // One engine throughout, so each input changes type and shape while it is in use.
   const u = await engine();
   for (const [type, props] of Object.entries(TYPES)) {
      for (const [shape, dim] of Object.entries(SHAPES)) {
         const what = `${type}, ${shape}`;
         const f = `#f { dim = ${dim}; ${props} coord_domain = SIGNED; bound = CLAMP; set = sub(rand(3), ${type === "U8" ? 0 : 0.4}); }`;
         await start(u, f);
         const file = await save(u, "f");
         const saved = decodeFields(file)[0];
         const dims = [saved.width, saved.height, saved.depth].join();
         check(saved.type === type && saved.data.length > 0, `${what}: saved`, `${saved.type} (${dims})`);
         check(new Set(saved.data).size > (shape === "one cell" ? 1 : 3), `${what}: with its values`);

         // Compiled before the file is there, then fed.
         const reader = (name, how, from) => `#${name} { dim = ${from.dim}; ${from.props} run = ${READS[how].replaceAll("F", from.source)}; }`;
         const at = [["", { dim, props: "value_domain = REAL; coord_domain = SIGNED;" }], ["i", { dim, props: "mode = I32; value_domain = SIGNED;" }],
            ["o", { dim: "(3, 4, 2)", props: "value_domain = REAL;" }], ["d", { dim, props: "value_domain = REAL; sample = DEST;" }]];
         const pairs = Object.keys(READS).flatMap((how) => at.map(([k, from]) => [`${how}${k}`, how, from]));
         const source = [f, `#copy { dim = ${dim}; ${props} coord_domain = SIGNED; bound = CLAMP; set = <f>; }`,
            ...pairs.flatMap(([name, how, from]) => [reader(`a_${name}`, how, { ...from, source: "#f" }), reader(`b_${name}`, how, { ...from, source: "<f>" })])].join("\n");
         u.compile(source, { set: true });
         u.setStreamData("f", file);
         await u.whenCompiled();
         // #f has other values now; the ones of the file are what it had.
         u.setSeed(0);
         u.reset();
         await u.runBatch({ ticks: 2 });
         check(equal(await load(u, "f"), saved), `${what}: #f is the same field again`);
         const copy = await load(u, "copy");
         check(equal(copy, saved) && [copy.width, copy.height, copy.depth].join() === dims && copy.scale === saved.scale, `${what}: set = <f> is that field`);

         // As JSON, through text; and as a picture, where that holds everything.
         const text = JSON.stringify((await u.read("#f", "JSONL", { print: false })).value);
         u.setStreamData("json", JSON.parse(text));
         const again = `#again { dim = ${dim}; ${props} coord_domain = SIGNED; bound = CLAMP; set = <json>; }`;
         u.compile(`${source}\n${again}`, { set: true });
         await u.whenCompiled();
         await u.runBatch({ ticks: 2 });
         const back = await load(u, "again");
         check(equal(back, saved) && [back.width, back.height, back.depth].join() === dims, `${what}: the same from JSON`);
         if (type === "U8" && shape !== "3D" && hasImages) {
            const { blob } = await u.read("#f", "PNG", { print: false });
            u.setStreamData("json", await createImageBitmap(blob));
            await u.whenCompiled();
            u.reset();
            await u.runBatch({ ticks: 2 });
            check(equal(await load(u, "again"), saved), `${what}: the same from a PNG`);
         }

         const wrong = [];
         let zeros = 0;
         for (const [name] of pairs) {
            const [a, b] = [await load(u, `a_${name}`), await load(u, `b_${name}`)];
            if (!equal(a, b)) wrong.push(`${name}: ${[...a.data.slice(0, 3)]} / ${[...b.data.slice(0, 3)]}`);
            if (!a.data.some((v, i) => i % 4 < 3 && v)) zeros++;
         }
         check(!wrong.length, `${what}: <f> reads as #f in ${pairs.length} ways`, wrong.slice(0, 4).join("; "));
         check(zeros < pairs.length / 2, `${what}: and what they read is not 0`, `${zeros} are`);
      }
   }

   // In formations and viewports.
   for (const [type, props] of Object.entries(TYPES)) {
      const values = [];
      await start(u, `#f { dim = (4, 4, 3); ${props} set = rand(3); }`);
      u.setStreamData("f", await save(u, "f"));
      for (const F of ["#f", "<f>"]) {
         const errors = await start(u, `
            #f { dim = (4, 4, 3); ${props} set = rand(3); }
            ~a { type = INSTANCE; dim = (4, 4, 3); i_scale = 0.2; i_position = add(C, mlt(${F}, 0.1)); color = ${F}; }
            ~b { type = SURFACE; dim = (4, 4); position = add(C, ${F}[C.xy, 0.5].x); color = ${F}(1, 0, 1); }
            ^v { look = mlt(0.2, ${F}[0.5, 0.5, 0.9]); background = ${F}[0.1, 0.1, 0.1]; }
            #seen { dim = (24, 24); value_domain = REAL; run = ^v; }`, 4);
         check(!errors, `${type}: ${F} compiles in formations and viewports`, errors);
         values.push(await load(u, "seen"));
      }
      check(equal(...values) && new Set(values[0].data).size > 10, `${type}: and draws the same`, `${values.map((v) => v.data.slice(0, 4))}, ${values.map((v) => new Set(v.data).size)} values`);
   }

   // A sequence: a file for each step, one after another.
   for (const [shape, dim] of Object.entries(SHAPES)) {
      const life = `#s { dim = ${dim}; mode = I32; value_domain = UNIT; set = rand(3); run = add(#(1, 1, 1), 0.13); }`;
      const chunks = [];
      u.setOutput("film", { format: "BIN", onData: (p) => { chunks.push(p.bytes); } });
      const errors = await start(u, `${life}\n@t(#s.step % 1 == 0) { emit(#s, film); }`, 6);
      check(!errors, `a sequence, ${shape}: compiles`, errors);
      if (!chunks.length) { check(false, "... and is saved"); continue; }
      const film = new Uint8Array(await new Blob(chunks).arrayBuffer());
      const frames = decodeFields(film);
      check(frames.length === chunks.length && frames.length >= 5, `a sequence, ${shape}: a frame for each step`, `${frames.length} of ${chunks.length}`);
      check(frames.every((f, i) => i === 0 || f.step === frames[i - 1].step + 1), "... numbered by their steps", frames.map((f) => f.step).join());
      await start(u, `#now { dim = ${dim}; mode = I32; value_domain = UNIT; run = <film>; }`);
      let bad = 0;
      for (const frame of frames) {
         u.setStreamData("film", frame);
         await u.whenCompiled();
         await u.runBatch({ ticks: 1 });
         if (!equal(await load(u, "now"), frame)) bad++;
      }
      check(!bad, "... and played back, frame by frame", `${bad} differ`);
      u.setStreamData("film", film);
      await u.runBatch({ ticks: 1 });
      check(equal(await load(u, "now"), frames[0]), "... a whole file is its first frame");
   }

   // One plane of a 3D field, and that plane loaded.
   await start(u, "#f { dim = (5, 4, 3); value_domain = REAL; set = rand(3); } #p { dim = (5, 4); value_domain = REAL; run = <p>; }");
   const whole = await load(u, "f");
   u.setStreamData("p", await save(u, "f", { z: 2, coordSpace: "texel" }));
   await u.whenCompiled();
   await u.runBatch({ ticks: 1 });
   const plane = await load(u, "p");
   check(plane.depth === 1 && plane.data.every((v, i) => v === whole.data[2 * 80 + i]), "one plane is a 2D field");

   // A field that turns from flat to 3D and back, with one that reads it.
   for (const depth of [1, 3, 1]) {
      await start(u, `#f { dim = (4, 4, ${depth}); value_domain = REAL; set = ${depth}; run = add(#, 1); } #p { dim = (4, 4, ${depth}); value_domain = REAL; run = #f; }`, 3);
      const [f, p] = [await load(u, "f"), await load(u, "p")];
      check(f.depth === depth && f.data[0] === depth + 2 && p.data[0] === depth + 1, `a field with ${depth} layers, after another`, `${f.data[0]}, ${p.data[0]}`);
   }

   // Replaced by something else, and gone.
   const F = "#x { dim = 2; value_domain = REAL; run = <x>; }";
   const cube = encodeField({ type: "F32", width: 2, height: 2, depth: 2, data: new Float32Array(32).fill(3) });
   const x = async () => { await u.whenCompiled(); await u.runBatch({ ticks: 1 }); return (await load(u, "x")).data[0]; };
   await start(u, F);
   u.setStreamData("x", cube);
   check(await x() === 3, "a file of my own numbers", `${await x()}`);
   u.setStreamData("x", new Float32Array([5, 5, 5, 1]));
   check(await x() === 5, "then a row of numbers", `${await x()}`);
   u.setStreamData("x", cube);
   check(await x() === 3, "a file again");
   for (const [bad, why] of [[cube.slice(0, 100), /cut off/], [new Uint8Array(200), /not a field saved/]]) {
      let said = "";
      try { u.setStreamData("x", bad); } catch (e) { said = e.message; }
      check(why.test(said), "a bad file is an error", said);
   }
   let said = "";
   try { u.setStreamData("x", { type: "U8", width: 1e6, height: 1, depth: 1, data: new Uint8Array(4e6) }); } catch (e) { said = e.message; }
   check(/<x>: a field of \(1000000, 1, 1\) is larger than this GPU allows/.test(said), "one that is too large too", said);
   check(await x() === 3, "and <x> stays what it was");
   u.setStream("x", { kind: "image" });
   check(await x() === 0, "replaced by an empty input, it is 0");
   u.setStreamData("x", cube);
   await x();
   u.deleteStream("x");
   check(await x() === 0, "deleted, it is 0");

   await device.queue.onSubmittedWorkDone();
   check(!gpuErrors.length, "without a GPU error", `${gpuErrors.length}, ${gpuErrors.slice(0, 6).join(" | ")}`);
   u.destroy();
}
