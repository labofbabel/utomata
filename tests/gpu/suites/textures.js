/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/textures.js: every reader samples a field in the field's
// own format: float or integer, 2D or 3D.

import { gpuDevice, runSketch } from "../harness.js";

export const title = "Field textures: every reader, every format";

const cells = (f) => {
   const out = [];
   for (let z = 0; z < f.depth; z++)
      for (let y = 0; y < f.height; y++)
         for (let x = 0; x < f.width; x++) out.push(...f.at(x, y, z));
   return out;
};
const worst = (a, b) => a.length !== b.length
   ? Infinity
   : a.reduce((m, v, i) => Math.max(m, Number.isFinite(v - b[i]) ? Math.abs(v - b[i]) : Infinity), 0);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export default async function textures({ check }) {
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   // ---- an F32 field reads an I32 field ------------------------------------
   // Bare, same size: exactly the stored values. Otherwise: as from F32, to
   // within I32's own rounding.
   const STEP = 1 / 65536;
   const noise = (mode, dim) => `#S { dim = ${dim}; mode = ${mode}; val_dom = SIGNED; set = add(mlt(C, 0.5), mlt((C.y, C.z, C.x), -0.4)); run = #; }`;
   {
      const { fields, rejected } = await runSketch(
         `${noise("I32", "(16, 12)")}\n#A { dim = (16, 12); val_dom = SIGNED; run = #S; }`, { read: ["S", "A"] });
      const d = rejected.A || rejected.S ? Infinity : worst(cells(fields.S), cells(fields.A));
      check(d === 0, "F32 reads I32 exactly", `max difference ${d} ${JSON.stringify(rejected).slice(0, 300)}`);
   }
   const LOOKUPS = {
      flat: ["#S", "#S(3, -2)", "#S[mlt(C, 0.6)]", "#S.AVG((-2, -2), (2, 2))", "#S.MAX.RAD(2)", "div(#S.SUM((-1, -1), (1, 1)), 9)"],
      volume: ["#S", "#S(1, 0, 1)", "#S[C.x, C.y, 0.4]", "#S.AVG((-1, -1, -1), (1, 1, 1))", "#S.MIN.RAD(1)"],
   };
   for (const [shape, runs] of Object.entries(LOOKUPS)) {
      const dim = shape === "flat" ? "(16, 12)" : "(8, 6, 5)";
      for (const readerDim of ["(16, 12)", "(7, 9, 3)"]) {
         for (const reader of ["F32", "I32"]) {
            const names = runs.map((_, i) => `A${i}`);
            const src = (mode) => `${noise(mode, dim)}\n` + runs.map((run, i) =>
               `#A${i} { dim = ${readerDim}; mode = ${reader}; val_dom = SIGNED; run = ${run}; }`).join("\n");
            const [f, i] = [await runSketch(src("F32"), { read: names }), await runSketch(src("I32"), { read: names })];
            names.forEach((n, k) => {
               const bad = f.rejected[n] ?? i.rejected[n];
               const d = bad ? Infinity : worst(cells(f.fields[n]), cells(i.fields[n]));
               check(d <= 2 * STEP, `${reader} ${readerDim} reads an I32 ${shape} field: ${runs[k]}`,
                  bad ? `rejected: ${bad[0]}` : `max difference ${d}`);
            });
         }
      }
   }

   // ---- I32 volumes ----------------------------------------------------------
   const VOLUME = {
      "own cell": "run = #;",
      "neighbour in z": "run = #(0, 0, 1);",
      "absolute": "run = #[mlt(C, 0.5)];",
      "box average": "run = #.AVG((-1, -1, -1), (1, 1, 1));",
      "sphere sum": "run = div(#.SUM.RAD(1), 8);",
      "whole-field max": "run = #.MAX[(-1, -1, -1), (1, 1, 1)];",
      "zero edges": "bound = ZERO; run = #(1, 1, 1);",
      "dim": "run = div(#.dim, 20);",
      "idx": "run = div(idx(C), 20);",
   };
   for (const [label, body] of Object.entries(VOLUME)) {
      const src = (mode) => `#A { dim = (8, 6, 5); mode = ${mode}; val_dom = SIGNED; set = C; ${body} }`;
      const f = await runSketch(src("F32"), { read: ["A"] });
      const i = await runSketch(src("I32"), { read: ["A"] });
      const isInt = /texture_storage_3d<rgba32sint/.test(i.wgsl.A ?? "");
      const d = f.rejected.A || i.rejected.A ? Infinity : worst(cells(f.fields.A), cells(i.fields.A));
      check(isInt && d <= 3 * STEP, `I32 volume: ${label}`,
         i.rejected.A?.[0] ?? `integer ${isInt}, max difference ${d}`);
   }

   // ---- formations read I32 ----------------------------------------------------
   const VIEW = `^cam { eye = (0, 0, 2.5); light = (0); fill = (1); }\n#img { dim = (32, 32); val_dom = UNIT; run = ^cam; }`;
   const drawn = (f) => f.img && new Set(cells(f.img).map((v) => v.toFixed(3))).size > 4;
   const FORMS = {
      "surface": "~v { dim = (16, 16); col = #S; pos = (0, 0, mlt(#S.x, 0.2)); }",
      "surface, INTERP": "~v { dim = (16, 16); filter = INTERP; col = #S; pos = (0, 0, mlt(#S.x, 0.2)); }",
      "instances": "~v { type = INSTANCE; dim = (8, 8); scl = 0.7; col = #S; }",
      "instances, INTERP": "~v { type = INSTANCE; filter = INTERP; dim = (8, 8); scl = 0.7; col = #S; }",
   };
   for (const [label, form] of Object.entries(FORMS)) {
      for (const dim of ["(12, 12)", "(8, 8, 4)"]) {
         const src = (mode) => `#S { dim = ${dim}; mode = ${mode}; val_dom = UNIT; set = abs(C); run = #; }\n${form}\n${VIEW}`;
         const f = await runSketch(src("F32"), { read: ["img"], until: drawn });
         const i = await runSketch(src("I32"), { read: ["img"], until: drawn });
         const bad = f.rejected.v ?? i.rejected.v;
         const ok = !bad && drawn(f.fields) && drawn(i.fields);
         const d = ok ? worst(cells(f.fields.img), cells(i.fields.img)) : Infinity;
         check(d < 1.5 / 255, `${label} reads an I32 field ${dim} as F32`,
            bad ? `rejected: ${bad[0]}` : `drawn ${ok}, max difference ${d}`);
      }
   }

   // ---- a bare number in a formation property fills all three components -------
   for (const [prop, a, b] of [
      ["scl", "0.5", "(0.5, 0.5, 0.5)"], ["scl", "-1", "(-1, -1, -1)"], ["scl", "&n", "(0.5, 0.5, 0.5)"],
      ["pos", "0.2", "(0.2, 0.2, 0.2)"], ["rot", "0.1", "(0.1, 0.1, 0.1)"], ["col", "0.5", "(0.5, 0.5, 0.5)"],
      ["scale", "0.5", "(0.5, 0.5, 0.5)"], ["position", "0.2", "(0.2, 0.2, 0.2)"],
   ]) {
      const src = (v) => `&n = 0.5;\n~v { dim = (4, 4); ${prop === "col" ? "" : "col = add(mlt(C, 0.5), 0.5);"} ${prop} = ${v}; }\n${VIEW}`;
      // The centre pixel is no longer the viewport's background (red 0.05).
      const seen = (f) => f.img && Math.abs(f.img.at(16, 16)[0] - 0.05) > 0.02;
      const x = await runSketch(src(a), { read: ["img"], until: seen });
      const y = await runSketch(src(b), { read: ["img"], until: seen });
      const ok = !x.rejected.v && seen(x.fields) && worst(cells(x.fields.img), cells(y.fields.img)) === 0;
      check(ok, `${prop} = ${a} is ${b}`, x.rejected.v?.[0] ?? "nothing drawn, or a different picture");
   }

   await device.queue.onSubmittedWorkDone();
   await wait(50);
   device.removeEventListener("uncapturederror", onError);
   check(errors.length === 0, "no GPU errors", [...new Set(errors)].slice(0, 3).join("\n").slice(0, 900));
}
