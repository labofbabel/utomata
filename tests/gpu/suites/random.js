/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/random.js — rand() and idx() in formations.
//
// A formation that computes rand() must look exactly like one that reads it
// from a field of the same dim, for any project seed. Each case is drawn twice,
// once each way, and the two pictures are compared pixel by pixel.

import { runSketch } from "../harness.js";

export const title = "rand and idx in formations";

const SIZE = 32;
const VIEW = `^v { light = (0); fill = (1); background = (0, 0, 1); }
#img { dim = (${SIZE}, ${SIZE}); value_domain = UNIT; run = ^v; }`;

const SEEDS = [0, 0xc0ffee77];

const FIELD = "#A { dim = (4, 2); value_domain = REAL; set = rand(1, 2, 3); }";
const same = (label, form, computed, read, field = FIELD) =>
   ({ label, a: `~s { ${form} ${computed} }`, b: `${field}\n~s { ${form} ${read} }` });

const CASES = [
   same("rand colours a surface", "dim = (4, 2);", "color = rand(1, 2, 3);", "color = #A;"),
   same("rand colours instances", "type = INSTANCE; dim = (4, 2);", "color = rand(1, 2, 3);", "color = #A;"),
   same("rand sizes instances", "type = INSTANCE; dim = (4, 2);", "i_scale = rand(1, 2, 3);", "i_scale = #A;"),
   same("srand turns instances", "type = INSTANCE; dim = (4, 2);", "i_rotation = srand(1, 2, 3);", "i_rotation = sub(mlt(#A, 2), 1);"),
   same("rand in a volume of instances", "type = INSTANCE; dim = (3, 3, 3); i_scale = 0.5;",
      "color = rand(1, 2, 3);", "color = #A;", FIELD.replace("(4, 2)", "(3, 3, 3)")),
   same("position = rand moves the formation as a whole", "type = INSTANCE; dim = (4, 2); scale = 0.5;",
      "position = srand(1, 2, 3);", "position = sub(mlt(#A[-0.75, -0.5], 2), 1);"),
   same("rand in a LATT body", "dim = (4, 2);", "color = LATT[C]{ rand(1, 2, 3) };", "color = #A;"),
   same("LATT follows the project seed", "dim = (4, 2);", "color = abs(LATT[mlt((idx(C).x, idx(C).y, 0), 1.7)]{ R });", "color = #A;",
      "#A { dim = (4, 2); value_domain = REAL; run = abs(LATT[mlt((idx(C).x, idx(C).y, 0), 1.7)]{ R }); }"),
   same("idx numbers the instances", "type = INSTANCE; dim = (4, 2);", "color = div(idx(C), 5);", "color = #A;",
      "#A { dim = (4, 2); run = div(idx(C), 5); }"),
   same("xdi places the instances", "type = INSTANCE; dim = (4, 2);", "i_position = xdi(idx(C));", "i_position = C;"),
];

// The background is (0, 0, 1); a formation counts as drawn when it covers any of it.
const pixels = (img) => Array.from({ length: SIZE * SIZE }, (_, i) => img.at(i % SIZE, Math.floor(i / SIZE)));
const covered = (img) => pixels(img).filter((p) => p.join() !== "0,0,1").length;
const draw = async (source, seed) => {
   const { fields, rejected } = await runSketch(`${source}\n${VIEW}`, {
      ticks: 4, read: ["img"], seed, until: (f) => f.img && covered(f.img) > 0,
   });
   const failed = Object.values(rejected).flat()[0];
   if (failed) throw new Error(failed.slice(0, 400));
   return pixels(fields.img);
};

export default async function random({ check }) {
   const pictures = new Map();
   for (const { label, a, b } of CASES) {
      for (const seed of SEEDS) {
         const name = `${label}, seed ${seed}`;
         try {
            const [got, want] = [await draw(a, seed), await draw(b, seed)];
            const shown = want.filter((p) => p.join() !== "0,0,1").length;
            // 8-bit pictures: allow one step.
            const wrong = got.filter((p, i) => p.some((v, c) => Math.abs(v - want[i][c]) > 1.5 / 255)).length;
            check(shown > 0 && wrong === 0, name, `${wrong} of ${got.length} pixels differ; ${shown} drawn`);
            pictures.set(`${label}/${seed}`, got.join());
         } catch (err) {
            check(false, name, String(err?.message ?? err));
         }
      }
   }

   for (const label of ["rand colours a surface", "LATT follows the project seed"]) {
      const [p, q] = SEEDS.map((seed) => pictures.get(`${label}/${seed}`));
      check(p && q && p !== q, `${label}: another seed, another picture`, "the pictures are the same");
   }

   // In a flat field, the bodies of LATT and of a reducer know the cell too.
   for (const [where, run] of [["a LATT body", "LATT[C]{ rand(1, 2, 3) }"], ["a reducer body", "#A.SUM((0, 0), (0, 0)){ rand(1, 2, 3) }"]]) {
      const { fields: f, rejected } = await runSketch(
         `${FIELD}\n#B { dim = (4, 2); value_domain = REAL; run = ${run}; }`, { ticks: 2, read: ["A", "B"] });
      const failed = Object.values(rejected).flat()[0];
      const bad = failed ?? [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [i % 4, i >> 2])
         .find(([x, y]) => f.B.at(x, y).some((v, c) => Math.abs(v - f.A.at(x, y)[c]) > 1e-5));
      check(!bad, `rand in ${where} of a 2D field`, String(bad).slice(0, 400));
   }
}
