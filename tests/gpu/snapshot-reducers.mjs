/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/snapshot-reducers.mjs — write the WGSL of every reducer shape.
//
//   deno run -A --unstable-webgpu tests/gpu/snapshot-reducers.mjs <out-dir>
//
// One field per combination of running field (1D, 2D, 3D) × source (itself,
// another 1D / 2D / 3D field) × window (relative, absolute) × shape (BOX,
// RAD) × sampling (SOURCE, DEST) × bound × coord_dom × mode. Each field's
// kernel is written to <out-dir>/<field>.wgsl, and rejected fields to
// <out-dir>/REJECTED.txt. Diff two runs to see exactly what a change did:
//
//   diff -r before/ after/
//
// Combinations the engine refuses at emission are listed in REJECTED.txt
// too, so a diff also shows which combinations started (or stopped) working.

import { runSketch } from "./harness.js";

const outDir = Deno.args[0];
if (!outDir) {
   console.error("usage: snapshot-reducers.mjs <out-dir>");
   Deno.exit(2);
}

const DIMS = { d1: "(6, 1)", d2: "(6, 5)", d3: "(4, 3, 5)" };
const SOURCES = { self: null, s1: "S1", s2: "S2", s3: "S3" };
const WINDOWS = {
   relBOX: ".SUM((-1),(1))",
   relRAD: ".SUM.RAD(1.7)",
   absBOX: ".SUM[(-0.5,-0.5,-0.5),(0.5,0.5,0.5)]",
   absRAD: ".SUM.RAD[(0.1,0.2,0.3),(0.6)]",
};
const BODY = "{ add(V, sub(U, I)) }";

const lines = [
   "#S1 { dim = (5, 1); run = C; }",
   "#S2 { dim = (5, 4); run = C; }",
   "#S3 { dim = (3, 4, 5); run = C; }",
];
const names = [];

function add(name, dims, params, src, win) {
   const target = src ? `#${src}` : "#";
   lines.push(`#${name} { dim = ${dims}; ${params} run = ${target}${win}${BODY}; }`);
   names.push(name);
}

for (const [dk, dims] of Object.entries(DIMS)) {
   for (const [sk, src] of Object.entries(SOURCES)) {
      for (const [wk, win] of Object.entries(WINDOWS)) {
         const samples = src ? ["SOURCE", "DEST"] : ["SOURCE"];
         for (const sample of samples) {
            // Bound × coord_dom in F32; one I32 combination (3D is F32-only).
            for (const bound of ["WRAP", "CLAMP", "ZERO"]) {
               for (const cd of ["SIGNED", "UNIT"]) {
                  const name = `R_${dk}_${sk}_${wk}_${sample}_${bound}_${cd}_F32`;
                  add(name, dims, `sample = ${sample}; bound = ${bound}; coord_dom = ${cd};`, src, win);
               }
            }
            if (dk !== "d3") {
               add(`R_${dk}_${sk}_${wk}_${sample}_WRAP_SIGNED_I32`, dims,
                  `sample = ${sample}; mode = I32;`, src, win);
            }
         }
      }
   }
}

// C itself, per dimension and coord_dom (decision B moves a 2D field's C.z).
for (const [dk, dims] of Object.entries(DIMS)) {
   for (const cd of ["SIGNED", "UNIT"]) {
      lines.push(`#C_${dk}_${cd} { dim = ${dims}; coord_dom = ${cd}; run = C; }`);
      names.push(`C_${dk}_${cd}`);
   }
}

const { wgsl, rejected } = await runSketch(lines.join("\n"), { ticks: 0 });

await Deno.mkdir(outDir, { recursive: true });
const missing = [];
for (const name of names) {
   if (wgsl[name] != null) await Deno.writeTextFile(`${outDir}/${name}.wgsl`, wgsl[name]);
   else missing.push(name);
}
const report = [
   ...Object.entries(rejected).sort().map(([n, d]) => `${n}\n  ${d.join("\n  ").replace(/\n/g, "\n  ")}`),
   ...missing.filter((n) => !rejected[n]).map((n) => `${n}\n  (no kernel emitted)`),
];
await Deno.writeTextFile(`${outDir}/REJECTED.txt`, report.join("\n") + "\n");
console.log(`${names.length} fields: ${names.length - missing.length} kernels, ${Object.keys(rejected).length} rejected, ${missing.length} without a kernel → ${outDir}`);
