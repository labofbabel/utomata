/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/run-tests.mjs — these suites, in Deno.
//
//   npm run test:gpu                  (all suites)
//   npm run test:gpu -- bounds        (one suite)
//
// The same suites as index.html, compiled by naga instead
// of Chrome's Tint. Needs Deno and a GPU.

import { createReport } from "./harness.js";

const ALL = ["reducers", "bounds", "reducers-3d", "formations", "lattice", "pick", "lift", "random", "int", "textures", "live", "viewports", "control", "maps", "viewport-reads", "streams", "field-files", "idioms", "expressions", "camera", "triggers", "lights", "steps", "passes", "trigger-model", "whole-numbers", "edges", "repeats", "program-state", "uniforms"];
const names = Deno.args.length ? Deno.args : ALL;

const report = createReport((r) => {
   if (!r.ok) console.log(`FAIL  ${r.label}\n      ${r.detail.replace(/\n/g, "\n      ")}`);
});

for (const name of names) {
   const suite = await import(`./suites/${name}.js`);
   const before = report.results.length;
   await suite.default({ check: report.check });
   const mine = report.results.slice(before);
   console.log(`${suite.title ?? name}: ${mine.filter((r) => r.ok).length}/${mine.length}`);
}

console.log(`\n${report.passed} passed, ${report.failed} failed`);
if (report.failed) Deno.exit(1);
