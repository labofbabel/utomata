/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/lights.js: up to four lights in a viewport. They must add
// up, pair with their directions, and take expressions like any property.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Lights: sums, pairs, expressions, mistakes";

const W = 48;
const TICKS = 6;
const SEEN = TICKS - 2;   // #A counts from 0, and #S reads the step before its own
const LEVEL = 1 / 255;    // a viewport draws in 8 bits

// A sphere and a bent sheet: the instance and the surface shader.
const SHAPES = {
   instances: "~s { type = INSTANCE; shape = SPHERE; dim = (3, 3); i_scale = 0.3; color = (0.9, 0.7, 0.5); }",
   surface: "~s { dim = (24, 24); position = (C.x, C.y, mlt(sin(mlt(C.x, 4)), 0.3)); color = (0.9, 0.7, 0.5); }",
};

const scene = (shape, props) => `
#A { dim = (1, 1); value_domain = REAL; run = add(#A[0, 0], 1); }
#S { dim = (${W}, ${W}); value_domain = REAL; run = ^cam; }
$u = (0.2, 0.4, 0.6);
${SHAPES[shape]}
^cam { position = (0.6, 0.5, 2); background = 0; fill = 0; ${props} }
`;

const LIGHTS = [
   ["(0.3, 0.1, 0.1)", "(1, -1, -0.5)"],
   ["(0.1, 0.3, 0.2)", "(-1, -0.2, -1)"],
   ["(0.2, 0.1, 0.3)", "(0, 1, -1)"],
   ["(0.3, 0.3, 0)", "(0.4, 0.2, -2)"],
];

// [label, light and direction, the same written another way]
const SAME = [
   ["arr() of one row", "light = arr((1, 0.5, 0.2)); light_direction = arr((1, 2, -3));", "light = (1, 0.5, 0.2); light_direction = (1, 2, -3);"],
   ["one colour for all", "light = (0.4, 0.3, 0.2); light_direction = arr((1, -1, -1), (-1, 0, -1));",
      "light = arr((0.4, 0.3, 0.2), (0.4, 0.3, 0.2)); light_direction = arr((1, -1, -1), (-1, 0, -1));"],
   ["one direction for all", "light = arr((0.5, 0, 0), (0, 0.5, 0)); light_direction = (1, -1, -1);", "light = (0.5, 0.5, 0); light_direction = (1, -1, -1);"],
   ["a black light", "light = arr((0.5, 0.4, 0.3), 0); light_direction = arr((1, -1, -1), 0);", "light = (0.5, 0.4, 0.3); light_direction = (1, -1, -1);"],
   ["uniforms", "light = arr($u, $u.x); light_direction = arr((1, -1, -1), (-1, 0, -1));",
      "light = arr((0.2, 0.4, 0.6), 0.2); light_direction = arr((1, -1, -1), (-1, 0, -1));"],
   ["cells in colours", "light = arr(mlt(#A[0, 0], 0.1), (0, 0, 0.5)); light_direction = arr((1, -1, -1), (-1, 0, -1));",
      `light = arr(${0.1 * SEEN}, (0, 0, 0.5)); light_direction = arr((1, -1, -1), (-1, 0, -1));`],
   ["cells in directions", "light = arr(0.5, (0, 0, 0.5)); light_direction = arr((1, -1, -1), (sub(#A[0, 0].x, 6), 0, -1));",
      `light = arr(0.5, (0, 0, 0.5)); light_direction = arr((1, -1, -1), (${SEEN - 6}, 0, -1));`],
];

// [properties, the code of the error]
const MISTAKES = [
   ["light = arr(1, 1, 1, 1, 1);", "WRONG_ARGUMENT_COUNT"],
   ["light = arr();", "WRONG_ARGUMENT_COUNT"],
   ["light = mlt(arr(1, 1), 0.5);", "MISPLACED_ARR"],
   ["light = arr(1, arr(1, 1));", "MISPLACED_ARR"],
   ["light = arr(1, 1).x;", "MISPLACED_ARR"],
   ["fill = arr(1, 1);", "MISPLACED_ARR"],
   ["light = arr(1, C);", "NOT_IN_VIEWPORT"],
   ["light = arr(1, 1); light_direction = arr(1, 1, 1);", "LIGHT_COUNT"],
];

export default async function lights(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const read = async (u) => {
      u.setOutput("read", { format: "RAW", onData() {} });
      return [...[await u.emit("read", "#S", {})].flat()[0].values].filter((_, i) => i % 4 < 3);
   };
   const picture = async (source) => {
      const u = new Utomata({ device });
      await u.init();
      const found = problems(u.compile(source, { set: true }));
      if (found.length) report.check(false, "compiles", found[0].message);
      await u.whenCompiled();
      await u.runBatch({ ticks: TICKS });
      const values = await read(u);
      u.destroy();
      return values;
   };
   const far = (a, b) => a.reduce((most, v, i) => Math.max(most, Math.abs(v - b[i])), 0);
   const list = (n, k) => `arr(${LIGHTS.slice(0, n).map((l) => l[k]).join(", ")})`;

   for (const shape of Object.keys(SHAPES)) {
      const alone = [];
      for (const [color, direction] of LIGHTS) {
         alone.push(await picture(scene(shape, `light = ${color}; light_direction = ${direction};`)));
      }
      check(`${shape}: every light reaches the picture`, alone.every((p) => Math.max(...p) > 0.05), alone.map((p) => Math.max(...p)).join());
      for (const n of [2, 3, 4]) {
         const together = await picture(scene(shape, `light = ${list(n, 0)}; light_direction = ${list(n, 1)};`));
         const sum = alone[0].map((_, i) => alone.slice(0, n).reduce((t, p) => t + p[i], 0));
         const d = far(together, sum);
         check(`${shape}: ${n} lights are the sum of each`, d < (n + 1) / 2 * LEVEL + 1e-5, `off by ${d}`);
      }
      for (const [label, props, written] of SAME) {
         const d = far(await picture(scene(shape, props)), await picture(scene(shape, written)));
         check(`${shape}: ${label}`, d < 1.01 * LEVEL, `off by ${d}`);
      }
   }

   // Editing the list in a running sketch leaves nothing of the old one.
   {
      const u = new Utomata({ device });
      await u.init();
      const four = scene("surface", `light = ${list(4, 0)}; light_direction = ${list(4, 1)};`);
      const live = scene("surface", `light = arr(mlt(#A[0, 0], 0.1), 1); light_direction = ${list(2, 1)};`);
      const one = scene("surface", `light = ${LIGHTS[0][0]}; light_direction = ${LIGHTS[0][1]};`);
      for (const source of [four, live, one]) {
         u.compile(source, { set: true });
         await u.whenCompiled();
         await u.runBatch({ ticks: TICKS });
      }
      const d = far(await read(u), await picture(one));
      check("from four lights to one", d === 0, `off by ${d}`);
      u.destroy();
   }

   for (const [props, code] of MISTAKES) {
      const u = new Utomata({ device });
      await u.init();
      const codes = problems(u.compile(`~s { dim = (4, 4); }\n^cam { ${props} }`, { set: true })).map((e) => e.code);
      check(`${props} is an error`, codes.length === 1 && codes[0] === code, codes.join() || "none");
      u.destroy();
   }
   {
      const u = new Utomata({ device });
      await u.init();
      const codes = problems(u.compile("#A { run = arr(1, 1); }\n~s { color = arr(1, 1); }")).map((e) => e.code);
      check("arr() in a field or a formation is an error", codes.join() === "MISPLACED_ARR,MISPLACED_ARR", codes.join() || "none");
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
