/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/viewport-reads.js: a viewport reads as a 2D field with
// bound = CLAMP that holds the same drawing, in 1D, 2D and 3D fields.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Viewports read like 2D fields";

const SCENE = `~s { dim = (12, 12); position = (C.x, C.y, mlt(C.x, 0.4)); color = add(0.5, mlt(C, 0.4)); }
~b { type = INSTANCE; dim = (3, 2); shape = CUBE; i_scale = 0.4; color = (0.9, 0.4, 0.2); }
^v { position = (0.4, 0.3, 2.2); background = (0.1, 0.2, 0.3); light = 0.5; fill = 0.5; }
`;
// @ is what is read. No sample lies on the border of two cells.
const READS = ["@", "@[C]", "@[C.x, C.y]", "@[C.x, C.y, C.z]", "@[0.11, -0.23]", "@[0.11, -0.23, 0.7]", "@[0.31]", "@[C.y, C.x]",
   "@[mlt(C.x, 0.53), mlt(C.y, 0.71)]", "@[C.z, C.y]", "@[C.x, C.z]", "@[1.53, 0.1]", "@[-3, -1.2]",
   "@(1, 0)", "@(0, 1)", "@(-2, 1)", "@(1)", "@(1, 0, 0)", "@(0, 0, 1)", "@(40, 40)", "@(-40, 2)", "@.zyx",
   "@(mlt(idx(C).x, -1), 0)", "mlt(@, C.z)", "pick(idx(C).z, @, 0.5, @(1, 0), @[C.y, C.x])",
   "#.SUM((-1, -1, 0), (1, 1, 0)){ mlt(@, 0.1) }", "#.MAX((0), (0)){ @[mlt(U.x, 0.5), 0.1] }"];
const LATT = "LATT[mlt((C.x, C.y, 0), 3)]{ mlt(R, @.x) }";
const MAPS = [["", ""], [".depth", "mlt(@, 0.05)"], [".normal", ""]];

// [label, the field that reads, the size of its drawing]
const SIZES = [
   ["1D", "16", "(16, 16)"], ["1D, odd", "9", "(9, 9)"], ["1D, upright", "(1, 16)", "(16, 16)"], ["one cell", "1", "1"],
   ["2D", "(9, 7)", "(9, 7)"], ["2D, even", "(8, 12)", "(8, 12)"], ["3D", "(9, 7, 4)", "(9, 7)"], ["3D, one row", "(8, 1, 3)", "(8, 8)"],
];
// [label, of the field that reads, of the one that holds the drawing]
const KINDS = [
   ["", "", ""], ["I32", "mode = I32;", ""], ["UNIT coordinates", "coord_domain = UNIT;", "coord_domain = UNIT;"],
   ["DEST", "sample = DEST; bound = CLAMP;", ""], ["ZERO", "bound = ZERO;", ""],
];

export default async function viewportReads({ check }) {
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const run = async (source, scene = SCENE) => {
      const u = new Utomata({ device });
      await u.init();
      u.setOutput("read", { format: "BIN", onData() {} });
      u.compile(scene + source, { set: true });
      const said = problems(await u.whenCompiled());
      await u.runBatch({ ticks: 4 });
      const read = async (name) => [await u.emit("read", `#${name}`, {})].flat(3).filter(Boolean).flatMap((plane) => [...plane.values]);
      return { u, said, read };
   };

   for (const [size, dim, drawing] of SIZES) {
      for (const [kind, reader, holder] of KINDS) {
         if (kind && !["1D", "2D", "3D"].includes(size)) continue;
         for (const [map, wrapped] of MAPS) {
            if (map && kind && kind !== "I32") continue;
            const reads = map ? READS.slice(0, 20) : kind === "I32" ? READS : [...READS, LATT];
            const label = [size, kind, map].filter(Boolean).join(", ");
            const domain = kind === "I32" ? "SIGNED" : "REAL";
            // One field makes all reads, a different one at each step.
            const [field, viewport] = ["#p", `^v${map}`].map((source) => reads
               .map((read) => read.replaceAll("@", source)).map((expr) => (wrapped ? wrapped.replace("@", expr) : expr)));
            const reading = (name, list) => `#${name} { dim = ${dim}; value_domain = ${domain}; ${reader} run = pick(mod(step, ${list.length}), ${list.join(", ")}); }`;
            const t = await run(`#p { dim = ${drawing}; value_domain = REAL; bound = CLAMP; ${holder} run = ^v${map}; }
${reading("f", field)}\n${reading("g", viewport)}`);
            check(!t.said.length, `${label}: compiles`, t.said.map((m) => m.message).join("; ").slice(0, 300));
            const seen = new Set();
            for (let n = 0; n < reads.length; n++) {
               await t.u.runBatch({ ticks: 1 });
               const read = reads[t.u.getField("f").step % reads.length];
               seen.add(read);
               const [a, b] = await Promise.all([t.read("f"), t.read("g")]);
               const off = a.filter((v, k) => !(Math.abs(v - b[k]) < 1e-3)).length;
               check(a.length > 0 && a.length === b.length && !off, `${label}: ${read}`, `${off} of ${a.length} differ`);
            }
            check(seen.size === reads.length, `${label}: all were read`, `${seen.size} of ${reads.length}`);
            t.u.destroy();
         }
      }
   }

   // The rule in `set`, which runs before the first step.
   for (const [size, dim] of [["1D", "16"], ["2D", "(9, 7)"], ["3D", "(9, 7, 4)"]]) {
      const t = await run(`#a { dim = ${dim}; value_domain = REAL; set = ^v(1, 0); run = #; }\n#b { dim = ${dim}; value_domain = REAL; run = ^v(1, 0); }`);
      const [a, b] = [await t.read("a"), await t.read("b")];
      check(a.length > 0 && a.every((v, i) => Math.abs(v - b[i]) < 1e-5) && a.some((v, i) => v !== a[i % 4]), `${size}: in set`);
      t.u.destroy();
   }

   // A row of cells sees the middle of a square drawing, also one of more cells than its rows.
   for (const n of [64, 1500]) {
      const t = await run(`#row { dim = ${n}; value_domain = REAL; run = ^c.depth; }
^c { position = (0, 0, 3); look = (0, 0, 0); projection = (0.5, 20, 0); }`, "~b { type = INSTANCE; dim = (1, 1); shape = CUBE; i_scale = 0.5; }\n");
      const row = await t.read("row");
      const wide = row.filter((v, i) => i % 4 === 0 && v < 19).length / n;
      check(wide > 0.4 && wide < 0.6, `a row of ${n} sees the scene`, `${(100 * wide).toFixed()}% of its width`);
      t.u.destroy();
   }

   // One drawing serves all fields of its size, in a step where they all read one state.
   {
      const field = (name, dim, run) => `#${name} { dim = ${dim}; value_domain = REAL; run = ${run}; }`;
      const reads = [field("a", "(9, 7)", "add(^v, mlt(#a, 0.1))"), field("b", "(9, 7)", "add(^v, mlt(#b, 0.1))"), field("both", "(9, 7)", "add(^v, ^v.depth)"),
         field("depth", "(9, 7)", "^v.depth"), field("deep", "(9, 7, 2)", "^v.normal"), field("other", "(8, 7)", "^v"), field("late", "(9, 7)", "^v").replace("run", "every = 2; run")];
      // #a is in the scene too, so what is drawn changes with every step.
      const moving = `${SCENE}~m { position = (0, 0, 0.5); scale = 0.5; color = #a; }\n`;
      const all = await run(reads.join("\n"), moving);
      const values = {};
      for (const name of ["a", "b", "both", "depth", "deep", "other", "late"]) values[name] = await all.read(name);
      check(values.a.length > 0 && values.a.every((v, i) => v === values.b[i]), "two fields of one size see the same");
      let draws = 0;
      const vp = all.u.getViewport("v");
      const render = vp.render;
      vp.render = function (...args) { draws++; return render.apply(this, args); };
      await all.u.runBatch({ ticks: 2 });
      // #a, #both and #deep draw something new, #other has a size of its own; #b, #depth and #late copy.
      check(draws === 8, "a drawing is made once", `${draws} in 2 steps`);
      all.u.destroy();
      for (const [i, name] of ["a", "b", "both", "depth", "deep", "other", "late"].entries()) {
         const alone = await run(name === "a" ? reads[0] : `${reads[0].replace("(9, 7)", "(9, 7)")}\n${reads[i]}`, moving);
         const got = await alone.read(name);
         check(got.length > 0 && got.every((v, k) => v === values[name][k]), `#${name} is the same with and without the others`);
         alone.u.destroy();
      }
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check(!errors.length, "no GPU errors", errors[0] ?? "");
}
