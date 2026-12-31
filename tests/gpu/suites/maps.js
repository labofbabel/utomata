/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/maps.js: what a field reads of a viewport besides its
// colour: ^cam.depth, ^cam.normal, and the cells around.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Viewport depth and normals";

const N = 16;
// A cube of side 1 at the origin, filling the middle of the picture.
const CUBE = "~s { type = INSTANCE; shape = CUBE; dim = (1, 1); i_scale = 0.5; }";
const cam = (props) => `^cam { look = (0, 0, 0); background = (0.25, 0.5, 0.75); ${props} }`;
const FRONT = cam("position = (0, 0, 3); projection = (0.5, 20, 0.5);");
/** Fields hold -1 to 1 here, so depth is read as a part of 20. */
const field = (name, run, more = "") => `#${name} { dim = (${N}, ${N}); value_domain = SIGNED; ${more} run = ${run}; }`;
const DEPTH = "mlt(^cam.depth, 0.05)";

export default async function maps(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const open = async (source) => {
      const u = new Utomata({ device });
      await u.init();
      u.setOutput("read", { format: "RAW", onData() {} });
      const run = async (text) => {
         const r = u.compile(text, { set: true });
         if (problems(r).length) throw new Error(problems(r).map((e) => e.message ?? e).join("; "));
         await u.whenCompiled();
         await u.runBatch({ ticks: 2 });
      };
      await run(source);
      /** at(x, y) → [r, g, b] of a cell, y up. */
      const read = async (name) => {
         const got = await u.emit("read", `#${name}`, {});
         const { values } = Array.isArray(got) ? got[0] : got;
         const lanes = values.length / (N * N);
         return (x, y) => Array.from(values.subarray((y * N + x) * lanes, (y * N + x) * lanes + 3));
      };
      const textures = (name) => [...u.getField(name).viewportTextures].map(([k, t]) => (k === "cam" ? k : `${k}:${t.format}`)).sort().join();
      return { u, run, read, textures, close: () => u.destroy() };
   };
   const near = (a, b, tolerance = 2e-3) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= tolerance);
   const show = (v) => v.map((n) => +n.toFixed(4)).join();
   const mid = N / 2;

   // ---- depth ---------------------------------------------------------------
   for (const [label, camera, front] of [
      ["perspective", FRONT, 2.5],
      ["orthographic", cam("position = (0, 0, 3); projection = (0.5, 20, 0);"), 2.5],
      ["computed camera", cam("position = (0, 0, add($d.x, 1)); projection = (0.5, mlt($d.x, 10), 0.5);"), 2.5],
   ]) {
      const t = await open(`$d = (2, 2, 2);\n${CUBE}\n${camera}\n${field("D", DEPTH)}`);
      const at = await t.read("D");
      check(`${label}: distance to the cube, in every channel`, near(at(mid, mid), Array(3).fill(front / 20)), show(at(mid, mid)));
      check(`${label}: the far plane where nothing is drawn`, near(at(0, 0), [1, 1, 1]), show(at(0, 0)));
      check(`${label}: only a depth texture exists`, t.textures("D") === "cam.depth:r32float", t.textures("D"));
      t.close();
   }
   {
      // Neighbouring distances that 16 bits could not tell apart.
      const t = await open(`~s { dim = (2, 2); position = (0, 0, 0); disp = (C.x, C.y, mlt(C.x, 0.001)); scale = 3; }\n${
         cam("position = (0, 0, 10); projection = (1, 20, 0.1);")}\n${field("D", "mlt(sub(^cam.depth, 10), 100)")}`);
      const at = await t.read("D");
      const row = Array.from({ length: N }, (_, x) => at(x, mid)[0]);
      check("a slope of a thousandth is smooth", row.every((v, x) => x === 0 || v < row[x - 1]), show(row));
      t.close();
   }

   // ---- normals -------------------------------------------------------------
   for (const [label, eye, normal] of [
      ["front", "(0, 0, 3)", [0, 0, 1]], ["right", "(3, 0, 0)", [1, 0, 0]], ["below", "(0, -3, 0.001)", [0, -1, 0]],
   ]) {
      const t = await open(`${CUBE}\n${cam(`position = ${eye};`)}\n${field("N", "^cam.normal")}`);
      const at = await t.read("N");
      check(`normals from the ${label} are in the world`, near(at(mid, mid), normal), show(at(mid, mid)));
      check(`... and 0 where nothing is drawn`, near(at(0, 0), [0, 0, 0]), show(at(0, 0)));
      check("... from their own texture", t.textures("N") === "cam.normal:rgba16float", t.textures("N"));
      t.close();
   }
   for (const shade of ["FACE", "SMOOTH"]) {
      const s = Math.SQRT1_2;
      const t = await open(`~s { dim = (8, 8); disp = (C.x, C.y, C.x); shade = ${shade}; }\n${FRONT}\n${field("N", "^cam.normal")}`);
      const at = await t.read("N");
      check(`a slanted surface, ${shade}, faces the camera`, near(at(mid, mid), [-s, 0, s]), show(at(mid, mid)));
      t.close();
   }

   // ---- with colour ---------------------------------------------------------
   {
      const t = await open(`${CUBE}\n${FRONT}\n${field("C", "^cam")}\n${field("D", DEPTH)}\n${field("N", "^cam.normal")}
${field("ALL", `(^cam.g, ${DEPTH}.x, ^cam.normal.z)`)}\n${field("HAZE", `mix(^cam, (1, 0, 0), ${DEPTH})`)}`);
      const [c, d, n, all, haze] = await Promise.all(["C", "D", "N", "ALL", "HAZE"].map(t.read));
      const cells = Array.from({ length: N * N }, (_, i) => [i % N, Math.floor(i / N)]);
      check("read together they are what each is alone",
         cells.every(([x, y]) => near(all(x, y), [c(x, y)[1], d(x, y)[0], n(x, y)[2]], 0)), show(all(mid, mid)));
      check("... in three textures", t.textures("ALL") === "cam,cam.depth:r32float,cam.normal:rgba16float", t.textures("ALL"));
      check("a field that reads colour has that alone", t.textures("C") === "cam", t.textures("C"));
      check("haze by depth", cells.every(([x, y]) => {
         const k = d(x, y)[0], from = c(x, y);
         return near(haze(x, y), [from[0] * (1 - k) + k, from[1] * (1 - k), from[2] * (1 - k)]);
      }), show(haze(mid, mid)));

      t.u.getViewport("cam").setFormationLabelsEnabled(true);
      await t.u.runBatch({ ticks: 2 });
      const [d2, n2] = [await t.read("D"), await t.read("N")];
      check("labels leave depth and normals alone", cells.every(([x, y]) => near(d(x, y), d2(x, y), 0) && near(n(x, y), n2(x, y), 0)));
      t.close();
   }

   // ---- neighbours ----------------------------------------------------------
   {
      for (const [label, map, scale] of [["colour", "", 1], ["depth", ".depth", 0.05], ["normal", ".normal", 1]]) {
         const at = (coords) => `mlt(^cam${map}${coords}, ${scale})`;
         const scene = `~s { type = INSTANCE; shape = CUBE; dim = (1, 1); i_scale = 0.4; position = (0.3, 0.5, 0); color = (1, 0.5, 0); }\n${FRONT}`;
         const t = await open([scene, field("A", at("")), field("R", at("(2, 0)")), field("U", at("(0, 3)")), field("L", at("(-1)")),
            field("Z", at("[0.2, 0.4]")), field("WRAP", at("(0, 3)"), "bound = ZERO;")].join("\n"));
         const [a, r, up, l, z, wrap] = await Promise.all(["A", "R", "U", "L", "Z", "WRAP"].map(t.read));
         const cells = Array.from({ length: N * N }, (_, i) => [i % N, Math.floor(i / N)]);
         const edge = (v) => Math.min(N - 1, Math.max(0, v));
         const moved = (b, dx, dy) => cells.every(([x, y]) => near(b(x, y), a(edge(x + dx), edge(y + dy)), 0));
         check(`${label}: (2, 0) is two cells to the right, (0, 3) three up, (-1) is (-1, -1)`, moved(r, 2, 0) && moved(up, 0, 3) && moved(l, -1, -1));
         check(`${label}: the picture ends at its edge, whatever the boundary`, moved(wrap, 0, 3));
         const cell = (v) => Math.round((v * 0.5 + 0.5) * (N - 1));
         check(`${label}: [x, y] is one place for all`, cells.every(([x, y]) => near(z(x, y), a(cell(0.2), cell(0.4)), 0)), show(z(0, 0)));
         t.close();
      }
   }

   // ---- where expressions go ------------------------------------------------
   {
      const t = await open(`${CUBE}\n${FRONT}\n${field("D", DEPTH)}\n${field("I", DEPTH, "mode = I32;")}
${field("SUM", `#D.MAX[(-1, -1), (1, 1)]{ ${DEPTH} }`)}\n&d = ${DEPTH};\n${field("M", "&d")}`);
      const [d, i, sum, m] = await Promise.all(["D", "I", "SUM", "M"].map(t.read));
      check("integer fields read them", near(i(mid, mid), d(mid, mid)), show(i(mid, mid)));
      check("... and so do reducers and macros", near(sum(mid, mid), d(mid, mid)) && near(m(mid, mid), d(mid, mid)), show(sum(mid, mid)));
      t.close();
   }

   // ---- live ----------------------------------------------------------------
   {
      const t = await open(`${CUBE}\n${FRONT}\n${field("A", "^cam")}`);
      const pipelines = () => [...t.u.listFormations()[0].impl.pipelines.keys()].join();
      check("nothing is built for maps nobody reads", pipelines() === "color", pipelines());
      await t.run(`${CUBE}\n${FRONT}\n${field("A", "^cam.normal")}`);
      const at = await t.read("A");
      check("an edit that starts to read them gets them", near(at(mid, mid), [0, 0, 1]), show(at(mid, mid)));
      check("... and lets the colour texture go", t.textures("A") === "cam.normal:rgba16float", t.textures("A"));
      for (const size of ["0.4", "0.3"]) await t.run(`${CUBE.replace("0.5", size)}\n${FRONT}\n${field("A", "^cam")}`);
      check("later pipelines are only for what is still read", pipelines() === "color", pipelines());
      t.close();
   }

   // ---- errors --------------------------------------------------------------
   {
      const u = new Utomata({ device });
      await u.init();
      for (const [run, says] of [
         ["^cam.w", "^cam.depth"], ["^cam.xw", "^cam.depth"], ["^cam.a", "^cam.depth"], ["^cam(1, 0).depth", "^cam.depth(…)"],
         ["^cam(1, 0, 0)", "at most two"], ["^cam.xg", "no .xg"], ["^cam.dept", "no .dept"],
      ]) {
         const message = problems(u.compile(`${FRONT}\n#A { run = ${run}; }`)).map((e) => e.message).join();
         check(`${run} is an error that helps`, message.includes(says), message);
      }
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
