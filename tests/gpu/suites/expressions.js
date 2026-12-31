/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/expressions.js: expressions in viewport properties. The
// picture must be the one the same numbers give when written out, at once.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, problems } from "../harness.js";

export const title = "Viewport expressions: exact pictures, drags, edits";

const W = 64;
const TICKS = 12;
const LAST = TICKS - 1;   // #A counts from 0

const SCENE = `
#A { dim = (4, 4); value_domain = REAL; run = (add(#A[0, 0], 1), 3, -2); }
#I { dim = (1, 1); mode = I32; value_domain = SIGNED; set = (0.5, 0.25, 0.9); }
$u = (2, 3, 4);
~s { type = INSTANCE; shape = CUBE; dim = (8, 8); i_scale = 0.1; shade = LIT; color = add(mlt(C, 0.5), 0.5); }
`;

// [label, expressions, the same written out]
const SAME = [
   ["a cell times a number", "look = mlt(#A[0, 0], (0.02, 0.05, 0.1));", `look = (${0.02 * LAST}, 0.15, -0.2);`],
   ["an expression in a vector", "position = (add(0.3, mlt(#A[0, 0].x, 0.05)), 0.2, 1.5);", `position = (${0.3 + 0.05 * LAST}, 0.2, 1.5);`],
   ["step", "position = (div(step, 20), 0.1, 2);", `position = (${LAST / 20}, 0.1, 2);`],
   ["#A.step and #A.dim", "position = (div(#A.step, 20), div(#A.dim.x, 10), 2);", `position = (${LAST / 20}, 0.4, 2);`],
   ["a uniform in a function", "position = mlt($u, 0.5);", "position = (1, 1.5, 2);"],
   ["a cell of an I32 field", "position = #I[0, 0];", "position = (0.5, 0.25, 0.9);"],
   ["an absolute reducer", "position = add((0, 0, 2), mlt(0.02, #A.AVG[(-1, -1), (1, 1)]{ V }.x));", `position = (${0.02 * LAST}, ${0.02 * LAST}, ${2 + 0.02 * LAST});`],
   ["background", "background = div(#A[0, 0].x, 40);", `background = ${LAST / 40};`],
   ["orthographic", "position = (0.3, 0.2, 1.5); projection = mlt((1, 50, 0), (0.1, 1, 1));", "position = (0.3, 0.2, 1.5); projection = (0.1, 50, 0);"],
   ["a wide lens", "position = (0.3, 0.2, 1.5); projection = (0.1, 50, add(0.5, 0.2));", "position = (0.3, 0.2, 1.5); projection = (0.1, 50, 0.7);"],
   ["up", "up = add((1, 1, 0), 0);", "up = (1, 1, 0);"],
   ["light, fill and direction", "position = (1, 1, 2); light = mlt((1, 0.5, 0.2), 1); fill = add(0.1, 0.1); light_direction = mlt((1, 2, 3), 1);",
      "position = (1, 1, 2); light = (1, 0.5, 0.2); fill = 0.2; light_direction = (1, 2, 3);"],
];

const NOT_ALLOWED = ["look = C;", "look = V;", "look = #A;", "look = #[0, 0];", "look = #A(1, 0);", "look = ^default;", "look = idx(1);",
   "look = #A[C.x, 0];", "look = #A.AVG(-1, 1){ V };", "look = foo(1);"];

export default async function expressions(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   const engine = async (source) => {
      const u = new Utomata({ device });
      await u.init();
      const result = u.compile(source, { set: true });
      await u.whenCompiled();
      return Object.assign(u, { result });
   };
   const shot = async (u, name = "v") => {
      const target = device.createTexture({ size: [W, W], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const buffer = device.createBuffer({ size: W * W * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      u.getViewport(name).render(encoder, 0, { colorView: target.createView(), targetWidth: W, targetHeight: W });
      encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: W * 4 }, [W, W]);
      await u._core._submitCommandEncoderSafely(encoder, { label: "expressions test" });
      await buffer.mapAsync(GPUMapMode.READ);
      const pixels = new Uint8Array(buffer.getMappedRange().slice(0));
      buffer.destroy();
      target.destroy();
      return pixels;
   };
   /** Largest channel difference between two pictures. */
   const apart = (a, b) => a.reduce((most, v, i) => Math.max(most, Math.abs(v - b[i])), 0);
   const pixelsApart = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 1 ? 1 : 0), 0);
   const settled = () => new Promise((r) => setTimeout(r, 40));

   const still = await engine(`${SCENE}^v { }`);
   const plain = await shot(still);
   still.destroy();

   for (const [label, source, written] of SAME) {
      const u = await engine(`${SCENE}^v { ${source} }`);
      const w = await engine(`${SCENE}^v { ${written} }`);
      await u.runBatch({ ticks: TICKS });
      await w.runBatch({ ticks: TICKS });
      const [a, b] = [await shot(u), await shot(w)];
      // Rounding may move an edge pixel; the pictures are otherwise the same.
      check(label, problems(u.result).length === 0 && pixelsApart(a, b) <= 12 && apart(b, plain) > 8,
         `${pixelsApart(a, b)} of ${a.length} differ; ${problems(u.result)[0]?.message ?? ""}`);
      u.destroy();
      w.destroy();
   }

   for (const source of NOT_ALLOWED) {
      const u = await engine(`${SCENE}^v { ${source} }`);
      check(`an error: ${source}`, problems(u.result).length === 1, problems(u.result).map((e) => e.message).join(" | "));
      u.destroy();
   }

   // ---- the camera, told to JavaScript --------------------------------------
   for (const [label, props, moves] of [
      ["an expression", "position = (add(#A[0, 0].x, 1), 1, 2); up = add((1, 2, 0.3), 0);", true],
      ["a uniform", "position = $u;", true],
      ["an expression that stays", "position = add((1, 1, 2), 0); up = add((1, 2, 0.3), 0);", false],
      ["numbers", "position = (1, 1, 2);", false],
   ]) {
      const u = await engine(`${SCENE}^v { ${props} }`);
      const vp = u.getViewport("v");
      u._core.getControlViewport = () => "v";   // there is no canvas here
      const seen = [];
      const draw = async () => { await shot(u); await settled(); };
      await draw();
      u.onRendererEvent("viewport.camera", ({ eye }) => seen.push(eye.join()));
      for (let i = 0; i < 4; i++) {
         await u.stepOnce();
         u.setUniform("u", [i, 1, 2]);
         await draw();
      }
      const now = vp.getCameraPose().eye.join();
      check(`${label}: viewport.camera fires when the camera moves`,
         moves ? new Set(seen).size === seen.length && seen.length >= 3 && seen.at(-1) === now : seen.length === 0, `${seen.length}: ${seen.join(" | ")}`);
      check(`${label}: getActiveCameraState() is the camera`, u.getActiveCameraState().position.join() === now, `${u.getActiveCameraState().position}`);

      vp.setCameraPose({ eye: [0.5, 0, 1.5] }, { emit: false });
      seen.length = 0;
      await u.stepOnce();
      u.setUniform("u", [9, 1, 2]);
      await draw();
      check(`${label}: silent while a person holds the camera`, seen.length === 0 && !vp.followsCode(), seen.join(" | "));
      u.destroy();
   }

   // ---- drag and reset ------------------------------------------------------
   for (const [label, position] of [["an expression", "add($u, 0)"], ["a uniform", "$u"]]) {
      const u = await engine(`${SCENE}^v { position = ${position}; look = (0, 0, 0); }`);
      const vp = u.getViewport("v");
      const eye = () => vp.getCameraPose().eye.map((n) => +n.toFixed(4)).join();
      const code = await shot(u);
      await settled();
      check(`${label}: controllers see the camera`, eye() === "2,3,4", eye());

      vp.setCameraPose({ eye: [0.5, 0, 1.5], target: [0, 0, 0], up: [0, 1, 0] });
      const dragged = await shot(u);
      await settled();
      await shot(u);
      check(`${label}: a drag moves it, and it stays`, apart(dragged, code) > 8 && eye() === "0.5,0,1.5", eye());

      u.setUniform("u", [1, 1, 2]);
      vp.resetCameraHome();
      const w = await engine(`${SCENE}^v { position = (1, 1, 2); look = (0, 0, 0); }`);
      const back = await shot(u);
      check(`${label}: reset returns to what the code gives now`, pixelsApart(back, await shot(w)) <= 12);
      w.destroy();

      vp.setCameraPose({ eye: [0.5, 0, 1.5] });
      u.compile(`${SCENE}^v { position = ${position}; look = (0, 0, 0); background = (0.2); }`);
      await u.whenCompiled();
      await shot(u);
      await settled();
      check(`${label}: editing the viewport resets it too`, eye() !== "0.5,0,1.5", eye());
      u.destroy();
   }

   // ---- edits ---------------------------------------------------------------
   {
      const colour = async (u) => (await shot(u))[0];
      const make = (field, bg) => `${field}\n^v { background = ${bg}; }`;
      const F = (dim, v, more = "") => `#A { dim = ${dim}; value_domain = SIGNED; ${more} set = ${v}; run = ${v}; }`;
      const u = await engine(make(F("(4, 4)", "0.2"), "mlt(#A[0, 0], 2)"));
      const run = async (source) => { u.compile(source); await u.whenCompiled(); await u.runBatch({ ticks: 3 }); return colour(u); };
      await u.runBatch({ ticks: 3 });
      check("a field drives the background", (await colour(u)) === 102, `${await colour(u)}`);

      u.compile(make(F("(4, 4)", "0.2"), "mlt(#A[0, 0], 3)"));
      const during = await colour(u);
      check("an edited expression keeps the last picture while it compiles", during === 102, `${during}`);
      await u.whenCompiled();
      check("... then changes", (await colour(u)) === 153, `${await colour(u)}`);

      const got = [
         await run(make(F("(9, 5)", "0.1"), "mlt(#A[0, 0], 3)")),
         await run(make(F("(9, 5)", "0.2", "mode = I32;"), "mlt(#A[0, 0], 3)")),
         await run(make(F("(4, 4, 4)", "0.1"), "mlt(#A[0, 0, 0], 3)")),
         await run(make(F("(4, 4)", "0.2"), "mlt(#A[0, 0], 3)")),
      ];
      check("the field changes size, mode and depth", got.every((v, i) => Math.abs(v - [77, 153, 77, 153][i]) <= 1), got.join());

      const [gone, fallback] = [
         await run("^v { background = mlt(#A[0, 0], 0.5); }"),
         await run("^v { background = mlt(#default[0, 0], 0.5); }"),
      ];
      check("the field goes away: #default is read", gone === fallback, `${gone}, ${fallback}`);
      u.destroy();
   }

   // ---- a field that reads the viewport -------------------------------------
   {
      const u = await engine(`#N { dim = (1, 1); value_domain = REAL; run = add(#N[0, 0], 0.01); }
^v { background = mlt(#N[0, 0], 1); }
#R { dim = (4, 4); value_domain = REAL; run = ^v; }`);
      await u.runBatch({ ticks: 21 });
      u.setOutput("read", { format: "RAW", onData() {} });
      const got = [await u.emit("read", "#R", {})].flat()[0].values[0];
      check("a field sees the viewport as of the tick before", Math.abs(got - 0.19) < 0.003, `${got}`);
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
