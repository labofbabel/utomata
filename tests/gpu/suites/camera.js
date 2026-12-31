/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/camera.js: a viewport's camera as fields and formations read
// it, ^cam.position: moved by numbers, by code and by hand.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, runSketch, near, fmt, problems } from "../harness.js";

export const title = "Reading the camera: ^cam.position";

const W = 16;
const CAM = "^cam { position = (1, -2, 3); look = (0.25, 0.5, -0.5); up = (0, 0, 4); projection = (0.5, 40, 0.25); }";

const same = (a, b, eps = 1e-4) => a?.every((v, i) => near(v, b[i], eps));

export default async function camera(report) {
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
   const cell = async (u, name = "B") => {
      u.setOutput("cell", { format: "RAW", onData: () => {} });
      const got = await u.emit("cell", `#${name}`, {});
      return [...(Array.isArray(got) ? got[0] : got).values.slice(0, 3)];
   };
   /** The middle pixel of a viewport. */
   const middle = async (u, name = "v") => {
      const target = device.createTexture({ size: [W, W], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const buffer = device.createBuffer({ size: 256 * W, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      u.getViewport(name).render(encoder, 0, { colorView: target.createView(), targetWidth: W, targetHeight: W });
      encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 256 }, [W, W]);
      await u._core._submitCommandEncoderSafely(encoder, { label: "camera test" });
      await buffer.mapAsync(GPUMapMode.READ);
      const at = 256 * (W / 2) + 4 * (W / 2);
      const pixel = [...new Uint8Array(buffer.getMappedRange()).slice(at, at + 3)].map((n) => n / 255);
      buffer.destroy();
      target.destroy();
      return pixel;
   };

   // ---- every value, in every place of a field --------------------------------
   for (const [expr, want] of [
      ["^cam.position", [1, -2, 3]],
      ["^cam.pos", [1, -2, 3]],
      ["^cam.look", [0.25, 0.5, -0.5]],
      ["^cam.up", [0, 0, 1]],
      ["^cam.projection", [0.5, 40, 0.25]],
      ["^cam.proj.z", [0.25, 0.25, 0.25]],
      ["^cam.position.zy", [3, -2, -2]],
      ["dst(^cam.position, ^cam.look)", Array(3).fill(Math.hypot(0.75, 2.5, 3.5))],
      ["#A.SUM(-1, 1){ ^cam.position }", [9, -18, 27]],
      ["LATT[C]{ ^cam.position }", [1, -2, 3]],
      ["add(^cam.position, mlt(^cam, 0))", [1, -2, 3]],
      ["^default.position", null],
   ]) {
      for (const mode of ["F32", "I32"]) {
         if (mode === "I32" && expr.startsWith("LATT")) continue;
         // I32 keeps its values within -1 to 1.
         const run = mode === "I32" ? `value_domain = SIGNED; run = mlt(${expr}, 0.02);` : `value_domain = REAL; run = ${expr};`;
         const { fields, rejected } = await runSketch(
            `#A { dim = (4, 4); set = 0; } #B { dim = (4, 4); mode = ${mode}; ${run} } ${CAM}`, { read: ["B"] });
         const got = fields.B?.at(1, 2).map((n) => (mode === "I32" ? n * 50 : n));
         const ok = want ? same(got, want, mode === "I32" ? 0.02 : 1e-3) : got?.every(Number.isFinite) && Math.hypot(...got) > 0;
         check(`${expr} in ${mode}`, ok, `${got && fmt(got)} ${JSON.stringify(rejected)}`);
      }
   }
   {
      const { fields } = await runSketch(`#B { dim = (2, 2); value_domain = REAL; set = ^cam.position; } ${CAM}`, { read: ["B"], ticks: 0 });
      check("in set", same(fields.B?.at(0), [1, -2, 3]), fmt(fields.B?.at(0)));
   }

   // ---- moved by code -----------------------------------------------------------
   const MOVED = `
#T { dim = (1, 1); value_domain = REAL; run = add(#, (1, 0.5, 0)); }
#B { dim = (2, 2); value_domain = REAL; run = ^cam.position; }
#S { dim = (2, 2); value_domain = REAL; run = add(#, ^cam.position); }
^cam { position = add(#T[0, 0], (0, 0, 7)); }`;
   const sums = [];
   for (const chunks of [[10], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [3, 7]]) {
      const u = await engine(MOVED);
      for (const ticks of chunks) await u.runBatch({ ticks });
      sums.push([await cell(u), await cell(u, "S")]);
      u.destroy();
   }
   // #T is 0 at step 0 and 9 after ten steps; a reader is one step behind.
   check("an expression: the camera of the step before", same(sums[0][0], [8, 4, 7]), fmt(sums[0][0]));
   check("an expression: each step once", same(sums[0][1], [36, 18, 63]), fmt(sums[0][1]));
   check("the same however the steps are grouped", sums.every((s) => JSON.stringify(s) === JSON.stringify(sums[0])), JSON.stringify(sums));

   {
      const u = await engine(`
#T { dim = (1, 1); value_domain = REAL; run = add(^cam.position, (1, 0, 0)); }
^cam { position = #T[0, 0]; }`);
      await u.runBatch({ ticks: 6 });
      check("a field that moves the camera it reads", same(await cell(u, "T"), [5, 0, 0]), fmt(await cell(u, "T")));
      u.destroy();
   }
   {
      const u = await engine("$p = (1, 2, 3); #B { dim = (2, 2); value_domain = REAL; run = ^cam.position; } ^cam { position = $p; }");
      await u.runBatch({ ticks: 2 });
      const before = await cell(u);
      u.setUniform("p", [4, 5, 6]);
      await u.runBatch({ ticks: 1 });
      check("a uniform", same(before, [1, 2, 3]) && same(await cell(u), [4, 5, 6]), fmt(await cell(u)));
      u.destroy();
   }

   // ---- moved by hand -------------------------------------------------------------
   for (const [label, position] of [["numbers", "(1, 2, 3)"], ["an expression", "add(#T[0, 0], (0, 0, 7))"]]) {
      const u = await engine(MOVED.replace(/position = .*;/, `position = ${position}; look = add(#T[0, 0], 1);`));
      const vp = u.getViewport("cam");
      await u.runBatch({ ticks: 3 });
      vp.setCameraPose({ eye: [-5, 6, 0.5] });
      await u.runBatch({ ticks: 4 });
      check(`moved by hand, over ${label}`, same(await cell(u), [-5, 6, 0.5]), fmt(await cell(u)));
      vp.resetCameraHome();
      await u.runBatch({ ticks: 1 });
      const want = position.startsWith("(") ? [1, 2, 3] : [6, 3, 7];
      check(`and back to ${label}`, same(await cell(u), want), fmt(await cell(u)));
      u.destroy();
   }

   {
      const READ = "#B { dim = (2, 2); value_domain = REAL; run = ^cam.position; }";
      const u = await engine(`${READ} ${CAM}`);
      const seen = [];
      for (const cam of [CAM, "^cam { position = add((4, 5, 5), (0, 0, 1)); }", "", CAM]) {
         u.compile(`${READ} ${cam}`);
         await u.whenCompiled();
         await u.runBatch({ ticks: 2 });
         seen.push((await cell(u)).map((n) => +n.toFixed(2)).join());
      }
      check("edited, removed and put back while it runs", seen.join(" | ") === "1,-2,3 | 4,5,6 | 0,0,2.41 | 1,-2,3", seen.join(" | "));
      u.destroy();
   }

   // ---- in a formation --------------------------------------------------------------
   const VIEW = "^v { position = (0, 0, 2); background = 0; light = 0; fill = 1; }";
   for (const [label, formation] of [
      ["the color of a surface", "~s { dim = (4, 4); color = ^cam.position; }"],
      ["the color of instances", "~s { type = INSTANCE; dim = (1, 1); color = ^cam.position; }"],
   ]) {
      const u = await engine(`${formation} ${VIEW} ^cam { position = (0.2, 0.4, 0.6); }`);
      const first = await middle(u);
      u.getViewport("cam").setCameraPose({ eye: [0.8, 0.6, 0.4] });
      const moved = await middle(u);
      check(label, same(first, [0.2, 0.4, 0.6], 0.01) && same(moved, [0.8, 0.6, 0.4], 0.01), `${fmt(first)}; moved ${fmt(moved)}`);
      u.destroy();
   }
   {
      const u = await engine(`
#T { dim = (1, 1); value_domain = REAL; run = add(#, 0.125); }
~s { dim = (4, 4); position = (0, 0, sub(^v.position.z, 2)); scale = ^v.look.x; color = ^v.position.x; }
^v { position = (#T[0, 0].x, 0, 5); look = (1, 0, 0); background = 0; light = 0; fill = 1; }`);
      await u.runBatch({ ticks: 5 });
      const seen = await middle(u);
      // Its own viewport's camera, as this picture has it: 4 steps of 0.125.
      check("the camera of the same picture", same(seen, [0.5, 0.5, 0.5], 0.01), fmt(seen));
      u.destroy();
   }

   // ---- what cannot be ----------------------------------------------------------------
   for (const [expr, message] of [
      ["^cam.position(1, 0)", "write it without coordinates"],
      ["^cam(1, 0).position", "write it without coordinates"],
      ["^cam.target", "has no .target"],
      ["^cam.light", "has no .light"],
   ]) {
      const u = await engine(`#B { run = ${expr}; } ${CAM}`);
      const got = problems(u.result).map((e) => e.message);
      check(`an error: ${expr}`, got.length === 1 && got[0].includes(message), got.join(" | "));
      u.destroy();
   }
   {
      const u = await engine(`${CAM} ^b { position = ^cam.position; }`);
      check("an error: a viewport that reads a viewport", problems(u.result).length === 1, problems(u.result).map((e) => e.message).join(" | "));
      u.destroy();
   }

   check("no GPU errors", errors.length === 0, errors[0]);
   device.removeEventListener("uncapturederror", onError);
}
