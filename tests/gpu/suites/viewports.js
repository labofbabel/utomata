/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/viewports.js: the default viewport's grid and axes, and
// viewports as field inputs while things compile and change size.

import { Utomata } from "../../../src/index.js";
import { gpuDevice } from "../harness.js";

export const title = "Viewports: grid, depth buffers, compiling formations";

const W = 256;
const FLAT = `~s { dim = (16, 16); col = add(mlt(C, 0.5), 0.5); }`;

async function engine(device, source, options = {}) {
   const u = new Utomata({ device, ...options });
   await u.init();
   u.compile(source, { set: true });
   await u.whenCompiled();
   return u;
}

/** The viewport's pixels as the canvas would show them. */
async function shot(u, device, { name, overlay = true } = {}) {
   const target = device.createTexture({
      size: [W, W],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
   });
   const buffer = device.createBuffer({ size: W * W * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
   const encoder = device.createCommandEncoder();
   u.getViewport(name).render(encoder, 0, {
      colorView: target.createView(), targetWidth: W, targetHeight: W, includeDebugOverlay: overlay,
   });
   encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: W * 4 }, [W, W]);
   await u._core._submitCommandEncoderSafely(encoder, { label: "viewports test" });
   await buffer.mapAsync(GPUMapMode.READ);
   const pixels = new Uint32Array(buffer.getMappedRange().slice(0));
   buffer.destroy();
   target.destroy();
   return pixels;
}

// Alpha holds depth.
const rgb = (pixel) => pixel & 0xffffff;

const differing = (a, b) => a.reduce((n, v, i) => n + (v !== b[i] ? 1 : 0), 0);

/** Pixels the grid and axes add to the viewport's picture. */
async function guides(u, device, name) {
   return differing(await shot(u, device, { name }), await shot(u, device, { name, overlay: false }));
}

async function read(u, name) {
   u.setLogBinding("read", { format: "RAW", onData: () => {} });
   const got = await u.emitLog("read", `#${name}`, {});
   return Array.from((Array.isArray(got) ? got[0] : got).values);
}

/** A device whose render pipelines take `ms` to build. */
async function slowDevice(ms) {
   const real = await gpuDevice();
   return new Proxy(real, {
      get(target, key) {
         if (key === "createRenderPipelineAsync") {
            return async (d) => {
               await new Promise((r) => setTimeout(r, ms));
               return target.createRenderPipelineAsync(d);
            };
         }
         const value = target[key];
         return typeof value === "function" ? value.bind(target) : value;
      },
   });
}

export default async function viewports(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);

   // ---- grid and axes -------------------------------------------------------
   {
      const u = await engine(device, "");
      const grid = await guides(u, device);
      check("an empty default viewport shows the grid", grid > 500, `${grid} pixels`);

      const vp = u.getViewport();
      vp.setGridType("xz");
      u.setOverlay(false);
      check("setOverlay(false) hides it", (await guides(u, device)) === 0);
      check("... and keeps the grid type", vp.getGridType() === "xz", vp.getGridType());
      vp.setGridType("none");
      u.setOverlay(true);
      check("setOverlay(true) respects grid type none", (await guides(u, device)) === 0);
      vp.setGridType("xy");
      check("the grid comes back", (await guides(u, device)) === grid);
      u.destroy();
   }
   {
      const u = await engine(device, "", { overlay: false });
      u.getViewport().setGridType("xy");
      check("overlay: false stays off when a grid type is set", (await guides(u, device)) === 0);
      u.destroy();
   }
   {
      const u = await engine(device, `${FLAT}\n^v { }`);
      check("a flat surface covers the grid in its plane", (await guides(u, device)) === 0);
      check("a named viewport has no grid", (await guides(u, device, "v")) === 0);

      // Tilted, in perspective and orthographic: no line may break up on the
      // surface. Seen from either side, the picture inside it is only surface.
      for (const [label, eye, projection] of [
         ["tilted", [1.4, -2.2, 1.2], 0.5],
         ["at a low angle", [0.3, -2.4, 0.35], 0.5],
         ["from behind", [1, -1.5, -1.8], 0.5],
         ["orthographic", [1.4, -2.2, 1.2], 0],
      ]) {
         const vp = u.getViewport();
         vp.update({ camera: { eye, target: [0, 0, 0], projection: [0.1, 100, projection] } });
         const plain = await shot(u, device, { overlay: false });
         const drawn = await shot(u, device);
         const back = plain[0];
         let on = 0, off = 0;
         for (let i = 0; i < plain.length; i++) {
            if (plain[i] === drawn[i]) continue;
            if (plain[i] === back) off++; else on++;
         }
         // The z axis stands in front of the surface; it is one thin line.
         check(`grid behind a flat surface, ${label}`, off > 100 && on < 80, `${on} over it, ${off} around it`);
      }
      u.destroy();
   }

   // ---- depth buffers -------------------------------------------------------
   {
      const u = await engine(device, `${FLAT}
#A { dim = (64, 64); run = ^default; }
#B { dim = (32, 32); run = ^default; }`);
      await u.runBatch({ ticks: 3 });
      const depth = u.getViewport()._depthTextures;
      const before = [...depth.values()];
      await u.runBatch({ ticks: 5 });
      check("one depth buffer per size, reused", depth.size === 2 && before.every((t) => [...depth.values()].includes(t)), `${depth.size}`);

      for (let i = 0; i < 8; i++) {
         u.compile(`${FLAT}\n#A { dim = (${40 + i}, 40); run = ^default; }\n#B { dim = (32, 32); run = ^default; }`);
         await u.whenCompiled();
         await u.runBatch({ ticks: 2 });
      }
      check("old sizes are released", depth.size <= 4, `${depth.size}`);
      u.destroy();
   }

   // ---- compiling formations ------------------------------------------------
   {
      const slow = await slowDevice(150);
      const sketch = (col) => `~s { dim = (8, 8); col = ${col}; }
^c { eye = (0, 0, 1.5); light = (0); fill = (1); }
#A { dim = (9, 9); val_dom = UNIT; run = ^c; }
#S { dim = (9, 9); val_dom = REAL; run = add(#, lrg(#A.x, 0.5)); }`;
      const u = await engine(slow, sketch("(1, 0, 0)"));
      await u.runBatch({ ticks: 10 });
      const seen = (await read(u, "S"))[160];
      // Tick 1 is `set`, and #S reads #A one step later: 8 is every frame.
      check("a viewport-fed field sees the scene from its first step", seen === 8, `${seen} of 10 ticks`);

      // Red stays on screen until green is ready.
      u.compile(sketch("(0, 1, 0)"));
      const middle = (W / 2) * W + W / 2;
      const during = rgb((await shot(u, slow, { name: "c" }))[middle]);
      await u.whenCompiled();
      const after = rgb((await shot(u, slow, { name: "c" }))[middle]);
      check("an edited formation keeps drawing while it compiles", during === 0x0000ff, during.toString(16));
      check("... then the edit takes over", after === 0x00ff00, after.toString(16));
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
