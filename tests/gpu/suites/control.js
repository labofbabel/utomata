/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/control.js: the viewport on the canvas and the one the
// camera controls move. They are one, until setControlViewport() splits them.
// Also what is drawn over the canvas: the grid and the corner axes.

import { Utomata } from "../../../src/index.js";
import { gpuDevice } from "../harness.js";

export const title = "View, camera controls and guides";

const W = 64;
const SCENE = `~s { type = INSTANCE; shape = CUBE; dim = (4, 4); i_scale = 0.5; color = add(mlt(C, 0.5), 0.5); }
^walk { position = (0, 0, 3); background = (0, 0, 0.5); }
^photo { position = (0, 0, 50); background = (0.5, 0, 0); }`;

export default async function control(report) {
   const check = (label, ok, detail) => report.check(ok === true, label, detail);
   const device = await gpuDevice();
   const errors = [];
   const onError = (e) => errors.push(e.error.message);
   device.addEventListener("uncapturederror", onError);
   globalThis.window ??= globalThis;   // the controllers listen on it; Deno has none

   /** An engine on a canvas made of an event target and a texture. */
   const open = async (source, options = {}) => {
      let texture = null;
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC;
      const canvas = Object.assign(new EventTarget(), {
         width: W, height: W,
         getContext: () => ({
            configure: ({ format }) => { texture = device.createTexture({ size: [W, W], format, usage }); },
            unconfigure() {},
            getCurrentTexture: () => texture,
         }),
      });
      const u = new Utomata({ canvas, device, clock: "manual", ...options });
      await u.init();
      const heard = [];
      u.onRendererEvent("viewport.controlChanged", (e) => heard.push(`${e.name}${e.linked ? "" : " split"}`));
      u.compile(source, { set: true });
      await u.whenCompiled();

      const fire = (target, type, props) => target.dispatchEvent(Object.assign(new Event(type), { button: 0, pointerId: 1, ...props }));
      const press = () => fire(canvas, "pointerdown", { clientX: 10, clientY: 10 });
      const move = (x) => fire(window, "pointermove", { clientX: x, clientY: 10 });
      const release = () => fire(window, "pointerup", {});
      let frame = 0;
      const picture = async () => {
         u.tick(++frame * 16);
         const buffer = device.createBuffer({ size: W * W * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
         const encoder = device.createCommandEncoder();
         encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: W * 4 }, [W, W]);
         device.queue.submit([encoder.finish()]);
         await buffer.mapAsync(GPUMapMode.READ);
         const pixels = new Uint32Array(buffer.getMappedRange().slice(0));
         buffer.destroy();
         return pixels;
      };
      return {
         u, heard, press, move, release, picture,
         drag() { press(); move(60); release(); },
         eye: (name) => u.getViewport(name).getCameraPose().eye.map((v) => +v.toFixed(3)).join(),
         where: () => `${u.getCanvasViewport()}/${u.getControlViewport()}`,
         close() { u.destroy(); texture.destroy(); },
      };
   };
   const differ = (a, b) => a.reduce((n, v, i) => n + ((v ^ b[i]) & 0xffffff ? 1 : 0), 0);

   // ---- linked by default ---------------------------------------------------
   {
      const t = await open(SCENE);
      const { u } = t;
      check("starts on the default viewport, linked", t.where() === "default/default", t.where());
      check("setCanvasViewport returns the viewport it shows", u.setCanvasViewport("walk") === "walk");
      check("the controls follow the canvas", t.where() === "walk/walk", t.where());
      const before = t.eye("walk");
      t.drag();
      check("a drag moves the viewport on the canvas", t.eye("walk") !== before, t.eye("walk"));
      u.setCanvasViewport(null);
      check("setCanvasViewport(null) shows the default viewport", t.where() === "default/default", t.where());
      u.setCanvasViewport("^photo");
      check("a name may be written with ^", t.where() === "photo/photo", t.where());
      u.setCanvasViewport("nothing");
      check("an unknown name shows the default viewport", t.where() === "default/default", t.where());
      check("each change of control is announced once", t.heard.join() === "walk,default,photo,default", t.heard.join());
      t.close();
   }

   // ---- split ---------------------------------------------------------------
   {
      const t = await open(SCENE);
      const { u } = t;
      u.setCanvasViewport("photo");
      const still = await t.picture();
      check("setControlViewport returns the viewport it controls", u.setControlViewport("walk") === "walk");
      check("the canvas keeps its viewport", t.where() === "photo/walk", t.where());

      const [photo, walk] = [t.eye("photo"), t.eye("walk")];
      t.drag();
      check("a drag moves the controlled viewport", t.eye("walk") !== walk, t.eye("walk"));
      check("... and not the one on the canvas", t.eye("photo") === photo, t.eye("photo"));
      check("... whose picture stays the same", differ(still, await t.picture()) === 0);

      const state = u.getActiveCameraState();
      check("getActiveCameraState() is of the controlled viewport, and says so",
         state.viewport === "walk" && state.position.map((v) => +v.toFixed(3)).join() === t.eye("walk"), JSON.stringify(state));
      u.setActiveCamera("FLY");
      check("another kind of control stays on it", t.where() === "photo/walk" && u.getActiveCameraState().mode === "FLY", t.where());
      u.setActiveCamera("ORBIT");

      u.setControlViewport("nothing");
      check("an unknown name changes nothing", t.where() === "photo/walk", t.where());
      u.compile(SCENE.replace("0.5; color", "0.6; color"));
      check("an edit keeps the split", t.where() === "photo/walk", t.where());

      u.setControlViewport(null);
      check("setControlViewport(null) links them again", t.where() === "photo/photo", t.where());
      u.setControlViewport("walk");
      u.setControlViewport("photo");
      u.setCanvasViewport("walk");
      check("naming the canvas's own viewport links them too", t.where() === "walk/walk", t.where());
      u.setControlViewport("photo");
      u.setCanvasViewport("walk");
      check("setCanvasViewport links them, also for the viewport it shows", t.where() === "walk/walk", t.where());
      check("every change is announced once",
         t.heard.join() === "photo,walk split,photo,walk split,photo,walk,photo split,walk", t.heard.join());
      t.close();
   }

   // ---- viewports that go away, drags that go on ----------------------------
   {
      const t = await open(SCENE);
      const { u } = t;
      u.setCanvasViewport("photo");
      u.setControlViewport("walk");
      u.compile(SCENE.replace(/\^walk.*\n/, ""));
      check("deleting the controlled viewport links the controls to the canvas", t.where() === "photo/photo", t.where());
      const before = t.eye("photo");
      t.drag();
      check("... and they work", t.eye("photo") !== before);

      u.compile(SCENE);
      u.setControlViewport("walk");
      u.compile(SCENE.replace(/\^photo.*/, ""));
      check("deleting the viewport on the canvas shows the default one, linked", t.where() === "default/default", t.where());

      u.compile(SCENE);
      u.setCanvasViewport("photo");
      const photo = t.eye("photo"), walk = t.eye("walk");
      t.press();
      u.setControlViewport("walk");
      t.move(60);
      t.release();
      check("a drag does not carry over to the next viewport", t.eye("photo") === photo && t.eye("walk") === walk);
      t.close();
   }

   // ---- grid and corner axes ------------------------------------------------
   {
      const t = await open(SCENE);
      const { u } = t;
      const drawn = async (change) => {
         const before = await t.picture();
         change();
         return differ(before, await t.picture());
      };
      check("the default viewport starts with a grid, the program's own without",
         u.getViewport().getGridType() === "xy" && u.getViewport("walk").getGridType() === "none");
      const grid = await drawn(() => u.setOverlay(false));
      check("the default grid is drawn", grid > 100, `${grid} pixels`);
      u.setOverlay(true);

      u.setCanvasViewport("walk");
      check("a viewport of the program has none on the canvas", await drawn(() => u.setOverlay(false)) === 0);
      u.setOverlay(true);
      const added = await drawn(() => u.getViewport("walk").setGridType("xy"));
      check("... until it is given one", added > 100, `${added} pixels`);
      u.compile(SCENE.replace("0, 0, 0.5", "0, 0, 0.6"));
      check("an edit keeps its grid", u.getViewport("walk").getGridType() === "xy");
      u.getViewport("walk").setGridType("sideways");
      check("an unknown grid type changes nothing", u.getViewport("walk").getGridType() === "xy");
      for (const type of ["xz", "yz", "xy+xz", "xy,xz,yz", "XY"]) u.getViewport("walk").setGridType(type);
      check("planes combine, in any case", u.getViewport("walk").getGridType() === "xy");
      u.getViewport("walk").setGridType(null);
      u.getViewport().setGridType(null);
      check("setGridType(null) gives each its default",
         u.getViewport("walk").getGridType() === "none" && u.getViewport().getGridType() === "xy");

      check("no corner axes by default", u.getGizmo() === false);
      const axes = await drawn(() => u.setGizmo(true));
      check("setGizmo(true) draws them, on any viewport", axes > 5 && u.getGizmo(), `${axes} pixels`);
      check("setOverlay(false) leaves them", await drawn(() => u.setOverlay(false)) === 0);
      check("setGizmo(false) removes them", await drawn(() => u.setGizmo(false)) === axes && !u.getGizmo());
      t.close();

      const asked = await open(SCENE, { gizmo: true });
      check("the gizmo option turns them on", asked.u.getGizmo());
      asked.close();
   }

   // A field that reads a viewport never gets its grid.
   {
      const t = await open(`${SCENE}\n#P { dim = (${W}, ${W}); run = ^walk; }`);
      const { u } = t;
      u.setOutput("read", { format: "RAW", onData() {} });
      const read = async () => [...[await u.emit("read", "#P", {})].flat()[0].values].join();
      await u.runBatch({ ticks: 3 });
      const before = await read();
      u.getViewport("walk").setGridType("xy");
      await u.runBatch({ ticks: 3 });
      check("a field that reads a viewport does not see its grid", (await read()) === before);
      t.close();
   }

   // Without a canvas there is nothing to show or to control.
   {
      const u = new Utomata({ device });
      await u.init();
      check("no canvas: the calls do nothing",
         u.getControlViewport() === null && u.setControlViewport("default") === null && u.setGizmo(true) === false && u.getActiveCameraState() === null);
      u.destroy();
   }

   await device.queue.onSubmittedWorkDone();
   device.removeEventListener("uncapturederror", onError);
   check("no GPU errors", errors.length === 0, errors[0] ?? "");
}
