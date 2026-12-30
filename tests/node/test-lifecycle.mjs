/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-lifecycle.mjs: calls made too early, twice or too late; and the
// camera's keyboard handling. A stub adapter stands in for the GPU.

import assert from "node:assert/strict";
import { Utomata } from "../../src/index.js";
import { FlyController } from "../../src/render/FlyController.js";
import { OrbitController } from "../../src/render/OrbitController.js";
import { PanController } from "../../src/render/PanController.js";
import { VUport } from "../../src/render/VUport.js";

let devicesAlive = 0;
let failAdapter = false;
const adapter = {
  limits: {},
  features: new Set(),
  requestDevice: async () => {
    devicesAlive++;
    return { limits: {}, destroy: () => { devicesAlive--; } };
  },
};
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { gpu: { requestAdapter: async () => (failAdapter ? null : adapter) } },
});

// --- compile() before init() says what is missing ---------------------------
assert.throws(() => new Utomata({}).compile("#A { run = 1; }"), /await utomata\.init\(\)/);

// --- destroy() during init() releases the device ----------------------------
for (const waits of [0, 1, 2, 3]) {
  const u = new Utomata({});
  const ready = u.init();
  ready.catch(() => {});
  for (let i = 0; i < waits; i++) await Promise.resolve();
  if (u.device) break;   // init got further than the device request
  u.destroy();
  await assert.rejects(ready, /destroy\(\) was called before init\(\) finished/);
  assert.equal(devicesAlive, 0, "no device outlives destroy()");
}

// --- a failed init() can be tried again -------------------------------------
{
  failAdapter = true;
  const u = new Utomata({});
  await assert.rejects(u.init(), /adapter/);
  await assert.rejects(u.init(), /adapter/);
  u.destroy();
  await assert.rejects(u.init(), /after destroy/);
  assert.throws(() => u.compile(""), /after destroy/);
}

// --- the fly camera ignores typing ------------------------------------------
{
  globalThis.window = new EventTarget();
  const fly = new FlyController({ vuport: null, domElement: null });
  const press = (code, target = {}, extra = {}) => {
    fly._onKeyDown({ code, target, ...extra });
    const flying = fly.keys.has(code);
    fly.keys.clear();
    return flying;
  };
  assert.equal(press("KeyW", { tagName: "CANVAS" }), true);
  assert.equal(press("KeyW", { tagName: "TEXTAREA" }), false);
  assert.equal(press("KeyW", { tagName: "INPUT" }), false);
  assert.equal(press("KeyW", { tagName: "DIV", isContentEditable: true }), false);
  assert.equal(press("KeyW", { tagName: "MY-EDITOR" }, { composedPath: () => [{ tagName: "TEXTAREA" }] }), false);
  assert.equal(press("KeyS", { tagName: "BODY" }, { metaKey: true }), false);
  fly.disable();
}

// --- the camera controls fit the size of the scene --------------------------
{
  const viewport = (z, near = 0.1, far = 100) => {
    let pose = { eye: [0, 0, z], target: [0, 0, 0], up: [0, 1, 0] };
    return {
      getCameraPose: () => pose,
      setCameraPose: (p) => { pose = p; },
      getProjection: () => ({ near, far }),
      setProjection() {},
      get distance() { return Math.hypot(...pose.eye.map((v, i) => v - pose.target[i])); },
    };
  };
  const wheel = (deltaY) => ({ deltaY, preventDefault() {} });
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6 * b, `${a} is not ${b}`);

  for (const Controller of [OrbitController, PanController]) {
    const zoom = (vp, deltaY, opts) => {
      const c = new Controller(vp, null, opts);
      for (let i = 0; i < 100; i++) c._onWheel(wheel(deltaY));
      return vp.distance;
    };
    close(zoom(viewport(2), 500), 100);
    close(zoom(viewport(2), -500), 0.2);
    close(zoom(viewport(2, 1, 5000), 500), 5000);
    close(zoom(viewport(50, 1, 5000), -500), 2);
    close(zoom(viewport(2, 1, 5000), 500, { maxDistance: 10 }), 10);

    // Further out than the far plane: a touch leaves it, the wheel brings it back.
    const far = viewport(300);
    const c = new Controller(far, null);
    c.pushToViewport();
    close(far.distance, 300);
    c._onWheel(wheel(100));
    close(far.distance, 300);
    c._onWheel(wheel(-100));
    close(far.distance, 270);
  }

  // Flying covers the same part of the view per second at any size.
  const flown = (z) => {
    const vp = viewport(z);
    const fly = new FlyController(vp, null, { moveSpeed: 2 });
    fly.keys.add("KeyW");
    fly.update(0.5);
    fly.disable();
    return z - vp.getCameraPose().eye[2];
  };
  close(flown(2.4142), 1);
  close(flown(2414.2), 1000);
}

// --- emitGridState() reports the grid ---------------------------------------
{
  const sent = [];
  const host = { getGridType: () => "xz", _emit: (name, value) => sent.push([name, value]) };
  VUport.prototype.emitGridState.call(host);
  assert.deepEqual(sent, [["viewport.gridType", "xz"]]);
}

console.log("Lifecycle, camera controls and grid state passed");
