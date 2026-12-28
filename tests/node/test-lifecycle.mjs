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

// --- emitGridState() reports the grid ---------------------------------------
{
  const sent = [];
  const host = { getGridType: () => "xz", _emit: (name, value) => sent.push([name, value]) };
  VUport.prototype.emitGridState.call(host);
  assert.deepEqual(sent, [["viewport.gridType", "xz"]]);
}

console.log("Lifecycle, fly camera keys and grid state passed");
