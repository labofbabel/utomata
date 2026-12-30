/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Locks the constructor contract: what `new Utomata(input)` accepts and what
// each input means. Pure — no GPU — so it runs in `npm test`.

import assert from "node:assert/strict";
import { normalizeInitOptions } from "../../src/core/initOptions.js";

const canvas = { getContext() { return null; } };   // canvas-like
const device = { createBuffer() {}, queue: {} };     // device-like

// --- the legacy call is exactly the options call with only a canvas --------
{
  const a = normalizeInitOptions(canvas);
  const b = normalizeInitOptions({ canvas });
  assert.deepEqual(a, b);
  assert.equal(a.canvas, canvas);
  assert.equal(a.device, null, "no device given → utomata owns one");
  assert.equal(a.clock, "auto");
  assert.equal(a.render, true);
  assert.equal(a.overlay, true);
  assert.equal(a.gizmo, false);
  assert.equal(a.controls, true);
  assert.deepEqual(a.warnings, []);
}

// --- canvas-less: no surface, manual clock, nothing to render ---------------
for (const input of [undefined, null, {}]) {
  const o = normalizeInitOptions(input);
  assert.equal(o.canvas, null);
  assert.equal(o.device, null);
  assert.equal(o.clock, "manual");
  assert.equal(o.render, false);
}

// --- borrowed device, with and without a canvas -----------------------------
{
  const guest = normalizeInitOptions({ device });
  assert.equal(guest.device, device);
  assert.equal(guest.clock, "manual");
  assert.equal(guest.render, false);

  const shared = normalizeInitOptions({ canvas, device });
  assert.equal(shared.device, device);
  assert.equal(shared.clock, "auto");
  assert.equal(shared.render, true);
}

// --- explicit choices win ---------------------------------------------------
{
  assert.equal(normalizeInitOptions({ canvas, clock: "manual" }).clock, "manual");
  assert.equal(normalizeInitOptions({ clock: "auto" }).clock, "auto");
  const quiet = normalizeInitOptions({ canvas, overlay: false, controls: false, render: false });
  assert.equal(quiet.overlay, false);
  assert.equal(quiet.controls, false);
  assert.equal(quiet.render, false);
}

// --- render without a canvas is refused, with a warning ---------------------
{
  const o = normalizeInitOptions({ render: true });
  assert.equal(o.render, false);
  assert.equal(o.warnings.length, 1);
}

// --- retired and unknown keys warn instead of silently doing nothing -------
{
  const o = normalizeInitOptions({ canvas, mode: "headless", fps: 30 });
  assert.equal(o.warnings.length, 2);
  assert.match(o.warnings[0], /mode/);
  assert.match(o.warnings[1], /unknown option 'fps'/);
}

// --- values that cannot work throw ------------------------------------------
assert.throws(() => normalizeInitOptions({ clock: "rAF" }), /clock/);
assert.throws(() => normalizeInitOptions({ canvas: "#view" }), /canvas/);
assert.throws(() => normalizeInitOptions({ device: {} }), /device/);
assert.throws(() => normalizeInitOptions(42), /canvas or an options object/);

console.log("test-init-options: ok");
