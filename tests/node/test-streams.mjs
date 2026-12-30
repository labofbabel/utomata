/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-streams.mjs — what <mic> holds, and the names of streams.

import assert from "node:assert/strict";
import { micCells } from "../../src/core/inputDevices.js";
import { sourceLabel, streamKey, streamNameOf } from "../../src/lang/streams.js";

const near = (a, b) => Math.abs(a - b) < 1e-6;

// Two frequencies and the latest two of four samples.
{
   const cells = micCells(new Float32Array([-65, -200]), new Float32Array([0.5, -0.5, 0.5, -0.5]));
   assert.equal(cells.length, 8);
   assert.ok([0.5, 0.5, 0.5, 1, 0, -0.5, 0.5, 1].every((v, i) => near(cells[i], v)), String(cells));
}
// Silence, as an analyser reports it, and the loudest there is.
assert.deepEqual([...micCells(new Float32Array([-Infinity]), new Float32Array(2))], [0, 0, 0, 1]);
assert.deepEqual([...micCells(new Float32Array([0]), new Float32Array([1, -1]))], [1, -1, 1, 1]);

assert.equal(streamNameOf(streamKey("cam")), "cam");
assert.equal(streamNameOf("cam"), null);
assert.equal(streamNameOf(null), null);
assert.deepEqual([streamKey("cam"), "cam", null].map(sourceLabel), ["<cam>", "#cam", "#"]);

console.log("Input streams: the cells of <mic> and the names of streams passed");
