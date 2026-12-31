/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { Scheduler } from "../../src/core/Scheduler.js";

// ---------------------------------------------------------------------------
// LOAD GATE — the global clock must not run ahead of the fields during the
// load-time kernel warm-up.
//
// Kernels compile asynchronously. compile({set:true}) schedules ONE baseline
// SET for when they are all ready. If a caller starts running before that
// lands, the global clock ticks while fields cannot yet step, and their own
// `step` falls permanently behind the global one. Anything keyed on a field's
// step (e.g. an output filename) then disagrees with triggers, which fire on
// the global step.
//
// The gate is on when ticks become DUE, not on the tick itself: Scheduler.step()
// still advances the clock unconditionally once called (the documented CLOCK
// POLICY, covered by test-scheduler-triggers.mjs).
// ---------------------------------------------------------------------------

function makeUto({ pending = false } = {}) {
  let isPending = pending;
  return {
    _pending: () => isPending,
    release: () => { isPending = false; },
    listTriggers: () => [],
    getTrigger: () => null,
    getField: () => null,
    listFields: () => [],
    _emitSystemEvent() {},
    isBaselinePending: () => isPending,
    whenBaselineReady: async () => { while (isPending) await new Promise((r) => setTimeout(r, 1)); },
  };
}

// --- 1) realtime: no ticks are due while the baseline is pending ------------
{
  const uto = makeUto({ pending: true });
  const s = new Scheduler(uto, { simHz: 60 });
  s.run();

  s.getTicksForFrame(0);
  assert.equal(s.getTicksForFrame(1000), 0, "no ticks due while baseline pending");
  assert.equal(s.getTicksForFrame(2000), 0, "still none a second later");
  assert.equal(s.tick, 0, "clock untouched");

  uto.release();
  s.getTicksForFrame(3000);                    // re-anchors the frame clock
  const due = s.getTicksForFrame(3100);
  assert.ok(due > 0, "ticks become due once the baseline lands");
}

// --- 2) the wait must not accumulate a backlog ------------------------------
// If the gate merely returned 0 without dropping the anchor, the accumulator
// would hold every skipped second and the clock would leap when released.
{
  const uto = makeUto({ pending: true });
  const s = new Scheduler(uto, { simHz: 60, maxTicksPerFrame: 100000 });
  s.run();

  for (let t = 0; t <= 10000; t += 1000) s.getTicksForFrame(t);   // 10s gated
  uto.release();

  s.getTicksForFrame(11000);                    // re-anchor
  const due = s.getTicksForFrame(11016);        // ~one frame later
  assert.ok(due <= 2, `no backlog jump after the gate lifts (got ${due})`);
}

// --- 3) a program with nothing pending is never gated -----------------------
{
  const uto = makeUto({ pending: false });
  const s = new Scheduler(uto, { simHz: 60 });
  s.run();
  s.getTicksForFrame(0);
  assert.ok(s.getTicksForFrame(100) > 0, "no gate when nothing is pending");
}

// --- 4) a host that predates the gate still works ---------------------------
// isBaselinePending/whenBaselineReady are optional-chained, so an older
// orchestrator (or a test double) must not break the scheduler.
{
  const s = new Scheduler({
    listTriggers: () => [], getTrigger: () => null, getField: () => null, _emitSystemEvent() {},
  }, { simHz: 60 });
  s.run();
  s.getTicksForFrame(0);
  assert.ok(s.getTicksForFrame(100) > 0, "absent gate hooks are treated as 'not pending'");
}

// --- 5) batch waits for the baseline before its first tick ------------------
{
  const uto = makeUto({ pending: true });
  const order = [];

  const s = new Scheduler(uto, { simHz: 0 });
  s.encodeSimulationTick = () => { order.push("tick"); return 1; };
  uto.device = { createCommandEncoder: () => ({ finish: () => ({}) }) };
  uto.queue = { submit: () => {}, onSubmittedWorkDone: async () => {} };
  uto._submitCommandEncoderSafely = async () => true;
  uto.device.queue = uto.queue;

  const run = s.runOffline({ ticks: 3 });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(order.length, 0, "batch has not ticked while the baseline is pending");

  order.push("baseline");
  uto.release();
  await run;

  assert.equal(order[0], "baseline", "the baseline landed before the first tick");
  assert.equal(order.filter((o) => o === "tick").length, 3, "all ticks ran after");
}

console.log("Load-gate invariants passed (global clock waits for field warm-up)");
