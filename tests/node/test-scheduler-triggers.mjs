/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { Scheduler } from "../../src/core/Scheduler.js";
import { TriggerParser } from "../../src/compiler/TriggerParser.js";
import { getTriggerActionNames, getTriggerPredicateProps } from "../../src/lang/lexiconQueries.js";

// ---------------------------------------------------------------------------
// Headless harness. The scheduler's clock + trigger evaluation are pure JS, so
// we drive the REAL step() path and stub only the GPU encode. The stub models
// rate-1 fields: each unpaused field's `step` is set to the frame index the
// scheduler is computing (so global step == field step), which is exactly the
// 0-based frame-index contract. `warmup` frames step nothing (return 0), as on
// load while kernels compile.
// ---------------------------------------------------------------------------

function makeHarness(triggers, fieldNames = [], { warmup = 0 } = {}) {
  const fieldMap = new Map(
    fieldNames.map((n) => [n, { name: n, step: 0, paused: false, stepOnce: false }])
  );
  const fired = [];
  const uto = {
    listTriggers: () => triggers.map((t) => ({ name: t.name, def: t.def })),
    getTrigger: (n) => triggers.find((t) => t.name === n)?.def ?? null,
    getField: (n) => fieldMap.get(n) ?? null,
    _emitSystemEvent() {},
  };
  const s = new Scheduler(uto);
  s.runField = (n) => { const f = fieldMap.get(n); if (f) f.paused = false; fired.push({ verb: "run", name: n, at: s.tick }); return true; };
  s.stopField = (n) => { const f = fieldMap.get(n); if (f) f.paused = true; fired.push({ verb: "stop", name: n, at: s.tick }); return true; };
  s.setField = (n) => { const f = fieldMap.get(n); if (f) f.step = 0; fired.push({ verb: "set", name: n, at: s.tick }); return true; };
  // Mirrors Scheduler.stepFieldOnce -> Field.stepOnce: arms a flag, does NOT
  // unpause and does NOT advance now. The advance lands on the next tick.
  s.stepFieldOnce = (n) => { const f = fieldMap.get(n); if (f) f.stepOnce = true; fired.push({ verb: "step", name: n, at: s.tick }); return true; };
  for (const t of triggers) s.onTriggerChanged(t.name);

  let frame = 0;
  s.encodeSimulationTick = (_encoder, frameIndex) => {
    const stepping = frame >= warmup;
    frame++;
    if (!stepping) return 0; // warm-up: kernels not ready, nothing steps
    let n = 0;
    for (const f of fieldMap.values()) {
      // Models FieldRuntime.encodeStep: the one-shot flag is consumed every
      // tick and overrides the pause gate, without clearing the pause.
      const forced = f.stepOnce;
      f.stepOnce = false;
      if (f.paused && !forced) continue;
      // A forced advance is +1 from the field's own step; a normal rate-1 tick
      // tracks the global frame index.
      f.step = forced && f.paused ? f.step + 1 : frameIndex;
      n++;
    }
    return n;
  };

  const advance = (ticks) => { for (let i = 0; i < ticks; i++) s.step(null); };
  return { s, fired, fieldMap, advance };
}

const cmp = (value, source = null) => ({
  predicate: { kind: "comparison", source, property: "step", op: "==", value },
  actions: [{ verb: "stop", targets: ["#colormap"] }],
});

// --- 1) Global step == N fires at frame index N (0-based) --------------------
{
  const { fired, fieldMap, advance } = makeHarness([{ name: "mapBlur", def: cmp(9) }], ["colormap"]);
  advance(20);
  assert.equal(fired.length, 1, "global step==9 fires exactly once");
  assert.equal(fired[0].at, 9, "fires at frame index 9 (0-based)");
  assert.equal(fieldMap.get("colormap").step, 9, "colormap stopped at step 9");
}

// --- 2) Global and field-ref predicates agree (the universal-step contract) --
{
  const a = makeHarness([{ name: "g", def: cmp(9) }], ["colormap"]);
  const b = makeHarness([{ name: "f", def: cmp(9, "#colormap") }], ["colormap"]);
  a.advance(20); b.advance(20);
  assert.equal(a.fired[0].at, b.fired[0].at, "global and field-ref fire on the same frame");
  assert.equal(a.fieldMap.get("colormap").step, b.fieldMap.get("colormap").step, "same stop step");
  assert.equal(a.fired[0].at, 9, "both at frame 9");
}

// --- 3) step == 0 fires on the very first frame (reachable now) ---------------
{
  const { fired, advance } = makeHarness([{ name: "z", def: cmp(0) }], ["colormap"]);
  advance(5);
  assert.equal(fired.length, 1, "step==0 fires once");
  assert.equal(fired[0].at, 0, "step==0 fires on frame 0");
}

// --- 4) resetClock re-anchors the global step to 0 ---------------------------
{
  const { s, fired, advance } = makeHarness([{ name: "mapBlur", def: cmp(9) }], ["colormap"]);
  s.tick = 100; s._clockStarted = true; // pretend it had been running
  s.resetClock();
  assert.equal(s.tick, 0, "resetClock zeroes the tick");
  assert.equal(s._clockStarted, false, "resetClock re-arms the anchor");
  advance(20);
  assert.equal(fired.length, 1, "after reset, step==9 fires once");
  assert.equal(fired[0].at, 9, "after reset, fires at frame 9 again");
}

// --- 5) Running with a stale clock and NO reset misses (why reset matters) ---
{
  const { s, fired, advance } = makeHarness([{ name: "mapBlur", def: cmp(9) }], ["colormap"]);
  s.tick = 100; s._clockStarted = true; // already running, no reset on load
  advance(50);
  assert.equal(fired.length, 0, "stale clock already past 9 never reaches step==9");
}

// --- 6) Periodic global trigger fires on schedule (0-based) ------------------
{
  const def = { predicate: { kind: "periodic", source: null, property: "step", op: "==", every: 4, phase: 0 }, actions: [{ verb: "run", targets: ["#colormap"] }] };
  const { fired, advance } = makeHarness([{ name: "beat", def }], ["colormap"]);
  advance(12); // frames 0..11; step%4==0 at 0,4,8
  assert.deepEqual(fired.map((f) => f.at), [0, 4, 8], "periodic every-4 fires at frames 0/4/8");
}

// --- 7) Comparison fires once, not every frame after the threshold -----------
{
  const { fired, advance } = makeHarness([{ name: "once", def: cmp(3) }], ["colormap"]);
  advance(20);
  assert.equal(fired.length, 1, "comparison is a one-shot rising edge");
}

// --- 8) CLOCK POLICY: the transport always advances ---------------------------
// The global clock ticks whether or not any field steps — no fields at all,
// paused fields, or kernels still compiling (warm-up). set()/resetClock() is
// the ONLY zeroing event.
{
  // No fields: the clock still advances and global triggers still fire.
  const { s, fired, advance } = makeHarness([{ name: "beat", def: cmp(9) }], []);
  advance(20);
  assert.equal(s.tick, 19, "clock advances with zero fields (tick = last frame index)");
  assert.equal(fired.length, 1, "global trigger fires with zero fields");
  assert.equal(fired[0].at, 9, "fires at frame 9 with zero fields");
}

{
  // Warm-up (kernels compiling, nothing steps): the clock advances through it.
  // Load anchoring is NOT the clock's job anymore — compile(set:true) runs a
  // baseline scheduler.set() once every kernel is ready, which is modeled here
  // by the explicit resetClock() after the warm-up frames.
  const h = makeHarness([{ name: "mapBlur", def: cmp(9) }], ["colormap"], { warmup: 8 });
  h.advance(8);
  assert.equal(h.s.tick, 7, "clock advanced through warm-up frames");
  h.s.resetClock(); // the load-time baseline set() re-anchors global + fields
  h.advance(40);
  assert.equal(h.fired.length, 1, "fires once after the baseline set");
  assert.equal(h.fired[0].at, 9, "after the baseline set, fires at frame 9");
  assert.equal(h.fieldMap.get("colormap").step, 9, "field stopped at step 9");
}

// --- 9) step(#A) advances a STOPPED field exactly once per firing ------------
// Regression: `step` was declared in the lexicon and accepted by the parser but
// had no Scheduler dispatch arm, so it parsed clean and silently did nothing.
{
  const def = {
    predicate: { kind: "periodic", source: null, property: "step", op: "==", every: 4, phase: 0 },
    actions: [{ verb: "step", targets: ["#colormap"] }],
  };
  const { fieldMap, fired, advance } = makeHarness([{ name: "manual", def }], ["colormap"]);
  fieldMap.get("colormap").paused = true; // stopped: only step() may advance it

  advance(12); // predicate matches at frames 0, 4, 8

  assert.equal(fired.length, 3, "step() dispatches on every periodic firing");
  assert.deepEqual(fired.map((f) => f.verb), ["step", "step", "step"], "dispatched as the step verb");
  assert.equal(
    fieldMap.get("colormap").step, 3,
    "stopped field advanced exactly once per firing (3 firings -> step 3)"
  );
  assert.equal(fieldMap.get("colormap").paused, true, "step() does not unpause the field");
}

// --- 10) The one-shot flag is consumed, never accumulated ---------------------
{
  const def = {
    predicate: { kind: "comparison", source: null, property: "step", op: "==", value: 2 },
    actions: [{ verb: "step", targets: ["#colormap"] }],
  };
  const { fieldMap, advance } = makeHarness([{ name: "once", def }], ["colormap"]);
  fieldMap.get("colormap").paused = true;

  advance(20); // fires once, at frame 2

  assert.equal(
    fieldMap.get("colormap").step, 1,
    "a single step() advances exactly one step, not one per subsequent tick"
  );
}

// --- 11) Unknown/unwired action verbs warn instead of vanishing --------------
{
  const def = {
    predicate: { kind: "comparison", source: null, property: "step", op: "==", value: 1 },
    actions: [{ verb: "teleport", targets: ["#colormap"] }],
  };
  const { advance } = makeHarness([{ name: "bogus", def }], ["colormap"]);

  const seen = [];
  const realWarn = console.warn;
  console.warn = (...a) => seen.push(a.join(" "));
  try { advance(6); } finally { console.warn = realWarn; }

  assert.equal(seen.length, 1, "an unwired verb warns exactly once");
  assert.match(seen[0], /teleport/, "the warning names the offending verb");
}

// --- 12) emit() output key is OPTIONAL (keyless diagnostic read) ---------------
{
  // Action-level errors land on the trigger node (#parseTrigger only promotes
  // them to the top-level result when the PREDICATE fails), so collect both.
  const parse = (src) => {
    const p = new TriggerParser();
    p.setValidFields(["#A"]);
    p.setValidProperties(getTriggerPredicateProps());
    p.setValidActions(getTriggerActionNames());
    const res = p.parse(`@t(step == 1) {\n  ${src}\n}`);
    return {
      ...res,
      allErrors: [...res.errors, ...(res.triggers[0]?.errors ?? [])],
    };
  };

  // Keyless, with coords -> channel null.
  let r = parse("emit(#A[0,0]);");
  assert.deepEqual(r.allErrors, [], "emit(#A[0,0]) parses without errors");
  assert.deepEqual(
    r.triggers[0].actions[0],
    { verb: "emit", field: "#A", coords: { x: 0, y: 0 }, channel: null },
    "keyless emit yields channel null"
  );

  // Keyless, no coords -> channel null, coords null (summary form).
  r = parse("emit(#A);");
  assert.deepEqual(r.allErrors, [], "emit(#A) parses without errors");
  assert.equal(r.triggers[0].actions[0].channel, null, "bare emit(#A) is keyless");
  assert.equal(r.triggers[0].actions[0].coords, null, "bare emit(#A) has no coords");

  // Keyed form still works unchanged.
  r = parse("emit(#A[0.5,0.5], frames);");
  assert.deepEqual(r.allErrors, [], "keyed emit still parses");
  assert.equal(r.triggers[0].actions[0].channel, "frames", "keyed emit keeps its channel");
  assert.deepEqual(r.triggers[0].actions[0].coords, { x: 0.5, y: 0.5 }, "coords preserved");

  // A dangling comma is still an error (not silently keyless).
  r = parse("log(#A[0,0], frames); emit(#A);");
  assert.deepEqual(r.allErrors, ["log(...) in a trigger is now emit(...) — action skipped"], "the old name says what to write");
  assert.equal(r.triggers[0]?.actions.length ?? 1, 1, "and only that action is skipped");

  r = parse("emit(#A, );");
  assert.ok(r.allErrors.length > 0, "emit(#A, ) with a dangling comma still errors");
}

// --- 13) The drain routes keyless vs keyed emits to different sinks ------------
{
  const calls = [];
  const u = {
    listTriggers: () => [],
    getTrigger: () => null,
    getField: () => null,
    _emitSystemEvent() {},
    emit: async (key, field, opts) => { calls.push({ sink: "emit", key, field, opts }); },
    emitText: async (field, coords) => { calls.push({ sink: "emitText", field, coords }); },
  };
  const s = new Scheduler(u);

  s._pendingDrainActions = [
    { verb: "emit", field: "#A", coords: { x: 0, y: 0 }, channel: null },
    { verb: "emit", field: "#A", coords: null, channel: "frames" },
  ];
  await s._drainActions();

  assert.equal(calls.length, 2, "both emits drained");
  assert.equal(calls[0].sink, "emitText", "keyless emit goes to emitText");
  assert.deepEqual(calls[0].coords, { x: 0, y: 0 }, "keyless emit forwards its coords");
  assert.equal(calls[1].sink, "emit", "keyed emit goes to emit");
  assert.equal(calls[1].key, "frames", "keyed emit forwards its channel");
  assert.equal(calls[1].opts.fullField, true, "keyed emit without coords reads the full field");
}

console.log("Scheduler trigger + global-clock invariants passed");
