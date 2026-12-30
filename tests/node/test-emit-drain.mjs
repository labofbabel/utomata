/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-emit-drain.mjs — the engine's half of batch output, with no host.
//
// The DSL's emit()/flush()/end()/next() run in the scheduler's drain, after a
// batch tick settles. What a host does with the data (rows, files, names) is
// the host's business. This test pins what the engine promises any host,
// including a plain page:
//
//   - emit(#F[x,y].c, key) hands one component to the "key" binding's onData;
//     without a component, the full sample vector
//   - keyless emit() becomes a "output.text" event and never reaches a binding
//   - malformed emit() is dropped with an error, never demoted to keyless
//   - the drain awaits onData and async flush/end listeners, in source order
//   - end() is terminal: later actions in the same trigger do not run
//   - next() calls the host's awaitable onInputNext hook
//   - a failing sink rejects the drain instead of being swallowed
//
// GPU readback runs for real, against the fake device in fake-gpu.mjs.
import assert from "node:assert/strict";
import { installGpuGlobals, fakeDevice, fakeTexture, fakeField } from "./fake-gpu.mjs";
import { TriggerParser } from "../../src/compiler/TriggerParser.js";
import { getTriggerPredicateProps, getTriggerActionNames } from "../../src/lang/lexiconQueries.js";
import { Scheduler } from "../../src/core/Scheduler.js";
import { UtomataOrchestrator } from "../../src/core/UtomataOrchestrator.js";
import { UtoReader } from "../../src/core/UtoReader.js";

function parse(source) {
  const p = new TriggerParser();
  p.setValidFields(["#summary"]);
  p.setValidProperties(getTriggerPredicateProps());
  p.setValidActions(getTriggerActionNames());
  const r = p.parse(`@test(step == 7){${source}}`);
  return { actions: r.triggers[0]?.actions ?? [], errors: [...r.errors, ...(r.triggers[0]?.errors ?? [])] };
}

function engine() {
  const core = Object.create(UtomataOrchestrator.prototype);
  core._outputEnabled = true;
  core.outputChannels = new Map();
  core._systemEventListeners = new Map();
  installGpuGlobals();
  core.device = fakeDevice();
  core.queue = core.device.queue;
  const field = fakeField("summary", fakeTexture({ width: 1, texel: () => [0, -2, 0.75, 1] }));
  core.getField = () => field;
  core.reader = new UtoReader(core);
  core.scheduler = new Scheduler(core);
  const drain = async (source) => {
    const r = parse(source);
    assert.deepEqual(r.errors, [], source);
    core.scheduler._pendingDrainActions = r.actions;
    return core.scheduler._drainActions();
  };
  return { core, drain };
}
const deferred = () => { let resolve; const promise = new Promise((r) => (resolve = r)); return { promise, resolve }; };
const valueOf = (payload) => payload.samples[0].value;

// --- components and vectors reach the binding --------------------------------
{
  const { core, drain } = engine();
  const got = [], text = [];
  core.onSystemEvent("output.text", (e) => text.push(e));
  core.setOutput("contrast", { format: "JSONL", onData: (p) => got.push(p) });

  for (const [c, v] of [["x", 0], ["y", -2], ["z", 0.75]]) {
    await drain(`emit(#summary[0,0].${c}, contrast);`);
    assert.equal(valueOf(got.at(-1)), v, `component .${c}, including zero`);
    assert.equal(got.at(-1).key, "contrast");
  }
  await drain("emit(#summary[0,0], contrast);");
  assert.deepEqual(valueOf(got.at(-1)), [0, -2, 0.75, 1], "no component → the full vector");
  assert.equal(text.length, 0, "a keyed emit never becomes an output.text event");

  const n = got.length;
  for (const [c, v] of [["x", 0], ["y", -2], ["z", 0.75]]) {
    await drain(`emit(#summary[0,0].${c});`);
    assert.equal(text.at(-1).value, v);
    assert.ok(text.at(-1).text.includes(`.${c} step 7 → ${v.toFixed(4)}`), text.at(-1).text);
  }
  assert.equal(got.length, n, "keyless emit reaches no binding");
}

// --- one coordinate is enough for a single row ---------------------------------
{
  const { core, drain } = engine();
  const got = [];
  core.setOutput("contrast", { format: "JSONL", onData: (p) => got.push(valueOf(p)) });
  await drain("emit(#summary[0].y, contrast);");
  assert.deepEqual(got, [-2]);
}

// --- malformed emits are dropped, not demoted ---------------------------------
for (const bad of ["emit(#summary[0,0].xy, contrast);", "emit(#summary[0,0].w, contrast);", "emit(#summary[0,0].x contrast);",
                   "emit(#summary[0,0].x, contrast junk);", "emit(#summary[0,0].x,);", "emit(#summary.x, contrast);"]) {
  const r = parse(bad);
  assert.ok(r.errors.length, `error for ${bad}`);
  assert.equal(r.actions.length, 0, `dropped, not keyless: ${bad}`);
}

// --- a component needs a text/JSONL binding -----------------------------------
{
  const { core, drain } = engine();
  core.setOutput("image", { format: "PNG", onData: () => {} });
  await assert.rejects(() => drain("emit(#summary[0,0].x, image);"), /TXT or JSONL/);
}

// --- the drain awaits the host, in source order; end() is terminal ------------
{
  const { core, drain } = engine();
  const order = [], entered = deferred(), release = deferred();
  core.setOutput("v", {
    format: "JSONL",
    onData: async () => { order.push("data"); entered.resolve(); await release.promise; order.push("data done"); },
  });
  core.onSystemEvent("output.flush", async () => order.push("flush"));
  core.onSystemEvent("output.end", async () => order.push("end"));

  let finished = false;
  const run = drain("emit(#summary[0,0].x, v); flush(); end(); emit(#summary[0,0].y, v);").then((ended) => { finished = true; return ended; });
  await entered.promise;
  await new Promise(setImmediate);
  assert.equal(finished, false, "drain waits for the sink");
  assert.deepEqual(order, ["data"], "flush waits for the emit before it");
  release.resolve();
  assert.equal(await run, true, "end() reported");
  assert.deepEqual(order, ["data", "data done", "flush", "end"], "source order; nothing after end()");
}

// --- next() calls the awaitable host hook --------------------------------------
{
  const { core, drain } = engine();
  const keys = [];
  core.onInputNext = async (key) => { await new Promise(setImmediate); keys.push(key); };
  await drain("next(); next(expr);");
  assert.deepEqual(keys, [null, "expr"]);
}

// --- a failing sink fails the drain --------------------------------------------
{
  const { core, drain } = engine();
  core.setOutput("v", { format: "JSONL", onData: async () => { throw new Error("disk failed"); } });
  await assert.rejects(() => drain("emit(#summary[0,0].x, v);"), /disk failed/);
}

console.log("Log drain: components, vectors, keyless text, malformed drops, format guard, ordering, end, next and sink failures passed");
