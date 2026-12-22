/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-log-readback.mjs — what a log() read costs, and what it returns.
//
// Runs the real UtoLogger / emitLog / drain code against the fake device in
// fake-gpu.mjs, and pins:
//
//   - one GPU wait per read: a submit and a map, no onSubmittedWorkDone
//   - a trigger's consecutive log()s share one submit; a non-log action
//     between them splits the run; delivery stays in source order
//   - coordinates: [x] for a single row, [x, y] for 2D, [x, y, z] for 3D,
//     checked by the compiler; z follows the same rules as x and y
//   - a whole read of a volume is one copy, delivered as numbered planes;
//     z picks one plane
//   - RAW values are in field units (INT ÷ scale), bytes stay bit-exact
//   - a copy that fails GPU validation throws instead of returning zeros
//   - readback buffers are freed, also when a read fails
import assert from "node:assert/strict";
import { installGpuGlobals, fakeDevice, fakeTexture, fakeField } from "./fake-gpu.mjs";
import { TriggerParser } from "../../src/compiler/TriggerParser.js";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";
import { getTriggerPredicateProps, getTriggerActionNames } from "../../src/lang/lexiconQueries.js";
import { Scheduler } from "../../src/core/Scheduler.js";
import { UtomataOrchestrator } from "../../src/core/UtomataOrchestrator.js";
import { UtoLogger } from "../../src/core/UtoLogger.js";

installGpuGlobals();

// Texel value encodes its own position, so every read can be checked exactly.
const id = (x, y, z) => [x, y, z, 100 * z + 10 * y + x];

function engine(fields) {
   const core = Object.create(UtomataOrchestrator.prototype);
   core._loggingEnabled = true;
   core.outputChannels = new Map();
   core._systemEventListeners = new Map();
   core.device = fakeDevice();
   core.queue = core.device.queue;
   core.getField = (name) => fields[name] ?? null;
   core.logger = new UtoLogger(core);
   core.scheduler = new Scheduler(core);

   const parser = new TriggerParser();
   parser.setValidFields(Object.keys(fields).map((n) => `#${n}`));
   parser.setValidProperties(getTriggerPredicateProps());
   parser.setValidActions(getTriggerActionNames());

   const drain = async (source) => {
      const r = parser.parse(`@test(step == 7){${source}}`);
      assert.deepEqual([...r.errors, ...(r.triggers[0]?.errors ?? [])], [], source);
      core.scheduler._pendingLogActions = r.triggers[0].actions;
      return core.scheduler._drainLogActions();
   };
   return { core, drain, stats: core.device.stats };
}

const plane = fakeField("plane", fakeTexture({ width: 4, height: 3, texel: id }));
const vol = fakeField("vol", fakeTexture({ width: 4, height: 3, depth: 5, texel: id }));
const row = fakeField("row", fakeTexture({ width: 8, texel: id }));

// --- one wait per read --------------------------------------------------------
{
   const { core, stats } = engine({ plane });
   core.setLogBinding("raw", { format: "RAW" });
   const p = await core.emitLog("raw", "#plane");
   assert.deepEqual([stats.submits, stats.maps, stats.waits], [1, 1, 0], "one submit, one map, no extra wait");
   assert.equal(stats.destroyed, stats.buffers, "readback buffer freed");
   assert.equal(p.width, 4);
   assert.equal(p.height, 3);
   assert.equal(p.depth, 1);
   assert.equal(p.z, undefined, "a flat field's payload has no z");
   assert.equal(p.values[(2 * 4 + 3) * 4 + 3], 23, "texel (3,2)");
}

// --- a trigger's logs share one round trip --------------------------------------
{
   const { core, drain, stats } = engine({ plane, vol, row });
   const order = [];
   core.setLogBinding("a", { format: "RAW", onData: async (p) => { await new Promise(setImmediate); order.push(`a${p.z ?? ""}`); } });
   core.setLogBinding("b", { format: "JSONL", onData: (p) => order.push(`b:${p.samples[0].value[3]}`) });
   const text = [];
   core.onSystemEvent("log.text", (e) => text.push(e.text));

   await drain("log(#plane, a); log(#vol[0.5, 0.5, 0.5], b); log(#row[0.9]); log(#plane[0, 0], b);");
   assert.equal(stats.submits, 1, "four logs, one submit");
   assert.equal(stats.maps, 4, "one map per read, awaited together");
   assert.deepEqual(order, ["a", "b:212", "b:0"], "delivered in source order");
   assert.match(text[0], /^#row\[0\.9\] step 7 → /, "keyless log in the same batch");
   assert.equal(stats.destroyed, stats.buffers);

   order.length = 0;
   await drain("log(#plane[0, 0], b); flush(); log(#plane[0.99, 0.99], b);");
   assert.equal(stats.submits, 3, "a non-log action splits the run");
   assert.deepEqual(order, ["b:0", "b:23"]);
}

// --- volumes: whole reads are numbered planes; z picks one -----------------------
{
   const { core, drain, stats } = engine({ vol });
   const got = [];
   const events = [];
   core.setLogBinding("raw", { format: "RAW", onData: (p) => got.push(p) });
   core.onSystemEvent("log.emit", (e) => events.push(e.z));

   await drain("log(#vol, raw);");
   assert.equal(stats.copies, 1, "the whole volume is one copy");
   assert.deepEqual(got.map((p) => p.z), [0, 1, 2, 3, 4], "one payload per plane, numbered");
   assert.deepEqual(events, [0, 1, 2, 3, 4], "log.emit carries z");
   for (const p of got) {
      assert.equal(p.depth, 5);
      assert.equal(p.values.length, 4 * 3 * 4, "each payload is one plane");
      assert.equal(p.values[(1 * 4 + 2) * 4 + 3], 100 * p.z + 12, "plane holds its own layer");
      assert.match(p.filename, new RegExp(`^vol_000007_z00${p.z}\\.bin$`));
   }

   const one = await core.emitLog("raw", "#vol", { z: 0.5 });
   assert.equal(one.z, 2, "z: 0.5 (normalized, like x and y) → the middle plane");
   assert.equal(one.values[3], 200);
   const texel = await core.emitLog("raw", "#vol", { z: 4, coordSpace: "texel" });
   assert.equal(texel.z, 4, "coordSpace texel → a plane index");
   const clamped = await core.emitLog("raw", "#vol", { z: 7 });
   assert.equal(clamped.z, 4, "CLAMP bound clamps z like x and y");

   const wrapped = fakeField("wrapped", vol.getTexture(), { bound: "WRAP" });
   const w = engine({ wrapped });
   w.core.setLogBinding("raw", { format: "RAW" });
   assert.equal((await w.core.emitLog("raw", "#wrapped", { z: 1.25 })).z, 1, "WRAP wraps z like x and y");

   const signed = fakeField("signed", vol.getTexture(), { coordDom: "SIGNED" });
   const s = engine({ signed });
   s.core.setLogBinding("raw", { format: "RAW" });
   assert.equal((await s.core.emitLog("raw", "#signed", { z: -1 })).z, 0, "SIGNED: z = -1 is the first plane");

   const png = engine({ vol });
   const pngs = [];
   png.core.setLogBinding("img", { format: "PNG", onData: (p) => pngs.push(p) });
   await png.drain("log(#vol, img);");
   assert.deepEqual(pngs.map((p) => p.filename), [0, 1, 2, 3, 4].map((z) => `vol_000007_z00${z}.png`));
   assert.ok(pngs.every((p) => p.blob.size > 0));

   const cell = engine({ vol });
   const cells = [];
   cell.core.setLogBinding("v", { format: "JSONL", onData: (p) => cells.push(p.samples[0]) });
   await cell.drain("log(#vol[0, 0.5, 0.99], v);");
   assert.deepEqual([cells[0].x, cells[0].y, cells[0].z, cells[0].value[3]], [0, 1, 4, 410], "cell at [x, y, z]");

   const keyless = engine({ vol });
   const lines = [];
   keyless.core.onSystemEvent("log.text", (e) => lines.push(e.text));
   await keyless.drain("log(#vol); log(#vol[0, 0, 0].x);");
   assert.match(lines[0], /^#vol 4x3x5 FLOAT step 7$/);
   assert.match(lines[1], /^#vol\[0,0,0\]\.x step 7 → 0\.0000$/);
}

// --- z on a flat field is an error, not a silent read of plane 0 ----------------
{
   const { core } = engine({ plane });
   core.setLogBinding("raw", { format: "RAW" });
   await assert.rejects(() => core.emitLog("raw", "#plane", { z: 0 }), /#plane is not 3D/);
}

// --- RAW is in field units, like every other format -----------------------------
{
   const ints = fakeField("ints", fakeTexture({ width: 2, format: "rgba32sint", texel: (x) => [3 * x, -7, 2_000_000_001, 0] }), { scale: 1000 });
   const { core } = engine({ ints });
   core.setLogBinding("raw", { format: "RAW" });
   core.setLogBinding("txt", { format: "TXT" });
   const p = await core.emitLog("raw", "#ints");
   assert.equal(p.scale, 1000);
   assert.ok(p.values instanceof Float64Array, "float64: no precision lost beyond the division");
   assert.deepEqual([...p.values.slice(4, 7)], [0.003, -0.007, 2000000.001]);
   assert.equal(new DataView(p.bytes.buffer, p.bytes.byteOffset).getInt32(16 + 8, true), 2_000_000_001, "bytes stay bit-exact");
   const t = await core.emitLog("txt", "#ints", { x: 0.9, y: 0.5 });
   assert.deepEqual(t.samples[0].value.slice(0, 3), [...p.values.slice(4, 7)], "RAW agrees with TXT");
}

// --- a failed copy throws, and frees its buffers ---------------------------------
{
   // The field claims 8 wide; its texture is 4 wide → the copy fails validation.
   const liar = fakeField("liar", fakeTexture({ width: 4, texel: id }), { getWidth: () => 8, size: [8, 1, 1] });
   const { core, stats } = engine({ liar, plane });
   core.setLogBinding("raw", { format: "RAW" });
   await assert.rejects(() => core.emitLogBatch([{ key: "raw", source: "#plane" }, { key: "raw", source: "#liar" }]), /readback failed: copy is outside the texture/);
   assert.equal(stats.destroyed, stats.buffers, "buffers freed after a failure");
}

// --- the compiler checks coordinates against the field's axes --------------------
{
   const compile = (dim, call) => new UtoCompiler().compileUtoProgram(`#A {\n  dim = ${dim};\n  run = C;\n}\n@t(step == 1) {\n  ${call}\n}\n`, null);
   const coordErrors = (r) => r.errors.filter((e) => e.code === "LOG_COORDS").map((e) => e.message);

   for (const [dim, call] of [
      ["(8, 8, 4)", "log(#A[0.5, 0.5, 0.5]);"],
      ["(8, 8, 1)", "log(#A[0.5, 0.5]);"],
      ["(8, 1, 1)", "log(#A[0.5]);"],
      ["(8, 1, 1)", "log(#A[0.5, 0]);"],
      ["(8, 8, 4)", "log(#A);"],
   ]) {
      assert.deepEqual(coordErrors(compile(dim, call)), [], `${dim} ${call}`);
   }
   for (const [dim, call, msg] of [
      ["(8, 8, 4)", "log(#A[0.5, 0.5]);", /#A is 3D, so its coordinates are \[x, y, z\]/],
      ["(8, 8, 1)", "log(#A[0.5, 0.5, 0.5]);", /#A is 2D, so its coordinates are \[x, y\]/],
      ["(8, 8, 1)", "log(#A[0.5]);", /#A is 2D/],
      ["(8, 1, 1)", "log(#A[0.5, 0.5, 0.5]);", /#A is a single row, so its coordinates are \[x\]/],
   ]) {
      const errs = coordErrors(compile(dim, call));
      assert.equal(errs.length, 1, `${dim} ${call}`);
      assert.match(errs[0], msg);
   }

   const p = new TriggerParser();
   p.setValidFields(["#A"]);
   p.setValidProperties(getTriggerPredicateProps());
   p.setValidActions(getTriggerActionNames());
   const bad = p.parse("@t(#A[0.5].x > 0.5){ halt(); }");
   assert.ok([...bad.errors, ...(bad.triggers[0]?.errors ?? [])].some((e) => /two coordinates/.test(String(e.message ?? e))), "cell predicates stay [x, y]");
}

console.log("Log readback: one wait, batched triggers, coordinates by axis, volume planes, RAW field units, GPU errors and buffer cleanup passed");
