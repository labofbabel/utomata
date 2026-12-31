/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-emit-readback.mjs — what a emit() read costs, and what it returns.
//
// Runs the real UtoReader / emit / drain code against the fake device in
// fake-gpu.mjs, and pins:
//
//   - one GPU wait per read: a submit and a map, no onSubmittedWorkDone
//   - a trigger's consecutive emit()s share one submit; a non-emit action
//     between them splits the run; delivery stays in source order
//   - coordinates: [x] for a single row, [x, y] for 2D, [x, y, z] for 3D,
//     checked by the compiler; z follows the same rules as x and y
//   - a whole read of a volume is one copy, delivered as numbered planes;
//     z picks one plane
//   - BIN values are in field units (INT ÷ scale), bytes stay bit-exact
//   - a copy that fails GPU validation throws instead of returning zeros
//   - readback buffers are freed, also when a read fails
import assert from "node:assert/strict";
import { installGpuGlobals, fakeDevice, fakeTexture, fakeField } from "./fake-gpu.mjs";
import { TriggerParser } from "../../src/compiler/TriggerParser.js";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";
import { getTriggerPredicateProps, getTriggerActionNames } from "../../src/lang/lexiconQueries.js";
import { Scheduler } from "../../src/core/Scheduler.js";
import { UtomataOrchestrator } from "../../src/core/UtomataOrchestrator.js";
import { UtoReader } from "../../src/core/UtoReader.js";
import { decodeFields } from "../../src/core/FieldFile.js";

installGpuGlobals();

// Texel value encodes its own position, so every read can be checked exactly.
const id = (x, y, z) => [x, y, z, 100 * z + 10 * y + x];

function engine(fields) {
   const core = Object.create(UtomataOrchestrator.prototype);
   core._outputEnabled = true;
   core.outputChannels = new Map();
   core._systemEventListeners = new Map();
   core.device = fakeDevice();
   core.queue = core.device.queue;
   core.getField = (name) => fields[name] ?? null;
   core.reader = new UtoReader(core);
   core.scheduler = new Scheduler(core);

   const parser = new TriggerParser();
   parser.setValidFields(Object.keys(fields).map((n) => `#${n}`));
   parser.setValidProperties(getTriggerPredicateProps());
   parser.setValidActions(getTriggerActionNames());

   const drain = async (source) => {
      const r = parser.parse(`@test(step == 7){${source}}`);
      assert.deepEqual([...r.errors, ...(r.triggers[0]?.errors ?? [])], [], source);
      core.scheduler._pendingDrainActions = r.triggers[0].actions;
      return core.scheduler._drainActions();
   };
   return { core, drain, stats: core.device.stats };
}

const plane = fakeField("plane", fakeTexture({ width: 4, height: 3, texel: id }));
const vol = fakeField("vol", fakeTexture({ width: 4, height: 3, depth: 5, texel: id }));
const row = fakeField("row", fakeTexture({ width: 8, texel: id }));

// --- one wait per read --------------------------------------------------------
{
   const { core, stats } = engine({ plane });
   core.setOutput("raw", { format: "BIN" });
   const p = await core.emit("raw", "#plane");
   assert.deepEqual([stats.submits, stats.maps, stats.waits], [1, 1, 0], "one submit, one map, no extra wait");
   assert.equal(stats.destroyed, stats.buffers, "readback buffer freed");
   assert.equal(p.width, 4);
   assert.equal(p.height, 3);
   assert.equal(p.depth, 1);
   assert.equal(p.z, undefined, "a flat field's payload has no z");
   assert.equal(p.values[(2 * 4 + 3) * 4 + 3], 23, "texel (3,2)");
}

// --- a trigger's emits share one round trip --------------------------------------
{
   const { core, drain, stats } = engine({ plane, vol, row });
   const order = [];
   core.setOutput("a", { format: "BIN", onData: async (p) => { await new Promise(setImmediate); order.push(`a${p.z ?? ""}`); } });
   core.setOutput("b", { format: "JSONL", onData: (p) => order.push(`b:${p.samples[0].value[3]}`) });
   const text = [];
   core.onSystemEvent("output.text", (e) => text.push(e.text));

   await drain("emit(#plane, a); emit(#vol[0.5, 0.5, 0.5], b); emit(#row[0.9]); emit(#plane[0, 0], b);");
   assert.equal(stats.submits, 1, "four emits, one submit");
   assert.equal(stats.maps, 4, "one map per read, awaited together");
   assert.deepEqual(order, ["a", "b:212", "b:0"], "delivered in source order");
   assert.match(text[0], /^#row\[0\.9\] step 7 → /, "keyless emit in the same batch");
   assert.equal(stats.destroyed, stats.buffers);

   order.length = 0;
   await drain("emit(#plane[0, 0], b); flush(); emit(#plane[0.99, 0.99], b);");
   assert.equal(stats.submits, 3, "a non-emit action splits the run");
   assert.deepEqual(order, ["b:0", "b:23"]);
}

// --- volumes: one payload, and as PNG one for each plane; z picks one ------------
{
   const { core, drain, stats } = engine({ vol });
   const got = [];
   core.setOutput("bin", { format: "BIN", onData: (p) => got.push(p) });
   core.setOutput("json", { format: "JSONL", onData: (p) => got.push(p) });

   await drain("emit(#vol, bin); emit(#vol, json);");
   assert.equal(stats.copies, 2, "the whole volume is one copy");
   const [p, { value }] = got;
   assert.equal(got.length, 2);
   assert.deepEqual([p.depth, p.z, p.values.length, p.filename], [5, undefined, 4 * 3 * 5 * 4, "vol_000007.bin"]);
   assert.equal(p.values[((3 * 3 + 1) * 4 + 2) * 4 + 3], 312, "layer 3, row 1, cell 2");
   assert.deepEqual([value.length, value[0].length, value[0][0].length, value[3][1][2]], [5, 3, 4, [2, 1, 3]], "layers of rows of cells");
   const [frame] = decodeFields(p.bytes);
   assert.deepEqual([frame.type, frame.width, frame.height, frame.depth, frame.step], ["F32", 4, 3, 5, 7]);
   assert.deepEqual([...frame.data], [...p.values]);

   const one = await core.emit("bin", "#vol", { z: 0.5 });
   assert.equal(one.z, 2, "z: 0.5 (normalized, like x and y) → the middle plane");
   assert.equal(one.values[3], 200);
   assert.match(one.filename, /_z002\.bin$/);
   assert.equal(decodeFields(one.bytes)[0].depth, 1);
   assert.equal((await core.emit("json", "#vol", { z: 0.5 })).value.length, 3, "and as JSON it is 2D");
   const texel = await core.emit("bin", "#vol", { z: 4, coordSpace: "texel" });
   assert.equal(texel.z, 4, "coordSpace texel → a plane index");
   const clamped = await core.emit("bin", "#vol", { z: 7 });
   assert.equal(clamped.z, 4, "CLAMP bound clamps z like x and y");

   const wrapped = fakeField("wrapped", vol.getTexture(), { bound: "WRAP" });
   const w = engine({ wrapped });
   w.core.setOutput("raw", { format: "BIN" });
   assert.equal((await w.core.emit("raw", "#wrapped", { z: 1.25 })).z, 1, "WRAP wraps z like x and y");

   const signed = fakeField("signed", vol.getTexture(), { coordDom: "SIGNED" });
   const s = engine({ signed });
   s.core.setOutput("raw", { format: "BIN" });
   assert.equal((await s.core.emit("raw", "#signed", { z: -1 })).z, 0, "SIGNED: z = -1 is the first plane");

   const png = engine({ vol });
   const pngs = [];
   png.core.setOutput("img", { format: "PNG", onData: (p) => pngs.push(p) });
   await png.drain("emit(#vol, img);");
   assert.deepEqual(pngs.map((p) => p.filename), [0, 1, 2, 3, 4].map((z) => `vol_000007_z00${z}.png`));
   assert.ok(pngs.every((p) => p.blob.size > 0));

   const cell = engine({ vol });
   const cells = [];
   cell.core.setOutput("v", { format: "JSONL", onData: (p) => cells.push(p.samples[0]) });
   await cell.drain("emit(#vol[0, 0.5, 0.99], v);");
   assert.deepEqual([cells[0].x, cells[0].y, cells[0].z, cells[0].value[3]], [0, 1, 4, 410], "cell at [x, y, z]");

   const keyless = engine({ vol });
   const lines = [];
   keyless.core.onSystemEvent("output.text", (e) => lines.push(e.text));
   await keyless.drain("emit(#vol); emit(#vol[0, 0, 0].x);");
   assert.match(lines[0], /^#vol 4x3x5 FLOAT step 7$/);
   assert.match(lines[1], /^#vol\[0,0,0\]\.x step 7 → 0\.0000$/);
}

// --- z on a flat field is an error, not a silent read of plane 0 ----------------
{
   const { core } = engine({ plane });
   core.setOutput("raw", { format: "BIN" });
   await assert.rejects(() => core.emit("raw", "#plane", { z: 0 }), /#plane is not 3D/);
}

// --- BIN is in field units, like every other format -----------------------------
{
   const ints = fakeField("ints", fakeTexture({ width: 2, format: "rgba32sint", texel: (x) => [3 * x, -7, 2_000_000_001, 0] }), { scale: 1000 });
   const { core } = engine({ ints });
   core.setOutput("raw", { format: "BIN" });
   core.setOutput("txt", { format: "TXT" });
   const p = await core.emit("raw", "#ints");
   assert.equal(p.scale, 1000);
   assert.ok(p.values instanceof Float64Array, "float64: no precision lost beyond the division");
   assert.deepEqual([...p.values.slice(4, 7)], [0.003, -0.007, 2000000.001]);
   assert.equal(new DataView(p.bytes.buffer, p.bytes.byteOffset).getInt32(64 + 16 + 8, true), 2_000_000_001, "bytes stay bit-exact");
   assert.deepEqual((await core.emit("txt", "#ints")).value, [[[0, -0.007, 2000000.001], [0.003, -0.007, 2000000.001]]], "no coordinates: the whole field");
   assert.equal((await core.emit("txt", "#ints", { x: 0.9, component: "x" })).value, 0.003);
   assert.deepEqual((await core.emit("txt", "#ints", { x: 0.9 })).value, [0.003, -0.007, 2000000.001]);
   await assert.rejects(() => core.reader.read("#ints", "RAW"), /unsupported format "RAW", use PNG, BIN, JSONL or TXT/);
   const t = await core.emit("txt", "#ints", { x: 0.9, y: 0.5 });
   assert.deepEqual(t.samples[0].value.slice(0, 3), [...p.values.slice(4, 7)], "BIN agrees with TXT");
}

// --- a failed copy throws, and frees its buffers ---------------------------------
{
   // The field claims 8 wide; its texture is 4 wide → the copy fails validation.
   const liar = fakeField("liar", fakeTexture({ width: 4, texel: id }), { getWidth: () => 8, size: [8, 1, 1] });
   const { core, stats } = engine({ liar, plane });
   core.setOutput("raw", { format: "BIN" });
   await assert.rejects(() => core.emitBatch([{ key: "raw", source: "#plane" }, { key: "raw", source: "#liar" }]), /readback failed: copy is outside the texture/);
   assert.equal(stats.destroyed, stats.buffers, "buffers freed after a failure");
}

// --- the compiler gives coordinates one number for each axis of the field --------
{
   const coordsOf = (dim, at) => {
      const { compiledProgram, errors } = new UtoCompiler().compileUtoProgram(`#A {\n  dim = ${dim};\n  run = C;\n}\n@t(step == 1) {\n  emit(#A${at});\n}\n`, null);
      assert.deepEqual(errors, [], `${dim} ${at}`);
      return compiledProgram.triggers.t.actions[0].coords;
   };
   for (const [dim, at, want] of [
      ["(8, 8, 4)", "[0.1, 0.2, 0.3]", { x: 0.1, y: 0.2, z: 0.3 }],
      ["(8, 8, 4)", "[0.1, 0.2]", { x: 0.1, y: 0.2, z: 0.2 }],
      ["(8, 8, 4)", "[0.1]", { x: 0.1, y: 0.1, z: 0.1 }],
      ["(8, 8)", "[0.1, 0.2, 0.3]", { x: 0.1, y: 0.2 }],
      ["(8, 8)", "[0.1]", { x: 0.1, y: 0.1 }],
      ["8", "[0.1, 0.2]", { x: 0.1 }],
      ["(8, 8, 4)", "", null],
   ]) assert.deepEqual(coordsOf(dim, at), want, `${dim} ${at}`);

   const p = new TriggerParser();
   p.setValidFields(["#A"]);
   p.setValidProperties(getTriggerPredicateProps());
   p.setValidActions(getTriggerActionNames());
   assert.deepEqual(p.parse("@t(#A[0.5].x > 0.5){ halt(); }").triggers[0].predicate.coords, { x: 0.5, y: 0.5 });
   const bad = p.parse("@t(#A[0, 0, 0].x > 0.5){ halt(); }");
   assert.ok([...bad.errors, ...(bad.triggers[0]?.errors ?? [])].some((e) => /two coordinates/.test(String(e.message ?? e))), "a condition reads a flat field");
}

console.log("Log readback: one wait, batched triggers, coordinates by axis, volumes, BIN and JSON in field units, GPU errors and buffer cleanup passed");
