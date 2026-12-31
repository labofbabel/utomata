/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/harness.js — run sketches on the GPU and check the results.
//
// Runs in a browser page (tests/gpu/index.html) and, unchanged, in
// Deno (tests/gpu/run-tests.mjs). Chrome compiles WGSL with Tint, Deno
// with naga, so running both catches compiler differences.
//
// `runSketch` compiles a sketch on a fresh engine, runs a batch, and returns
// every field's emitted WGSL, every compile rejection, and the fields you
// asked for, read back in field units. A rejected field is reported, never
// silently read as zeros.

import { Utomata } from "../../src/index.js";
import { WGSLFieldBackend } from "../../src/wgsl/WGSLFieldBackend.js";

// Capture emitted WGSL per field (the real emission path, unchanged).
const emitted = new Map();
const compileWGSL = WGSLFieldBackend.compile;
WGSLFieldBackend.compile = function (opts) {
   const kernel = compileWGSL.call(this, opts);
   emitted.set(opts?.program?.fieldName, kernel.code);
   return kernel;
};

let devicePromise = null;
export function gpuDevice() {
   devicePromise ??= (async () => {
      if (!globalThis.navigator?.gpu) throw new Error("No WebGPU here.");
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error("No WebGPU adapter.");
      return adapter.requestDevice();
   })();
   return devicePromise;
}

/**
 * Compile `source`, run `ticks` batch ticks, read back the `read` fields.
 * @returns {{ fields: Record<string, Field3>, wgsl: Record<string, string>,
 *             rejected: Record<string, string[]> }}
 *   Field3: { width, height, depth, at(x, y = 0, z = 0) → [r, g, b] }
 */
export async function runSketch(source, { ticks = 3, read = [], until = null, seed = 0 } = {}) {
   const device = await gpuDevice();
   const u = new Utomata({ device });
   await u.init();
   u.setSeed(seed);

   emitted.clear();
   const rejected = {};
   u.onSystemEvent("compile.result", (r) => {
      if (r?.status !== "rejected") return;
      rejected[r.target] = (r.diagnostics ?? []).map((d) => `${d.phase ?? ""}: ${d.message ?? d}`);
   });

   const result = u.compile(source, { set: true });
   if (result.messages.some((m) => m.severity === "error")) {
      throw new Error(`compile failed: ${JSON.stringify(result.messages).slice(0, 600)}`);
   }
   await u.whenCompiled();
   if (ticks > 0) await u.runBatch({ ticks });

   const readAll = async () => {
      const out = {};
      for (const name of read) {
         if (!rejected[name]) out[name] = await readWhole(u, name);
      }
      return out;
   };
   let fields = await readAll();

   // `until(fields)`: keep ticking until it holds (up to ~4 s). whenCompiled()
   // waits for field kernels only; formation pipelines are built when first
   // drawn, so a viewport shows the background for the first frames.
   for (let i = 0; until && !until(fields) && i < 40; i++) {
      await new Promise((r) => setTimeout(r, 100));
      await u.runBatch({ ticks: 2 });
      fields = await readAll();
   }
   // Not destroyed: destroy() right after a batch races the engine's own
   // in-flight submits. Each sketch gets a fresh engine.
   return { fields, wgsl: Object.fromEntries(emitted), rejected };
}

export async function readWhole(u, name) {
   const key = `__read_${name}`;
   u.setOutput(key, { format: "RAW", onData: () => {} });
   const got = await u.emit(key, `#${name}`, {});
   const planes = Array.isArray(got) ? got : [got];
   const { width, height } = planes[0];
   return {
      width, height, depth: planes.length,
      at(x, y = 0, z = 0) {
         const v = planes[z].values;
         const i = (y * width + x) * 4;
         return [v[i], v[i + 1], v[i + 2]];
      },
   };
}

/** A results collector: `check(ok, label, detail)` per assertion. */
export function createReport(onResult = () => {}) {
   const results = [];
   return {
      results,
      check(ok, label, detail = "") {
         if (typeof label !== "string") throw new TypeError("check(ok, label, detail): label must be text");
         const r = { ok: Boolean(ok), label, detail: ok ? "" : String(detail) };
         results.push(r);
         onResult(r);
      },
      get passed() { return results.filter((r) => r.ok).length; },
      get failed() { return results.filter((r) => !r.ok).length; },
   };
}

export const near = (a, b, eps = 1e-4) => Math.abs(a - b) <= eps;
export const fmt = (v) => (Array.isArray(v) ? v.map((n) => +n.toFixed(4)).join(", ") : String(v));

/** The errors and warnings of a program, from what compile() returns. */
export const problems = (state) => [...state.messages, ...state.blocks.flatMap((b) => b.messages)]
   .filter((m) => m.severity !== "note");
