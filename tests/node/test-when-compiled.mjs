/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { UtomataOrchestrator } from "../../src/core/UtomataOrchestrator.js";

// ---------------------------------------------------------------------------
// whenCompiled() must SETTLE kernels, not merely observe them.
//
// A live field's rebuild is kicked lazily (the scheduler calls compileAsync
// from FieldRuntime._encodeKernelOnce each tick). Right after compile(), no
// build is in flight — so a whenCompiled() that only awaited an existing
// _compilePromise returned immediately, and callers resumed onto the OLD
// kernel (invalidation keeps the previous `pipeline` object: supersession).
//
// The method is exercised via .call() on a fake `this` so these invariants are
// testable without a GPU device.
// ---------------------------------------------------------------------------

const whenCompiled = UtomataOrchestrator.prototype.whenCompiled;

// A kernel stub modelling the real lazy/coalescing contract: compileAsync()
// sets _compilePromise, and resolving it clears dirty + the promise.
function makeKernel({ dirty = false, supersedeTimes = 0 } = {}) {
  const k = {
    _kernelDirty: dirty,
    _compilePromise: null,
    compiles: 0,
    _superseded: supersedeTimes,
    compileAsync() {
      if (this._compilePromise) return this._compilePromise;
      this.compiles++;
      this._compilePromise = Promise.resolve().then(() => {
        this._compilePromise = null;
        // Model supersession: a newer candidate arrived mid-build, so the
        // kernel is still compiling after this build resolves.
        if (this._superseded > 0) this._superseded--;
        else this._kernelDirty = false;
        return true;
      });
      return this._compilePromise;
    },
  };
  return k;
}

// --- Formations are awaited too: a field can read a viewport that draws them.
{
  let built = false;
  const formation = {
    compilePromise: null,
    ensurePipeline() {
      if (built || this.compilePromise) return built;
      this.compilePromise = new Promise((r) => setTimeout(r, 5)).then(() => {
        built = true;
        this.compilePromise = null;
      });
      return false;
    },
  };
  await whenCompiled.call({ fields: new Map(), viewportOutputs: () => [], formations: new Map([["s", formation]]), device: {} });
  assert.equal(built, true, "whenCompiled waited for the formation");
}

const orch = (kernels) => ({
  fields: new Map(kernels.map((k, i) => [`f${i}`, { _kernel: k }])),
});

// --- 1) A dirty kernel with NO in-flight build is started and awaited --------
// This is the regression: the old implementation awaited nothing here.
{
  const k = makeKernel({ dirty: true });
  await whenCompiled.call(orch([k]));

  assert.equal(k.compiles, 1, "whenCompiled starts the pending rebuild");
  assert.equal(k._kernelDirty, false, "kernel is clean once whenCompiled resolves");
}

// --- 2) An already-clean kernel is not rebuilt -------------------------------
{
  const k = makeKernel({ dirty: false });
  await whenCompiled.call(orch([k]));

  assert.equal(k.compiles, 0, "a clean kernel is never recompiled");
}

// --- 3) An in-flight build is awaited (not double-started) -------------------
{
  const k = makeKernel({ dirty: true });
  k.compileAsync();                      // build already running
  assert.equal(k.compiles, 1, "precondition: one build in flight");

  await whenCompiled.call(orch([k]));

  assert.equal(k.compiles, 1, "in-flight build is awaited, not restarted");
  assert.equal(k._kernelDirty, false, "kernel settled");
}

// --- 4) Supersession: a rebuild dirtied mid-flight is retried until clean ----
{
  const k = makeKernel({ dirty: true, supersedeTimes: 2 });
  await whenCompiled.call(orch([k]));

  assert.equal(k.compiles, 3, "superseded builds are retried until stable");
  assert.equal(k._kernelDirty, false, "settles after supersession");
}

// --- 5) All fields settle, not just the first --------------------------------
{
  const ks = [makeKernel({ dirty: true }), makeKernel({ dirty: true }), makeKernel()];
  await whenCompiled.call(orch(ks));

  assert.deepEqual(ks.map((k) => k.compiles), [1, 1, 0], "each dirty field built once");
  assert.ok(ks.every((k) => !k._kernelDirty), "every field is clean");
}

// --- 6) A perpetually-dirty kernel is bounded, not an infinite loop ----------
{
  const k = makeKernel({ dirty: true, supersedeTimes: Infinity });
  const warns = [];
  const realWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(" "));
  try {
    await whenCompiled.call(orch([k]));
  } finally {
    console.warn = realWarn;
  }

  assert.ok(k.compiles <= 8, `bounded rounds (got ${k.compiles})`);
  assert.equal(warns.length, 1, "warns once when it gives up");
  assert.match(warns[0], /still compiling/, "the warning explains why");
}

// --- 7) Fields without a kernel are skipped safely ---------------------------
{
  const o = { fields: new Map([["a", null], ["b", {}], ["c", { _kernel: makeKernel({ dirty: true }) }]]) };
  await whenCompiled.call(o);           // must not throw
  assert.equal(o.fields.get("c")._kernel._kernelDirty, false, "the real kernel still settled");
}

console.log("whenCompiled settle-semantics invariants passed");
