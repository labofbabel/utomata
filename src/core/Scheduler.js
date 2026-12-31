/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Scheduler.js

import { DEFAULT_FIELD_NAME, THUMBNAIL_FIELD_NAME } from "../lang/UtoLexicon.js";

/** A trigger's cell, as a key: the same cell of the same field is read once. */
const cellKey = (p) => `${p.source}|${p.coords.x}|${p.coords.y}`;

/** Actions that only command fields. */
const FIELD_VERBS = new Set(["set", "run", "stop", "step"]);

export class Scheduler {
  constructor(utomata, opts = {}) {
    this.utomata = utomata;

    // Fixed simulation clock
    this.simHz = opts.simHz ?? 60;
    this.maxTicksPerFrame = opts.maxTicksPerFrame ?? this.simHz;
    this.offlineTimeStep = opts.offlineTimeStep ?? 1 / 60;

    this.tick = 0;
    this.simAccumulator = 0;
    this.lastSimFrameTimeMs = null;

    // False until the first tick after construction / resetClock(). Only used
    // to make the first computed frame index 0 instead of 1 — it does NOT gate
    // clock advancement. CLOCK POLICY: the global clock advances on every tick
    // while running, whether or not any field steps (no fields, paused fields,
    // kernels still compiling). set() → resetClock() is the ONLY zeroing event.
    this._clockStarted = false;

    this.running = false;

    // When false, runBatch (offline/headless batch advancing) warns once and
    // no-ops. Realtime play/pause/step is unaffected. Exported scenes set this
    // false — batch is a local-dev/CLI feature with no meaning in a live player.
    this._batchEnabled = true;
    this._batchWarned = false;

    // Source-order stepping
    this.fieldOrderNames = [];
    this.fieldOrder = [];
    this.fieldOrderDirty = true;

    // Trigger runtime state. Definitions live on Utomata.
    this.triggerEnabled = new Map();
    this.triggerActive = new Map();

    // DSL emit()/flush()/end() actions, enqueued during trigger eval and drained
    // after the tick's GPU work completes (so readbacks see settled state).
    // Batch/offline only for now (drained in runOffline).
    this._pendingDrainActions = [];
    this._offline = false;
    this._warnedRealtimeDrain = false;

    // Verbs that parsed as valid but have no dispatch arm here. Warned once
    // each, so a declared-but-unwired action verb can never fail silently
    // again (which is exactly how `step` stayed a no-op).
    this._warnedUnknownVerbs = new Set();

    // Experiment halt: stops the global clock until an external resume(). The
    // offline loop breaks on it; the realtime loop idles (running=false). Set by
    // DSL halt() or the supervisory facade halt(). Cleared only by resume().
    this._haltRequested = false;

    // A trigger on a cell, `@t(#A[x,y].x > v)`, needs a value from the GPU. The
    // tick's encoder copies the cells; the triggers are evaluated when the copy
    // arrives, and no tick runs before that. So a trigger always acts between
    // the tick it reads and the next one. See step() and settle().
    this._settling = null;      // { tick, simTimeSeconds, record, promise }
    this._cellValues = null;    // Map(key → value) for the evaluation under way
    this._owedTicks = 0;        // due ticks that wait for the copy
    this.simTimeSeconds = 0;    // of the latest tick
  }

  /**
   * Halt the global simulation clock until resume(). In batch this breaks the
   * offline loop (returns { halted:true }); in realtime it idles the stepping.
   * Used both by DSL halt() (pause for recompilation between experiment runs)
   * and as a supervisory failsafe. Does not finalize anything — that's resume()
   * / the client's call.
   */
  halt(reason = "halt") {
    this._haltRequested = true;
    this.running = false;
    this.simAccumulator = 0;
    this._owedTicks = 0;
    this.lastSimFrameTimeMs = null;
    this._emitSystem("scheduler.halted", { reason, tick: this.tick });
  }

  /**
   * Clear a halt and restart the clock. In realtime, stepping resumes. In batch,
   * the client re-invokes runBatch() to continue (resume just clears the flag so
   * the next run isn't immediately broken). Callers should ensure any pending
   * recompile has committed before resuming, to avoid stale-kernel ticks.
   */
  resume(reason = "resume") {
    this._haltRequested = false;
    this.running = true;
    this.lastSimFrameTimeMs = null;
    this._emitSystem("scheduler.resumed", { reason, tick: this.tick });
  }

  // =========================================================
  // Global scheduler control
  // =========================================================

  run() {
    if (this.running) return;

    this.running = true;

    this.utomata?._emitSystemEvent?.('scheduler.stateChanged', this.getReport(), {
      source: 'Scheduler',
      reason: 'run',
    });
  }

  stop() {
    const wasRunning = this.running;

    this.running = false;
    this.simAccumulator = 0;
    this._owedTicks = 0;
    this.lastSimFrameTimeMs = null;

    if (wasRunning) {
      this.utomata?._emitSystemEvent?.('scheduler.stateChanged', this.getReport(), {
        source: 'Scheduler',
        reason: 'stop',
      });
    }
  }

  kill() {
    this.stop();
  }

  /**
   * Reset the global simulation clock and trigger edge state to a fresh start.
   * Field state is NOT touched here — callers re-seed fields separately.
   *
   * CLOCK POLICY: this is the ONLY way the global step count is zeroed, and
   * set() is the only path that requests it — the global set() below, and
   * compile(set:true) (project load/import), which has explicit set semantics.
   * Live-code compiles, play/pause, batch start/end, and halts never reset the
   * clock, so global-clock triggers stay anchored across edits and transport
   * transitions. Field-level `step` mirrors this: field.set() is the only
   * thing that zeroes it.
   */
  resetClock() {
    this.tick = 0;
    this.simAccumulator = 0;
    this.lastSimFrameTimeMs = null;
    // Re-arm the anchor: the clock will hold at 0 until the next real step, so
    // a reload/reset lines its global step up with the fields' fresh steps.
    this._clockStarted = false;
    this.resetTriggerState();

    // Triggers must not act on cells read before the reset.
    this._settling = null;
    this._owedTicks = 0;
  }

  set(field = null) {
    if (field) {
      return this.setField(field);
    }

    this.resetClock();

    // A global set restarts the whole program from a clean slate, so it must
    // also resume any field that was individually stopped (e.g. by a `stop(#A)`
    // trigger). Otherwise a field paused during the previous run would stay
    // frozen after the reset, and the program wouldn't start consistently.
    // Resume first, then re-init state: runAllFields clears the per-field pause
    // and the rules that triggers chose, and setAllFields re-seeds state and zeroes each field's step.
    this.runAllFields();
    this.setAllFields();

    this._emitSystem("scheduler.set", this.getReport());

    return true;
  }

  /**
   * Encode one tick and the actions of its triggers. A step(#A) action may have
   * to submit `encoder` first, with `next(encoder)`, which returns a new one.
   * Returns the encoder to go on with.
   */
  step(encoder, next = (e) => this.utomata.submitAndRenew(e)) {
    // `step` is the 0-based index of the frame about to be computed, and it is
    // the SINGLE source of truth read identically by field kernels, formation
    // and viewport expressions, and triggers. The kernel reads it at dispatch;
    // `this.tick` is then left equal to that same index so render-time readers
    // see the value the just-computed frame was made with — not a counter that
    // has already advanced. (The previous post-increment exposed `index + 1` at
    // render time, one ahead of the displayed frame: the formation phase bug.)
    //
    // CLOCK POLICY: the clock advances on EVERY tick while running — with no
    // fields at all, with every field paused, or while kernels are still
    // compiling on load. Global-clock triggers therefore always fire on
    // schedule. The only zeroing event is set()/resetClock(). Load anchoring
    // (global step == field steps after async kernel warm-up) is handled by
    // the compile(set:true) path: once every kernel has compiled it runs one
    // global scheduler.set(), which zeroes the clock and re-seeds all fields
    // together.
    const frameIndex = this._clockStarted ? this.tick + 1 : 0;

    const simTimeSeconds =
      this.simHz > 0
        ? frameIndex / this.simHz
        : frameIndex * this.offlineTimeStep;

    this.simTimeSeconds = simTimeSeconds;

    // [PROFILER] one simulation tick (all fields, all formations)
    const __profStep = this.utomata?.profiler?.start("scheduler.tick");
    this.encodeSimulationTick(encoder, frameIndex, simTimeSeconds);

    this._clockStarted = true; // frameIndex was 0 for the first frame
    this.tick = frameIndex; // scheduler.tick == index of the frame just computed

    const cells = this._triggerCells();
    if (cells.length) {
      // Every trigger waits, not only those on cells, to keep source order.
      const record = this.utomata.reader.recordCells(encoder, cells);
      this._settling = { tick: this.tick, simTimeSeconds, record, promise: null };
    } else {
      encoder = this.evaluateTriggersAfterTick(this.tick, simTimeSeconds, encoder, next);
    }

    __profStep?.end({ tick: this.tick, fields: this.utomata?.fields?.size ?? 0 });
    return encoder;
  }

  /** The cells that enabled triggers compare, each once. */
  _triggerCells() {
    const cells = new Map();
    for (const { name, def } of this.utomata.listTriggers()) {
      const p = def?.predicate;
      if (p?.kind !== "fieldCell" || this.triggerEnabled.get(name) === false) continue;
      const field = this.getFieldByTriggerRef(p.source);
      const key = cellKey(p);
      if (field) cells.set(key, { key, field, x: p.coords.x, y: p.coords.y });
    }
    return [...cells.values()];
  }

  /** True after a step() whose triggers still need settle(). */
  needsSettle() {
    return this._settling !== null && this._settling.promise === null;
  }

  /**
   * Evaluate the triggers of a tick that read cells. Call it after submitting
   * the encoder given to step(). Resolves at once when there is nothing to do.
   */
  settle() {
    const s = this._settling;
    if (!s) return Promise.resolve();
    s.promise ??= (async () => {
      let values = null;
      try {
        values = s.record ? await this.utomata.reader.takeCells(s.record) : new Map();
      } catch (err) {
        if (!this.utomata?._destroyed && !this.utomata?._deviceLost) {
          console.warn("[Scheduler] could not read the cells of this tick's triggers:", err);
          if (this._offline && this._settling === s) {
            this._settling = null;
            throw err;   // a batch must not go on without them
          }
        }
      }
      if (this._settling !== s) return;   // reset meanwhile
      this._settling = null;
      if (!values || this.utomata?._destroyed) return;
      this._cellValues = values;
      try {
        this.evaluateTriggersAfterTick(s.tick, s.simTimeSeconds);
      } finally {
        this._cellValues = null;
      }
    })();
    return s.promise;
  }

  /**
   * With a trigger on a cell, one tick at a time: the rest is owed, and runs
   * as soon as the triggers have been evaluated (see Utomata's tick()).
   */
  _limitToOneTick(due) {
    const max = this.utomata?.clock === "manual" ? 1 : this.maxTicksPerFrame;
    const total = this._owedTicks + due;
    if (this._settling) {
      this.settle();
      this._owedTicks = Math.min(total, max);
      return 0;
    }
    const run = Math.min(total, 1);
    this._owedTicks = Math.min(total - run, max);
    return run;
  }

  /** Whether a tick is owed and can run now. */
  canRunOwedTick() {
    return this._owedTicks > 0 && this.running && !this._offline && !this._settling &&
      !this.utomata?.isBaselinePending?.();
  }

  /** Encode one owed tick. Returns the encoder to submit. */
  encodeOwedTick(encoder) {
    this._owedTicks -= 1;
    const startTick = this.tick;
    encoder = this.step(encoder);
    this.utomata?._emitFrameEvent?.('frame.ticks', {
      ticksToRun: 1, startTick, endTick: this.tick, timeMs: this.lastSimFrameTimeMs,
    }, { source: 'Scheduler' });
    return encoder;
  }

  /**
   * Encode the ticks due at `timeMs`. Uniform writes land before a submitted
   * encoder runs, so ticks that share one would all read the last `step`:
   * `next(encoder)` submits it and returns a new one for the following tick.
   */
  encodeDueTicksForFrame(encoder, timeMs, next = (e) => e) {
    let ticksToRun = this.getTicksForFrame(timeMs);
    if (this._settling || this._triggerCells().length) ticksToRun = this._limitToOneTick(ticksToRun);
    else this._owedTicks = 0;

    if (ticksToRun <= 0) return 0;

    const startTick = this.tick;

    for (let i = 0; i < ticksToRun; i++) {
      if (i > 0) encoder = next(encoder);
      encoder = this.step(encoder, next);
    }

    this.utomata?._emitFrameEvent?.('frame.ticks', {
      ticksToRun,
      startTick,
      endTick: this.tick,
      timeMs,
    }, {
      source: 'Scheduler',
    });

    return ticksToRun;
  }

  setRate(simHz) {
    const n = Number(simHz);

    if (!Number.isFinite(n) || n < 0) {
      throw new Error(`[Scheduler] simHz must be a non-negative number`);
    }

    const previous = this.simHz;
    this.simHz = n;

    this._emitSystem("scheduler.rateChanged", {
      previous,
      simHz: this.simHz,
      report: this.getReport(),
    });

    this._emitSystem("scheduler.settingsChanged", this.getReport());
  }

  setMaxTicksPerFrame(n) {
    if (!Number.isInteger(n) || n < 1) {
      throw new Error(`[Scheduler] maxTicksPerFrame must be a positive integer`);
    }

    this.maxTicksPerFrame = n;
  }

  getTick() {
    return this.tick;
  }

  // =========================================================
  // Field order
  // =========================================================

  setFieldOrder(names) {
    this.fieldOrderNames = Array.isArray(names) ? [...names] : [];
    this.fieldOrderDirty = true;
  }

  markFieldOrderDirty() {
    this.fieldOrderDirty = true;
    this.fieldOrder = [];
  }

  getFieldsInStepOrder() {
    if (!this.fieldOrderDirty) {
      return this.fieldOrder;
    }

    const ordered = [];
    const seen = new Set();

    // Primary order: source declaration order from compiler textModel.
    for (const name of this.fieldOrderNames) {
      if (name === DEFAULT_FIELD_NAME) continue;
      // Thumbnail field: allocated + compiled but only ever stepped on demand
      // by captureThumbnail() — free at runtime.
      if (name === THUMBNAIL_FIELD_NAME) continue;

      const field = this.utomata.getField(name);
      if (!field) continue;

      ordered.push(field);
      seen.add(name);
    }

    // Fallback: include fields created manually through API.
    for (const field of this.utomata.listFields()) {
      if (!field || field.internal) continue;
      if (seen.has(field.name)) continue;

      ordered.push(field);
      seen.add(field.name);
    }

    this.fieldOrder = ordered;
    this.fieldOrderDirty = false;

    return this.fieldOrder;
  }

  // =========================================================
  // Frame/tick accounting
  // =========================================================

  /** Whether runBatch() is stepping now. */
  isBatchRunning() {
    return this._offline;
  }

  /** The next frame starts counting time anew. */
  dropElapsedTime() {
    this.lastSimFrameTimeMs = null;
    this.simAccumulator = 0;
  }

  getTicksForFrame(timeMs) {
    if (!this.running) return 0;
    if (this.simHz === 0) return 0;

    // LOAD GATE. While the load-time baseline SET is pending, no tick is due.
    //
    // This does NOT change the CLOCK POLICY in step(): once a tick runs, the
    // clock advances unconditionally. What it changes is when ticks BECOME
    // due. Kernels compile asynchronously, so running before the baseline
    // lands means the global clock ticks while fields are still warming up —
    // the fields miss those ticks and their own `step` falls permanently
    // behind the global one. That divergence then leaks into anything keyed on
    // a field's step (e.g. `autoKey: "step"` filenames) while triggers fire on
    // the global step.
    //
    // A program with no fields has nothing to wait for: whenCompiled()
    // resolves immediately, so this gate is never engaged.
    if (this.utomata?.isBaselinePending?.()) {
      // Drop the frame-time anchor too, or the wait would accumulate a
      // backlog and the clock would jump forward the moment the gate lifts.
      this.dropElapsedTime();
      return 0;
    }

    if (this.lastSimFrameTimeMs === null) {
      this.lastSimFrameTimeMs = timeMs;
      return 0;
    }

    const dtSeconds = Math.max(0, (timeMs - this.lastSimFrameTimeMs) / 1000);
    this.lastSimFrameTimeMs = timeMs;

    this.simAccumulator += dtSeconds * this.simHz;

    const availableTicks = Math.floor(this.simAccumulator);
    if (availableTicks <= 0) return 0;

    const ticksToRun = Math.min(availableTicks, this.maxTicksPerFrame);
    this.simAccumulator -= ticksToRun;

    // Drop backlog after stalls.
    if (availableTicks > this.maxTicksPerFrame) {
      this.simAccumulator = 0;
    }

    return ticksToRun;
  }


  // Encodes one RUN for every due field and commits them. Returns the number
  // of fields that actually stepped this tick (0 while kernels are still
  // compiling on load, or when no steppable field exists). Informational only:
  // the global clock advances regardless — see the CLOCK POLICY in step().
  encodeSimulationTick(encoder, tick, simTimeSeconds) {
    return this._encodePass(this.getFieldsInStepOrder(), encoder, tick, simTimeSeconds);
  }

  /** One pass over `fields`: all read the state before it. */
  _encodePass(fields, encoder, tick, simTimeSeconds, forced = false) {
    for (const field of fields) field.planStep?.(tick, forced);

    this.utomata.encodeViewportPoses?.(encoder, fields.map((f) => f.dependencies ?? []));

    // Encode all first.
    let steppedCount = 0;
    const drawings = new Map();   // of viewports: one serves all fields of its size
    for (const field of fields) {
      if (field.encodeStep(encoder, tick, simTimeSeconds, drawings)) steppedCount++;
    }

    // Then commit all.
    for (const field of fields) {
      field.commitStep(tick, encoder);
    }

    return steppedCount;
  }

  // =========================================================
  // Field commands
  // =========================================================

  runField(name, context = {}) {
    const field = this.utomata.getField(name);
    if (!field || typeof field.run !== "function") return false;

    field.run(context);

    return true;
  }

  stopField(name, context = {}) {
    const field = this.utomata.getField(name);
    if (!field || typeof field.stop !== "function") return false;

    field.stop(context);

    return true;
  }

  setField(name, context = {}) {
    const field = this.utomata.getField(name);
    if (!field || typeof field.set !== "function") return false;

    field.set(context);

    return true;
  }

  /**
   * DSL `step(#A, count)`: advance a field at once, `count` times. Each step
   * reads what the one before it left. Works on a stopped field and off its
   * beat, and does not resume it. Without an encoder it submits its own.
   * Returns the encoder to go on with.
   */
  stepField(name, count = 1, { encoder = null, next, tick = this.tick, simTimeSeconds = this.simTimeSeconds } = {}) {
    const u = this.utomata;
    const field = u.getField(name);
    if (!field) return encoder;

    const own = !encoder;
    if (own) {
      encoder = u.device.createCommandEncoder();
      next = (e) => u.submitAndRenew(e);
    }
    // Drawing a viewport writes its uniforms, which would reach drawings
    // already in this encoder.
    const draws = field.readsViewport();

    for (let i = 0; i < count; i++) {
      if (draws) encoder = next(encoder);
      this._encodePass([field], encoder, tick, simTimeSeconds, true);
    }

    if (!own) return encoder;
    u._submitCommandEncoderSafely(encoder, { label: "step()", source: "Scheduler" });
    return null;
  }

  runAllFields() {
    for (const field of this.getFieldsInStepOrder()) {
      if (field && typeof field.run === "function") field.run();
      field?.resetRule?.();
    }
  }

  stopAllFields() {
    for (const field of this.getFieldsInStepOrder()) {
      if (field && typeof field.stop === "function") field.stop();
    }
  }

  setAllFields() {
    // A `set` may read `#A.step` of a field whose turn comes later.
    for (const field of this.getFieldsInStepOrder()) if (field) field.step = 0;
    for (const field of this.getFieldsInStepOrder()) {
      if (field && typeof field.set === "function") field.set();
    }
  }

  // =========================================================
  // Trigger runtime state
  // =========================================================


  onTriggerChanged(name) {
    if (!this.triggerEnabled.has(name)) {
      this.triggerEnabled.set(name, true);
    }

    this.triggerActive.delete(name);
  }

  onTriggerDeleted(name) {
    this.triggerEnabled.delete(name);
    this.triggerActive.delete(name);
  }

  resetTriggerState() {
    this.triggerActive.clear();
  }

  enableTrigger(name) {
    if (this.utomata.getTrigger(name)) {
      this.triggerEnabled.set(name, true);
    }
  }

  disableTrigger(name) {
    if (this.utomata.getTrigger(name)) {
      this.triggerEnabled.set(name, false);
    }
  }

  isTriggerEnabled(name) {
    return this.triggerEnabled.get(name) !== false;
  }


  /** Returns the encoder to go on with, see step(). */
  evaluateTriggersAfterTick(tick, simTimeSeconds, encoder, next) {
    const triggers = this.utomata.listTriggers();
    // Test every condition before acting: a trigger that resets a field must
    // not change what the next one sees.
    const due = [];

    // `#A.step` is tested when #A steps, not while it waits.
    const newSteps = new Map(this.getFieldsInStepOrder().map((field) => [field.name, field.takeNewSteps()]));

    for (const record of triggers) {
      const name = record.name;
      const trigger = record.def;

      if (!name || !trigger) continue;
      if (this.triggerEnabled.get(name) === false) continue;

      const isActive = this.evaluateTriggerPredicate(trigger.predicate, newSteps);
      const wasActive = this.triggerActive.get(name) === true;

      this.triggerActive.set(name, isActive);

      // A periodic predicate, and any on a field's step, is an event: it fires
      // whenever it matches, including "% 1 == 0", which always does. A cell,
      // or `step == N`, stays true: it fires when it becomes so.
      const { kind, source } = trigger.predicate ?? {};
      const isEvent = kind === "periodic" || (kind === "comparison" && source);

      if (!isActive || (wasActive && !isEvent)) continue;

      if (Array.isArray(trigger.actions)) due.push(...trigger.actions);
    }

    for (const action of due) {
      encoder = this.executeTriggerAction(action, { encoder, next, tick, simTimeSeconds });
    }
    return encoder;
  }

  /**
   * The value a global-clock predicate (`step` / `tick`) compares against.
   *
   * It is the 0-based index of the latest computed frame — the SAME value a
   * field kernel, a formation, and a viewport read for that frame (see step()).
   * `this.tick` is left equal to that index after each tick, so this is simply
   * `this.tick`. A `step == N` trigger therefore fires at frame N (and `step ==
   * 0` fires on the first frame).
   *
   * The origin is `resetClock()`, fired ONLY via set() semantics — the global
   * set()/reset and compile(set:true) (project load/import) — so the index
   * counts from 0 at program start regardless of how long the clock ran
   * before, and is never disturbed by live edits or batch transitions. This is
   * the single source of truth for the global step; do not read `this.tick`
   * directly in predicate code.
   */
  globalStepValue() {
    return this.tick;
  }

  /** `newSteps`: field name → the steps it took since the last test, as ranges [first, last]. */
  evaluateTriggerPredicate(predicate, newSteps) {
    if (!predicate || typeof predicate !== "object") return false;

    // Single-cell field-value predicate: #A[x,y].component < | > value.
    // The value is the one after the tick being evaluated (see settle()).
    if (predicate.kind === "fieldCell") {
      const cell = this._cellValues?.get(cellKey(predicate));
      if (!Array.isArray(cell)) return false;
      const idx = predicate.component === "y" ? 1 : predicate.component === "z" ? 2 : 0;
      // Cells hold 32-bit numbers: compare with the threshold as one, or a cell
      // set to 0.1 is "> 0.1". NaN is neither above nor below anything.
      const c = Math.fround(cell[idx]);
      const threshold = Math.fround(predicate.value);
      return predicate.op === "<" ? c < threshold : c > threshold;
    }

    // Several steps of a field in one tick are tested as ranges, so that none
    // is missed; the trigger fires once.
    const ranges = predicate.source
      ? newSteps?.get(this.normalizeFieldRef(predicate.source))
      : [[this.globalStepValue(), this.globalStepValue()]];
    return ranges?.some(([first, last]) => this._matchesStep(predicate, first, last)) ?? false;
  }

  _matchesStep(predicate, first, last) {
    switch (predicate.kind) {
      case "comparison":
        return first <= predicate.value && predicate.value <= last;

      case "periodic": {
        const { every, phase } = predicate;
        if (!Number.isInteger(every) || every < 1) return false;
        const latest = last - ((last - phase) % every + every) % every;   // the last match up to `last`
        return latest >= first;
      }

      default:
        return false;
    }
  }


  executeTriggerAction(action, context) {
    const { encoder } = context;
    if (!action || typeof action !== "object") return encoder;

    // BATCH / offline: defer EVERY action to the post-sync drain so they run in
    // SOURCE ORDER on settled GPU state. This is essential when a trigger mixes
    // a readback with a state change — e.g. `emit(#A, frame); set(#A);` — the read
    // must capture the evolved step BEFORE set() resets it. (See _drainActions.)
    if (this._offline) {
      this._pendingDrainActions.push(action);
      return encoder;
    }

    // REALTIME: there is no post-submit drain here, so emit/flush/end/next/halt
    // can't run correctly — drop them with a one-time notice. set/run/stop
    // execute immediately (the live-coding behaviour), into the tick encoder.
    const verb = action.verb;
    if (verb === "emit" || verb === "flush" || verb === "end" || verb === "next" || verb === "halt") {
      if (!this._warnedRealtimeDrain) {
        console.warn(
          "[Scheduler] DSL emit()/flush()/end()/next()/halt() run only in batch/offline mode (runBatch); ignored in realtime."
        );
        this._warnedRealtimeDrain = true;
      }
      return encoder;
    }

    return this._fieldAction(action, context);
  }

  /** set, run, stop or step. Returns the encoder to go on with. */
  _fieldAction({ verb, field, count, rule }, context = {}) {
    const name = this.normalizeFieldRef(field);
    switch (verb) {
      case "run": this.runField(name, { ...context, rule }); break;
      case "stop": this.stopField(name, context); break;
      case "set": this.setField(name, context); break;
      case "step": return this.stepField(name, count, context);
      default: this._warnUnknownVerb(verb); break;
    }
    return context.encoder;
  }

  /**
   * Drain queued trigger actions IN SOURCE ORDER, on settled GPU state. Called
   * by runOffline after the tick's GPU sync.
   *   emit  → utomata.emit (awaited readback of the current state), or
   *           utomata.emitText → "output.text" event when no output key given
   *   flush → emits "output.flush"
   *   next  → emits "input.next"
   *   halt  → halt()
   *   end   → emits "output.end" (returns ended=true)
   *   set/run/stop/step → field command, self-managed encoder (no tick encoder here)
   * Order matters: a emit() before a set() in the same trigger reads the evolved
   * state first, then set() resets. Returns true if an end() was seen.
   */
  async _drainActions() {
    if (this._pendingDrainActions.length === 0) return false;

    const queue = this._pendingDrainActions;
    this._pendingDrainActions = [];

    const u = this.utomata;
    let ended = false;

    for (let i = 0; i < queue.length; i++) {
      const a = queue[i];
      if (a.verb === "emit") {
        // Consecutive emit()s read the same settled state, so they share ONE
        // GPU round trip (emitBatch). Delivery stays in source order. The
        // run stops at the first non-emit action: a set()/next() between two
        // reads changes what the second one must see.
        let j = i;
        while (j + 1 < queue.length && queue[j + 1].verb === "emit") j++;
        await this._emitRun(queue.slice(i, j + 1));
        i = j;
      } else if (a.verb === "flush") {
        await this._emitSystemAsync("output.flush", { tick: this.tick });
      } else if (a.verb === "next") {
        // Prefer the awaitable app hook so the recompile commits IN ORDER,
        // before later drain actions (e.g. a following set()) and before the
        // run continues — otherwise the field keeps running the old config.
        if (typeof u.onInputNext === "function") {
          await u.onInputNext(a.key ?? null);
        } else {
          this._emitSystem("input.next", { key: a.key ?? null, tick: this.tick });
        }
      } else if (a.verb === "halt") {
        // Stops the clock; the offline loop breaks on the next iteration.
        this.halt("dsl");
      } else if (a.verb === "end") {
        await this._emitSystemAsync("output.end", { tick: this.tick });
        ended = true;
        break; // end() is terminal; later actions must not start another run.
      } else if (FIELD_VERBS.has(a.verb)) {
        // Field commands, in source order. Pass NO encoder so each self-manages
        // its own command buffer (the tick encoder is already submitted). A
        // set() here runs AFTER any preceding emit() in the same trigger, so the
        // read captured the pre-reset (evolved) state.
        this._fieldAction(a);
      } else {
        this._warnUnknownVerb(a.verb);
      }
    }

    return ended;
  }

  /**
   * Deliver a run of consecutive emit() actions. Keyed → the binding's onData
   * (with coords a single cell, without the whole field); keyless → a
   * "output.text" event, which needs no registered channel, so it works in an
   * embedded player where capsules carry no channel bindings.
   */
  async _emitRun(actions) {
    const u = this.utomata;
    const entries = actions.map((a) => ({
      key: a.channel ?? null,
      source: a.field,
      coords: a.coords ?? null,
      component: a.component ?? null,
    }));

    if (typeof u.emitBatch === "function") {
      await u.emitBatch(entries);
      return;
    }

    // Hosts without the batch path: one round trip per read, same order.
    for (const e of entries) {
      if (e.key == null) {
        if (typeof u.emitText === "function") await u.emitText(e.source, e.coords, e.component);
      } else if (typeof u.emit === "function") {
        const opts = e.coords
          ? { x: e.coords.x, y: e.coords.y, z: e.coords.z, normalized: true }
          : { fullField: true };
        if (opts.y === undefined) delete opts.y;
        if (opts.z === undefined) delete opts.z;
        if (e.component) opts.component = e.component;
        await u.emit(e.key, e.source, opts);
      }
    }
  }

  /**
   * Warn once per verb about a trigger action the scheduler cannot dispatch.
   * Reaching this means the action passed the compiler's whitelist (sourced
   * from UTO.triggers.actions) but no arm exists here — a lexicon/Scheduler
   * mismatch, not a user error. Surfaced rather than dropped silently.
   */
  _warnUnknownVerb(verb) {
    const key = String(verb ?? "?");
    if (this._warnedUnknownVerbs.has(key)) return;
    this._warnedUnknownVerbs.add(key);

    console.warn(
      `[Scheduler] Trigger action "${key}" is declared in the lexicon but has no dispatch arm; ignored. ` +
      `This is a library bug — the verb needs wiring in Scheduler.executeTriggerAction/_drainActions.`
    );
  }

  normalizeFieldRef(ref) {
    if (typeof ref !== "string") return null;
    return ref.startsWith("#") ? ref.slice(1) : ref;
  }

  getFieldByTriggerRef(ref) {
    const name = this.normalizeFieldRef(ref);
    if (!name) return null;
    return this.utomata.getField(name);
  }

  // =========================================================
  // Offline
  // =========================================================

  async runOffline({
    ticks,
    captureEvery = 1,
    onCapture = null,
    awaitEvery = 1,
    timeoutMs = 0,
  } = {}) {
    if (this.simHz !== 0) {
      throw new Error(
        `[Scheduler] runOffline() requires simHz: 0. Current simHz is ${this.simHz}.`
      );
    }

    if (!Number.isInteger(ticks) || ticks < 0) {
      throw new Error(
        `[Scheduler] runOffline({ ticks }) requires a non-negative integer tick count.`
      );
    }

    // timeoutMs: wall-clock safety. >0 ends the run early (returns timedOut)
    // even if `ticks` hasn't completed and no end() fired. 0 = no timeout.
    const _timeoutMs = Number(timeoutMs) > 0 ? Number(timeoutMs) : 0;
    const _startMs = _timeoutMs > 0 ? Date.now() : 0;

    if (!Number.isInteger(captureEvery) || captureEvery < 1) {
      throw new Error(
        `[Scheduler] runOffline({ captureEvery }) requires a positive integer.`
      );
    }

    // awaitEvery: ticks between forced GPU syncs. 1 = sync every tick (the
    // historical behaviour). >1 lets the GPU pipeline run ahead between syncs
    // (faster batch) while still bounding in-flight work. 0 = sync only at the
    // end (and on capture ticks). Capture ticks and the final tick always sync.
    if (!Number.isInteger(awaitEvery) || awaitEvery < 0) {
      throw new Error(
        `[Scheduler] runOffline({ awaitEvery }) requires a non-negative integer.`
      );
    }

    const u = this.utomata;
    const wasRunning = this.running;

    // LOAD GATE (batch). Same reason as getTicksForFrame: starting a batch
    // before the load-time baseline SET has landed would tick the global clock
    // through the fields' kernel warm-up, leaving their `step` behind it for
    // the rest of the run. Awaiting here costs nothing once compiled.
    await u?.whenBaselineReady?.();

    await this.settle();   // a realtime tick may still be waiting for its cells

    // The live streams as they are now, whether or not anything draws, and then
    // held: what a batch reads doesn't depend on how fast it runs.
    u?.pumpLiveStreams?.();

    this.running = true;
    this._offline = true; // enables DSL emit/flush/end enqueue + drain

    // Start a fresh run clean: clear any stale halt left by a prior run's
    // halt()/next() that wasn't matched by a resume(). Mid-run halts still set
    // this during the loop below, so :halt / DSL halt() keep interrupting.
    this._haltRequested = false;

    let captureIndex = 0;

    for (let i = 0; i < ticks; i++) {
      if (u._destroyed) return this._destroyedBatchResult(i, captureIndex);

      // Halt (DSL halt() or supervisory halt()): break and return resumable.
      // The client recompiles / inspects, then resume() + re-invokes runBatch.
      if (this._haltRequested) {
        this._offline = false;
        return {
          ticks: i,
          captures: captureIndex,
          finalTick: this.tick,
          ok: true,
          halted: true,
        };
      }

      // Wall-clock safety: end early if the run has exceeded its timeout.
      // (Pending emit actions are already drained at each enqueuing tick's
      // sync, so nothing is lost by returning here.)
      if (_timeoutMs > 0 && Date.now() - _startMs > _timeoutMs) {
        this._offline = false;
        this.stop();
        return {
          ticks: i,
          captures: captureIndex,
          finalTick: this.tick,
          ok: true,
          timedOut: true,
        };
      }

      const encoder = u.device.createCommandEncoder();

      // 1) Encode exactly one simulation tick.
      this.step(encoder);

      const shouldCapture =
        typeof onCapture === "function" &&
        ((i + 1) % captureEvery === 0);

      // 2) Optional renderer/offscreen capture encode.
      // This still encodes into the SAME command encoder before submit.
      if (
        shouldCapture &&
        u.renderer &&
        typeof u.renderer.encodeOfflineCapture === "function"
      ) {
        await u.renderer.encodeOfflineCapture(encoder, {
          tick: this.tick,
          captureIndex,
        });
      }

      // 3) Future reader/export hook:
      // Triggered read requests should have been queued during this.step().
      // They must encode GPU readback copies BEFORE the encoder is submitted.
      if (
        u.reader &&
        typeof u.reader.encodePending === "function"
      ) {
        await u.reader.encodePending(encoder, {
          tick: this.tick,
          captureIndex,
          mode: "offline",
        });
      }

      // 4) Finish + submit safely.
      const submitted =
        typeof u._submitCommandEncoderSafely === "function"
          ? await u._submitCommandEncoderSafely(encoder, {
            label: `offline tick ${this.tick}`,
            source: "Scheduler.runOffline",
          })
          : (() => {
            const commandBuffer = encoder.finish();
            u.queue.submit([commandBuffer]);
            return true;
          })();

      if (u._destroyed) return this._destroyedBatchResult(i, captureIndex);
      if (!submitted) {
        this.running = wasRunning;
        this._offline = false;

        return {
          ticks: i,
          captures: captureIndex,
          finalTick: this.tick,
          ok: false,
          error: `GPU submission failed during offline tick ${this.tick}`,
        };
      }

      try {
        await this.settle();   // queues the actions of triggers on cells
      } catch (err) {
        this.running = wasRunning;
        this._offline = false;
        return {
          ticks: i + 1,
          captures: captureIndex,
          finalTick: this.tick,
          ok: false,
          error: `Could not read the cells of the triggers on tick ${this.tick}: ${err?.message ?? err}`,
        };
      }
      if (u._destroyed) return this._destroyedBatchResult(i + 1, captureIndex);

      // 5) Sync to the GPU only when needed: on a capture tick, on the
      // awaitEvery boundary (bounds in-flight work), or on the final tick.
      // Skipping the per-tick wait lets the GPU pipeline run ahead — the
      // whole point of fast batch. Readbacks/captures still get a valid sync.
      const isLastTick = i === ticks - 1;
      const periodicSync = awaitEvery > 0 && (i + 1) % awaitEvery === 0;
      const hasPendingActions = this._pendingDrainActions.length > 0;
      // set, run, stop and step only queue more GPU work: nothing to wait for.
      const needsSync = this._pendingDrainActions.some(({ verb }) => !FIELD_VERBS.has(verb));

      if (hasPendingActions && !needsSync && !shouldCapture && !periodicSync && !isLastTick) {
        await this._drainActions();
      } else if (shouldCapture || periodicSync || isLastTick || hasPendingActions) {
        await u.device.queue.onSubmittedWorkDone();

        // Safe point after submitted work has completed.
        u._collectRetiredFields?.();

        // Flush reader/export readbacks after GPU completion.
        if (
          u.reader &&
          typeof u.reader.flush === "function"
        ) {
          await u.reader.flush({
            tick: this.tick,
            captureIndex,
            mode: "offline",
          });
        }

        // Drain DSL emit/flush/end actions on settled GPU state. end() halts.
        const ended = await this._drainActions();
        if (ended) {
          this._offline = false;
          this.stop(); // halt the scheduler completely
          return {
            ticks: i + 1,
            captures: captureIndex,
            finalTick: this.tick,
            ok: true,
            ended: true,
          };
        }
      }

      // 6) Optional renderer/offline capture read.
      if (shouldCapture) {
        let payload = {};

        if (
          u.renderer &&
          typeof u.renderer.readOfflineCapture === "function"
        ) {
          payload =
            (await u.renderer.readOfflineCapture({
              tick: this.tick,
              captureIndex,
            })) ?? {};
        }

        await onCapture({
          tick: this.tick,
          index: captureIndex,
          ...payload,
        });

        captureIndex++;
      }
    }

    this.running = wasRunning;
    this._offline = false;

    return {
      ticks,
      captures: captureIndex,
      finalTick: this.tick,
      ok: true,
    };
  }

  /**
   * Pure-simulation headless batch: advance `ticks` simulation steps as fast as
   * possible with no rendering or capture. Temporarily forces offline mode
   * (simHz 0) and restores the previous rate afterwards. Syncs to the GPU only
   * every `awaitEvery` ticks (and at the end), so the pipeline runs ahead.
   *
   * @param {object} opts
   * @param {number} opts.ticks       number of simulation ticks to run. Acts as
   *                                  a safety cap for source-driven runs that
   *                                  stop earlier via end().
   * @param {number} [opts.awaitEvery=256] ticks between GPU syncs (bounds in-flight work)
   * @param {number} [opts.timeoutMs=0] wall-clock safety; 0 = no timeout
   * @returns {Promise<{ticks:number, captures:number, finalTick:number, ok:boolean, ended?:boolean, timedOut?:boolean, error?:string}>}
   */
  /** Enable/disable offline batch running (runBatch). Realtime is unaffected. */
  setBatchEnabled(enabled) {
    this._batchEnabled = !!enabled;
    if (this._batchEnabled) this._batchWarned = false;
    return this._batchEnabled;
  }

  /** Whether offline batch running is enabled (default true). */
  getBatchEnabled() {
    return this._batchEnabled;
  }

  async runBatch({ ticks, awaitEvery = 256, timeoutMs = 0 } = {}) {
    if (!this._batchEnabled) {
      if (!this._batchWarned) {
        this._batchWarned = true;
        console.warn("[Utomata] Batch running (runBatch) is disabled in this scene.");
      }
      return { ticks: 0, finalTick: this.tick, ok: false, disabled: true };
    }

    const firstTick = this.tick;
    const ran = () => Math.max(0, this.tick - firstTick);
    const prevSimHz = this.simHz;
    this.simHz = 0; // direct set (no rateChanged event) — restored in finally

    try {
      return await this.runOffline({ ticks, awaitEvery, timeoutMs });
    } catch (err) {
      // destroy() mid-batch takes the device away between two awaits.
      if (!this.utomata?._destroyed) throw err;
      return this._destroyedBatchResult(ran());
    } finally {
      this.simHz = prevSimHz;
    }
  }


  _destroyedBatchResult(ticks, captures = 0) {
    this.running = false;
    this._offline = false;
    return {
      ticks,
      captures,
      finalTick: this.tick,
      ok: false,
      destroyed: true,
      error: "destroy() was called during the batch",
    };
  }

  async _emitSystemAsync(eventName, payload = {}, ctx = {}) {
    const u = this.utomata;
    const emit = u?._emitSystemEventAsync ?? u?._emitSystemEvent;
    return await emit?.call(u, eventName, payload, { source: "Scheduler", ...ctx });
  }

  _emitSystem(eventName, payload = {}, ctx = {}) {
    this.utomata?._emitSystemEvent?.(eventName, payload, {
      source: "Scheduler",
      ...ctx,
    });
  }

  getReport() {
    return {
      running: this.running,
      tick: this.tick,
      simHz: this.simHz,
      maxTicksPerFrame: this.maxTicksPerFrame,
      offlineTimeStep: this.offlineTimeStep,
      fieldOrderNames: [...this.fieldOrderNames],
      triggers: {
        enabled: Object.fromEntries(this.triggerEnabled),
        active: Object.fromEntries(this.triggerActive),
      },
    };
  }


}