/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Utomata.js
// ============================================================================
// The Utomata facade — the public API of the library.
//
// This is the ONLY surface app code should touch. Everything callable from
// outside the library is a method or property on this class. The actual
// engine — registries, scheduler, renderer, device — is held by an internal
// UtomataOrchestrator instance (`this._core`) and is not part of the public
// contract; reaching `utomata._core` directly from app code is unsupported
// and may break without notice.
//
// Design intent:
//
//   - Two parallel, independent control planes:
//       * Simulation (sim ticks). Methods: play, pause, toggle, stepOnce,
//         tick, setRate, reset, getRuntimeState.
//       * Rendering (frame loop). Methods: enableLoop, enableRendering, setRenderSettings,
//         setActiveCamera, setCanvasViewport.
//     A paused simulation can still be rendered for inspection; a running
//     simulation can run with rendering disabled (batch mode).
//
//   - Registries (fields, formations, viewports, triggers, uniforms) are
//     manipulated through verbs (compile to bulk-update from DSL; setX/getX
//     for direct CRUD).
//
//   - Three event channels exposed via on*Event(): system (structural,
//     compile, diagnostics), renderer (camera/viewport), frame (per-frame
//     ticks/renders/fps).
//
//   - Public diagnostic surfaces (`reader`, `profiler`) are exposed as
//     properties because they have their own rich APIs that hosts use
//     directly. Everything else is methods.
//
// File header convention: this file is the public-contract source of truth.
// When something is added, removed, or renamed here, downstream consumers
// (app, tooling, docs) need to be updated. Internal-only changes belong in
// UtomataOrchestrator.js or below it.
// ============================================================================

import { UtomataOrchestrator, requestUtomataDevice } from "./UtomataOrchestrator.js";
import { getSyntaxFeed } from "../lang/feeder.js";
import { DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";

export class Utomata {

  /**
   * Canonical, read-only description of the Utomata DSL surface — a flat list of
   * uniform symbol records ({ internal, dsl, category, note, tags, meta }) plus
   * construct defaults. Derived entirely from the lexicon; safe to JSON-stringify.
   * For syntax highlighting, docs/ref generation, and error tooling.
   *
   * Callable without an instance: `Utomata.syntaxFeed()`. From a console with an
   * instance handy: `utomata.syntaxFeed()` or `utomata.constructor.syntaxFeed()`.
   * @returns {{ symbols: object[], defaults: object }}
   */
  static syntaxFeed() {
    return getSyntaxFeed();
  }

  /** Instance accessor for {@link Utomata.syntaxFeed}. */
  syntaxFeed() {
    return getSyntaxFeed();
  }

  /**
   * Request a GPUDevice set up the way utomata wants it (the adapter's full
   * texture/buffer limits; timestamp-query and float32-filterable when
   * offered). Use it when several instances — or utomata and another WebGPU
   * library such as three.js — should share one device:
   *
   *   const device = await Utomata.requestDevice();
   *   const a = new Utomata({ canvas: canvasA, device });
   *   const b = new Utomata({ canvas: canvasB, device });
   *
   * The caller owns the returned device; instances only borrow it.
   * @param {{ adapter?: GPUAdapter, powerPreference?: GPUPowerPreference }} [options]
   * @returns {Promise<GPUDevice>}
   */
  static requestDevice(options) {
    return requestUtomataDevice(options);
  }

  /**
   * Construct an instance. Pass a canvas, or an options object:
   *
   *   new Utomata(canvas)               draws into the canvas; creates its own device
   *   new Utomata({ canvas, device })   draws into the canvas; borrows the device
   *   new Utomata({ device })           no canvas; borrows the device (guest in three.js etc.)
   *   new Utomata({})                   no canvas; creates its own device (batch, tiles)
   *
   * A borrowed device is never destroyed or reconfigured by utomata.
   *
   * @param {HTMLCanvasElement | OffscreenCanvas | {
   *   canvas?: HTMLCanvasElement | OffscreenCanvas,
   *   device?: GPUDevice,
   *   clock?: "auto" | "manual",   // default "auto" with a canvas, "manual" without
   *   render?: boolean,            // draw formations; default true with a canvas
   *   overlay?: boolean,           // the viewports' grids; default true
   *   gizmo?: boolean,             // axes in the corner of the canvas; default false
   *   controls?: boolean,          // mouse/keyboard camera; default true
   * }} [input]
   */
  constructor(input) {
    /** @private internal orchestrator instance — do not access from app code. */
    this._core = new UtomataOrchestrator(input);
  }

  // ===========================================================================
  // Lifecycle
  // ===========================================================================

  /**
   * Initialize the GPU device, canvas context, default viewport, reader, and
   * renderer. Must be awaited before any other call.
   *
   * @returns {Promise<object>} runtime info describing what was set up.
   */
  async init() {
    return this._core.init();
  }

  /**
   * Start both the simulation and the render loop. Convenience for the common
   * "just go" startup. Use play() and enableRendering() separately if you
   * want sim-only or render-only behavior.
   *
   * @returns {Utomata} this (for chaining).
   */
  start() {
    this._core.start();
    return this;
  }

  /**
   * Stop the simulation (all fields and the scheduler). Does not tear down the
   * renderer or the device.
   *
   * @returns {boolean} true if a stop was issued.
   */
  stop() {
    return this._core.stop();
  }

  /**
   * Stop the clock and the render loop. Keeps every GPU resource, so the
   * instance can be started again. To release everything, use destroy().
   */
  kill() {
    return this._core.kill();
  }

  /**
   * Release everything this instance owns — fields, formations, viewports,
   * streams, input listeners, its canvas context and, if it created it, its
   * device. A borrowed device is left alone. Safe to call more than once; the
   * instance cannot be used afterwards.
   *
   * Returns a promise that resolves once the GPU memory is actually released
   * (textures are freed after work already in flight completes). Awaiting it
   * is optional — only needed when you measure, or create and destroy many
   * instances in a tight loop.
   * @returns {Promise<void>}
   */
  destroy() {
    return this._core.destroy();
  }

  /** True once destroy() has been called. */
  get destroyed() { return this._core.destroyed; }

  /** The GPUDevice this instance runs on (its own, or the one it was given). */
  get device() { return this._core.device; }

  /**
   * Advance the simulation to `timeMs`: run every step due by then (at the
   * rate set with setRate), draw this instance's canvas if it has one, and
   * submit. With clock: "manual", call this from your own animation loop,
   * before drawing anything that reads utomata's fields. Utomata's own loop
   * calls the same routine. Returns the number of steps run.
   * @param {number} [timeMs] defaults to performance.now()
   * @returns {number}
   */
  tick(timeMs) {
    return this._core.tick(timeMs);
  }

  /**
   * The GPU texture currently holding a field's state, for another library on
   * the SAME device to sample with no copy:
   * `{ texture, view, format, width, height, step, epoch, alternates }`.
   * A field that reads itself (#) keeps two textures and swaps them every
   * step (`alternates: true`), so ask again every frame — don't keep it.
   * @param {string} name field name, with or without '#'
   * @returns {object|null}
   */
  getFieldTexture(name) {
    return this._core.getFieldTexture(name);
  }

  /**
   * Show or hide the grids of all viewports. Each keeps its grid type. The
   * default viewport starts with one ("xy"), the program's own with "none";
   * set it with getViewport(name).setGridType("xz").
   * @param {boolean} on
   * @returns {boolean} the new state
   */
  setOverlay(on) {
    return this._core.setOverlay(on);
  }

  /**
   * Show or hide the axes in the corner of the canvas. Off by default.
   * @param {boolean} on
   * @returns {boolean} the new state
   */
  setGizmo(on) {
    return this._core.renderer?.setGizmo?.(Boolean(on)) ?? false;
  }

  /** Whether the corner axes are shown. */
  getGizmo() {
    return this._core.renderer?.getGizmo?.() ?? false;
  }

  /** Canvas this Utomata is bound to. */
  get canvas() { return this._core.canvas; }

  // ===========================================================================
  // Compilation
  // ===========================================================================

  /**
   * Compile a DSL source string and apply the resulting diff to the live
   * registries. Existing simulation continuity is preserved by default;
   * pass `{ set: true }` to also re-run each touched field's SET kernel
   * (project load/import path).
   *
   * @param {string} sourceText - DSL source. Empty string clears user-declared assets.
   * @param {{ reason?: string, set?: boolean }} [options]
   * @returns {object} the state of the program, see getProgramState()
   * @emits program.state
   * @emits field.created / field.updated / field.removed (per touched field)
   */
  compile(sourceText, options = {}) {
    return this._core.compile(sourceText, options);
  }

  /**
   * How every block of the program is doing now: what version of it runs, and
   * what there is to know about it. Plain data, see "The state of the program"
   * in docs/API.md. Also what compile() and whenCompiled() return, and the
   * payload of the `program.state` event.
   * @returns {{ version: number, settled: boolean, blocks: object[], removed: string[], messages: object[] }}
   */
  getProgramState() {
    return this._core.programState.read();
  }

  /**
   * Recompile the entire program from scratch — the live equivalent of
   * select-all → delete → paste the whole source back. Tears the runtime down
   * to the system defaults and rebuilds every block fresh (re-seeding fields and
   * resetting the global clock), so nothing stale carries over. Use this for a
   * "hard recompile" button; for incremental, continuity-preserving updates use
   * compile().
   *
   * @param {string} [source] source override; defaults to the last source
   *        passed to compile().
   * @returns {object} the state of the program, as compile() does
   */
  globalRecompile(source) {
    return this._core.globalRecompile(
      typeof source === "string" ? { source } : {}
    );
  }

  // ===========================================================================
  // Simulation control (sim-only — independent of the render loop)
  // ===========================================================================

  /** Start ticking the simulation. */
  play() {
    return this._core.scheduler?.run?.();
  }

  /** Pause the simulation (renderer keeps running). */
  pause() {
    return this._core.scheduler?.stop?.();
  }

  /**
   * Halt the simulation clock until resume(). Stops batch runs (they return
   * { halted:true }) and idles realtime stepping. Used by DSL halt() and as a
   * supervisory failsafe; works regardless of mode.
   * @param {string} [reason]
   */
  halt(reason = "halt") {
    return this._core.scheduler?.halt?.(reason);
  }

  /**
   * Clear a halt and restart the clock. In realtime, stepping resumes; in batch,
   * re-invoke runBatch() to continue. Ensure any recompile has committed first.
   * @param {string} [reason]
   */
  resume(reason = "resume") {
    return this._core.scheduler?.resume?.(reason);
  }

  /** Toggle play/pause; returns the new playing state. */
  toggle() {
    const s = this._core.scheduler;
    if (!s) return false;
    if (s.running) s.stop(); else s.run();
    return !!s.running;
  }

  /**
   * Re-run the SET kernel of every field, resetting state to initial.
   * Does not stop the scheduler.
   */
  reset() {
    return this._core.scheduler?.set?.();
  }

  /**
   * Encode and submit one simulation tick worth of work, then return. Useful
   * for batch tools and manual frame-by-frame stepping. Awaits GPU completion
   * if the reader is present.
   *
   * @returns {Promise<boolean>} true if the step was submitted successfully.
   */
  async stepOnce() {
    return this._core.step();
  }

  /**
   * Run a pure-simulation headless batch: advance `ticks` simulation steps as
   * fast as possible with no rendering or capture. Temporarily forces offline
   * mode and restores the current rate afterwards. Intended for batch/offline
   * work where rendering is disabled. Awaits completion.
   *
   * @param {object} opts
   * @param {number} opts.ticks            number of simulation ticks to run
   * @param {number} [opts.awaitEvery=256] ticks between GPU syncs
   * @returns {Promise<{ticks:number, finalTick:number, ok:boolean}>}
   */
  async runBatch(opts = {}) {
    return this._core.scheduler?.runBatch?.(opts);
  }

  /**
   * Set the simulation rate in Hz (ticks per second).
   * @param {number} hz
   */
  setRate(hz) {
    return this._core.scheduler?.setRate?.(Number(hz));
  }

  /**
   * Snapshot of the current simulation state. Intended for UI display.
   *
   * @returns {{ playing: boolean, step: number, hz: number, maxTicksPerFrame: number, offlineTimeStep: number }}
   */
  getRuntimeState() {
    const s = this._core.scheduler;
    return {
      playing: !!s?.running,
      step: s?.tick ?? 0,
      hz: s?.simHz ?? 0,
      maxTicksPerFrame: s?.maxTicksPerFrame ?? 0,
      offlineTimeStep: s?.offlineTimeStep ?? 0,
    };
  }

  // ===========================================================================
  // Rendering control (independent of simulation)
  // ===========================================================================

  /**
   * Toggle or set the master render-loop switch. Pass true/false to set
   * explicitly, or omit to toggle.
   *
   * @param {boolean} [flag]
   */
  enableRendering(flag) {
    return this._core.setRendering(flag ?? null);
  }

  /** Whether the master render switch is on. */
  isRenderingEnabled() {
    return this._core.getRendering();
  }

  /**
   * Hold (false) or resume (true) the engine's own loop, for a page whose canvas
   * is out of sight: no steps and no pictures by itself, and no GPU work. It
   * still counts as playing, and goes on from the same step. stepOnce(),
   * runBatch() and reads work meanwhile. With clock: "manual" there is no loop
   * to hold.
   *
   * @param {boolean} [flag=true]
   * @returns {boolean} the new state
   */
  enableLoop(flag = true) {
    return this._core.enableLoop(flag);
  }

  /** Whether the engine's own loop may run; see enableLoop(). */
  isLoopEnabled() {
    return this._core.isLoopEnabled();
  }

  /**
   * Update global render settings (background, lights, etc.). Merges with any
   * previously-set settings. Applied immediately if the renderer exists, or
   * stored and applied at renderer construction.
   *
   * @param {object} opts
   */
  setRenderSettings(opts) {
    return this._core.setRenderSettings(opts);
  }

  /**
   * Set the type of the camera controls, which move the control viewport.
   *
   * @param {"ORBIT"|"FLY"|"PAN"|string} type
   */
  setActiveCamera(type) {
    return this._core.renderer?.setController?.(String(type).toUpperCase());
  }

  /**
   * Enable or disable the camera/viewport controller's input (pointer drag,
   * wheel, double-click, and fly keys) on the active canvas. Rendering is
   * unaffected — the scene keeps animating, the user just can't drive the
   * camera. The state persists across camera/viewport changes. Embedders who
   * want their own controls can disable this and drive the camera via
   * setViewport()/the viewport API.
   *
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setCameraControlsEnabled(enabled) {
    return this._core.renderer?.setControlsEnabled?.(!!enabled) ?? false;
  }

  /** Whether camera/viewport input is currently enabled (default true). */
  getCameraControlsEnabled() {
    return this._core.renderer?.getControlsEnabled?.() ?? true;
  }

  /**
   * Recompute camera state from the active viewport's current position/target.
   * Use after programmatically moving the viewport.
   */
  syncActiveCameraFromViewport() {
    return this._core.renderer?.activeController?.syncFromViewport?.();
  }

  /**
   * Show a viewport on the canvas and link the camera controls to it. null, or
   * a name that does not exist, shows the default viewport.
   *
   * @param {string|null} name with or without '^'
   * @returns {string|undefined} the viewport now on the canvas
   */
  setCanvasViewport(name, opts) {
    return this._core.renderer?.setCanvasViewport?.(name, opts);
  }

  /** Name of the viewport currently driving the canvas. */
  getCanvasViewport() {
    return this._core.getCanvasViewport();
  }

  /**
   * Let the camera controls move another viewport than the one on the canvas,
   * for instance the scene behind a post-processed picture. null links them to
   * the canvas again, and so does setCanvasViewport() or deleting the viewport.
   * A name that does not exist changes nothing.
   *
   * @param {string|null} name with or without '^'
   * @returns {string|null} the viewport the controls now move
   */
  setControlViewport(name) {
    return this._core.renderer?.setControlViewport?.(name) ?? null;
  }

  /** Name of the viewport the camera controls move: the canvas's, unless split. */
  getControlViewport() {
    return this._core.getControlViewport();
  }

  /** The active canvas viewport instance, or null. */
  getActiveCanvasViewport() {
    return this._core.getActiveCanvasViewport();
  }

  /**
   * Enable/disable formation name labels on the active canvas viewport.
   *
   * @param {boolean} enabled
   */
  setFormationLabelsEnabled(enabled) {
    const vp = this.getActiveCanvasViewport();
    vp?.setFormationLabelsEnabled?.(enabled, { emit: true });
    return vp?.getFormationLabelsEnabled?.() ?? false;
  }

  /** Whether formation name labels are enabled on the active canvas viewport. */
  getFormationLabelsEnabled() {
    const vp = this.getActiveCanvasViewport();
    return vp?.getFormationLabelsEnabled?.() ?? false;
  }

  /**
   * Read the state of the camera the controls move. Apps use this when saving
   * project view state; `viewport` tells whose camera it is, which is not the
   * canvas's while the two are split.
   *
   * @returns {{ viewport: string|null, position: number[], target: number[], mode: string } | null}
   */
  getActiveCameraState() {
    const vp = this._core.getViewport(this._core.getControlViewport() ?? "") ?? null;
    const controller = this._core.renderer?.getActiveController?.() ?? null;
    if (!vp && !controller) return null;

    // The viewport's pose, not the controller's: code can move the camera too.
    const pose = vp?.getCameraPose?.();
    return {
      viewport: vp?.name ?? null,
      position: pose?.eye ?? controller?.eye ?? [0, 0, 3],
      target: pose?.target ?? controller?.target ?? [0, 0, 0],
      mode: controller?.mode ?? controller?.type ?? vp?.getCameraMode?.() ?? "ORBIT",
    };
  }

  // ===========================================================================
  // Fields (registry)
  // ===========================================================================

  /** Create or update a field by name. Mostly called by compile(). */
  setField(name, def) { return this._core.setField(name, def); }

  /** Get a field by name (or null). */
  getField(name) { return this._core.getField(name); }

  /** All fields, as Field instances. */
  listFields(opts) { return this._core.listFields(opts); }

  /** Field names (excluding system internals where applicable). */
  listFieldNames(opts) { return this._core.listFieldNames(opts); }

  /** Delete a field by name. Returns true if it existed. */
  deleteField(name) { return this._core.deleteField(name); }

  // ===========================================================================
  // Input streams (registry) — images / webcam / OSC, sampled like read-only
  // fields. CRUD mirrors fields; setStreamData feeds data (the input dual of
  // output).
  // ===========================================================================

  /** Create or replace an input stream. opts: { kind, format, size }. */
  setStream(name, opts) { return this._core.setStream(name, opts); }

  /** Get a stream (DataStream) by name, or null. */
  getStream(name) { return this._core.getStream(name); }

  /** All streams, as DataStream instances. */
  listStreams() { return this._core.listStreams(); }

  /** Registered stream names (map keys) — for the precompile / compiler. */
  getStreamNames() { return this._core.getStreamNames(); }

  /** Whether a stream of this name is registered. */
  hasStream(name) { return this._core.hasStream(name); }

  /** Reconfigure an existing stream (creates it if absent). */
  updateStream(name, opts) { return this._core.updateStream(name, opts); }

  /** Delete a stream by name. Returns true if it existed. */
  deleteStream(name) { return this._core.deleteStream(name); }

  /**
   * Feed data into a stream: an image or video source, a Float32Array (a row of
   * cells), or a saved field: the bytes of a BIN file, one frame of
   * decodeFields(), or the `value` of a JSONL output. `<name>` then reads as that field did.
   */
  setStreamData(name, source, opts) { return this._core.setStreamData(name, source, opts); }

  /** Convenience: fetch + decode an image URL/path into an IMAGE stream (async). */
  loadStreamImage(name, url, opts) { return this._core.loadStreamImage(name, url, opts); }

  /**
   * Keep a stream live from a <video>, canvas or OffscreenCanvas: the engine
   * uploads each new frame from its own loop (no loop of yours needed). null
   * detaches. Creates the stream if absent. Returns the DataStream or null.
   */
  setStreamSource(name, source, opts) { return this._core.setStreamSource(name, source, opts); }

  /**
   * Turn on the camera, read as `<webcam>`. Asks the viewer for permission.
   * opts: { deviceId, width, height, facingMode }. Resolves to { width, height,
   * deviceId, video }; rejects with the browser's error (e.g. NotAllowedError).
   * Needs https:// or localhost. Before or after compiling.
   */
  openWebcam(opts) { return this._core.openInput("webcam", opts); }

  /** Turn the camera off; `<webcam>` then reads 0. Returns true if it was on. */
  closeWebcam() { return this._core.closeInput("webcam"); }

  /**
   * Turn on the microphone, read as `<mic>`: a row of cells with x how strong
   * each frequency is (0 to 1), y the waveform (-1 to 1) and z how loud it is
   * as a whole. Asks for permission. opts: { deviceId }. Resolves to { cells,
   * sampleRate, deviceId }. Silent until the page was clicked once.
   */
  openMic(opts) { return this._core.openInput("mic", opts); }

  /** Turn the microphone off; `<mic>` then reads 0. Returns true if it was on. */
  closeMic() { return this._core.closeInput("mic"); }

  /** The streams the running program reads, such as ["webcam"]. */
  getUsedStreams() { return this._core.getUsedStreams(); }

  // ===========================================================================
  // Formations (registry)
  // ===========================================================================

  /** Create or update a formation by name. */
  setFormation(name, spec) { return this._core.setFormation(name, spec); }

  /** Get a formation by name (or null). */
  getFormation(name) { return this._core.getFormation(name); }

  /** All formations, as Formation instances. */
  listFormations() { return this._core.listFormations(); }

  /** Formation names. */
  listFormationNames() { return this._core.listFormationNames(); }

  /** Delete a formation by name. */
  deleteFormation(name) { return this._core.deleteFormation(name); }

  // ===========================================================================
  // Viewports (registry)
  // ===========================================================================

  /** Create or update a viewport by name. */
  setViewport(name, spec) { return this._core.setViewport(name, spec); }

  /** Get a viewport by name (or null). */
  getViewport(name = DEFAULT_VIEWPORT_NAME) { return this._core.getViewport(name); }

  /** Create if missing, then optionally apply props. */
  ensureViewport(name, props = null) { return this._core.ensureViewport(name, props); }

  /** All viewports, as VUport instances. */
  listViewports(opts) { return this._core.listViewports(opts); }

  /** Viewport names. */
  listViewportNames(opts) { return this._core.listViewportNames(opts); }

  /** Delete a viewport by name. */
  deleteViewport(name) { return this._core.deleteViewport(name); }

  // ===========================================================================
  // Triggers (registry)
  // ===========================================================================

  /** Create or update a trigger by name. */
  setTrigger(name, spec) { return this._core.setTrigger(name, spec); }

  /** Get a trigger definition by name. */
  getTrigger(name) { return this._core.getTrigger(name); }

  /** All triggers, as `{ name, def, enabled }` records. */
  listTriggers() { return this._core.listTriggers(); }

  /** Trigger names. */
  listTriggerNames() { return this._core.listTriggerNames(); }

  /** Delete a trigger by name. */
  deleteTrigger(name) { return this._core.deleteTrigger(name); }

  /** Enable a previously-disabled trigger. */
  enableTrigger(name) { return this._core.enableTrigger(name); }

  /** Disable a trigger without removing it. */
  disableTrigger(name) { return this._core.disableTrigger(name); }

  // ===========================================================================
  // Uniforms (registry)
  // ===========================================================================

  /**
   * Set a global uniform value. Value is normalized to vec3 (missing
   * components clone the last provided channel).
   *
   * @param {string} name
   * @param {number[]|number} value - vec3-like; scalar values become [n,n,n].
   */
  setUniform(name, value) { return this._core.setUniform(name, value); }

  /** True if a uniform has been explicitly set. */
  hasUniform(name) { return this._core.hasUniform(name); }

  /** Full uniform record `{ name, value, version }`, or null if absent. */
  getUniformRecord(name) { return this._core.getUniformRecord(name); }

  /** Get a uniform value (or [0,0,0] if absent). */
  getUniform(name) { return this._core.getUniform(name); }

  /** CPU-side vec3 spelling for a uniform value. Alias of getUniform(). */
  getUniformVec3(name) { return this._core.getUniformVec3(name); }

  /** Shader-friendly vec4 spelling for uniform-buffer packing. */
  getUniformVec4(name) { return this._core.getUniformVec4(name); }

  /** All uniforms as `[{ name, value, version }]`. */
  listUniforms() { return this._core.listUniforms(); }

  /** Uniform names. */
  listUniformNames() { return this._core.listUniformNames(); }

  /** Shader binding metadata for one uniform, or null if absent. */
  getUniformBinding(name) { return this._core.getUniformBinding(name); }

  /** Shader binding metadata for several uniform names. */
  getUniformBindings(names = []) { return this._core.getUniformBindings(names); }

  /** Fixed shader-parameter slot capacity. */
  getUniformCapacity() { return this._core.getUniformCapacity(); }

  /** Delete a uniform by name. */
  deleteUniform(name) { return this._core.deleteUniform(name); }

  // ---- Output channels (bindings) --------------------------------------

  /**
   * Register (or update) a named output channel that DSL `emit(#field, key)`
   * targets. The lib owns readback + encoding; the client owns the bytes via
   * the `onData` callback (so the same API serves an app, a CLI, or a page).
   *
   * @param {string} key  channel name used in emit(#field, key)
   * @param {object} options
   * @param {"PNG"|"BIN"|"JSONL"|"TXT"} [options.format="PNG"] encode format
   * @param {(payload:object)=>void|Promise<void>} [options.onData] data sink
   * @param {object} [options.*] passed to the encoder (mapping/min/max/sample…)
   * @returns {Utomata}
   */
  setOutput(key, options = {}) { this._core.setOutput(key, options); return this; }

  /** Get an output record by key (or null). */
  getOutput(key) { return this._core.getOutput(key); }

  /** All outputs as `[{ key, format, hasSink, version }]`. */
  listOutputs() { return this._core.listOutputs(); }

  /** Delete an output by key. */
  deleteOutput(key) { return this._core.deleteOutput(key); }

  /**
   * Execute an output now: read `source`, encode per the channel format,
   * and deliver to its onData sink. Mainly invoked by DSL emit() firing; exposed
   * for clients/tests to drive output directly.
   *
   * @param {string} key     channel name
   * @param {string} source  field ref, e.g. "#A"
   * @param {object} [runtimeOpts] overrides (e.g. sample coords x/y/z)
   * @returns {Promise<object|object[]|null>} the encoded payload; for a whole
   *   read of a 3D field, an array of payloads, one per plane (numbered by z)
   */
  emit(key, source, runtimeOpts = {}) { return this._core.emit(key, source, runtimeOpts); }

  /**
   * Keyless diagnostic read: read `source` as text and emit it as an `output.text`
   * system event. Backs DSL `emit(#A[0,0])` (no output key), which needs no
   * registered channel — the only form usable in an embedded player.
   * Emits the event only; subscribe via onSystemEvent("output.text", cb) to
   * display it.
   *
   * @param {string} source  field ref, e.g. "#A"
   * @param {{x:number,y?:number,z?:number}|null} [coords] cell to sample; omit for a summary line
   * @returns {Promise<object|null>} { text, field, coords, value, step, globalStep }
   */
  emitText(source, coords = null, component = null) { return this._core.emitText(source, coords, component); }

  /**
   * Several reads in ONE GPU round trip, delivered in order. Each entry is
   * { key, source, coords?, component?, options? }; key null → a keyless
   * output.text read. Every read happens before the first onData runs.
   *
   * @param {Array<object>} entries
   * @returns {Promise<Array<object|object[]|null>>} one result per entry
   */
  emitBatch(entries) { return this._core.emitBatch(entries); }

  /**
   * Resolves when the program last compiled is live: everything is built, and
   * after compile(…, { set: true }) every field holds its first values, so it
   * can be read.
   * @returns {Promise<object>} the state of the program, with what the GPU said
   */
  async whenCompiled() {
    await this._core.whenCompiled();
    while (this._core.isBaselinePending()) await this._core.whenBaselineReady();
    return this.getProgramState();
  }

  /**
   * Register an awaitable handler the scheduler calls when DSL next() fires
   * (so the recompile completes in order, before set()/the next run). Pass null
   * to clear. Set on the orchestrator (where the scheduler reads it).
   */
  setInputNextHandler(fn) { this._core.onInputNext = typeof fn === "function" ? fn : null; return this; }

  /**
   * Set the project seed used as a global salt for randomness (rand(), LATT
   * noise). Accepts a number (42), a hex/number string ("0xc0ffee"), or a
   * label ("lichen-field", FNV-1a hashed). The scalar seed is applied equally
   * to all random channels, so rand(1) remains greyscale. The default seed
   * leaves worlds bit-identical to never calling this. Takes effect on the
   * next tick — no recompile.
   *
   * @param {string|number} seed
   * @returns {Utomata}
   */
  setSeed(seed) { this._core.setSeed(seed); return this; }

  /** Current project seed as a u32 scalar. @returns {number} */
  getSeed() { return this._core.getSeed(); }

  // ===========================================================================
  // Reading fields back
  // ===========================================================================

  /**
   * Read a field texture and emit it in the requested encoding. Pass-through
   * to UtoReader.
   *
   * @param {string|Field} source - field name (with "#" prefix) or instance.
   * @param {"TXT"|"PNG"|"BIN"} [encoding]
   * @param {object} [options]
   */
  read(source, encoding = "TXT", options = {}) {
    return this._core.read(source, encoding, options);
  }

  /**
   * One-shot export thumbnail: render the current canvas viewport (or a named
   * one) into the internal #thumbnail field and return the reader's PNG
   * payload ({ blob, ... }) without downloading. Pass-through to
   * UtomataOrchestrator.captureThumbnail.
   *
   * @param {string|null} [viewportName]
   * @param {object} [options]
   */
  captureThumbnail(viewportName = null, options = {}) {
    return this._core.captureThumbnail(viewportName, options);
  }

  /**
   * Enable or disable output. When disabled, DSL `emit()`, `u.emit()`
   * and `u.read()` become a one-time console warning + no-op. Intended for
   * exported scenes, where readback/file output has no host to land in.
   * Rendering and simulation are unaffected.
   *
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setOutputEnabled(enabled) { return this._core.setOutputEnabled(enabled); }

  /** Whether output is enabled (default true). */
  getOutputEnabled() { return this._core.getOutputEnabled(); }

  /**
   * Enable or disable input streams (image/webcam/OSC). When disabled, stream
   * creation and data feeds warn once + no-op, and DSL `<name>` references
   * sample as zero. Intended for exported scenes, which have no live input
   * sources to wire them.
   *
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setInputEnabled(enabled) { return this._core.setInputEnabled(enabled); }

  /** Whether input streams are enabled (default true). */
  getInputEnabled() { return this._core.getInputEnabled(); }

  /**
   * Enable or disable offline batch running (runBatch). Realtime play/pause/step
   * is unaffected. Batch is a local-dev/CLI feature; exported scenes disable it.
   *
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setBatchEnabled(enabled) { return this._core.scheduler?.setBatchEnabled?.(enabled) ?? false; }

  /** Whether offline batch running is enabled (default true). */
  getBatchEnabled() { return this._core.scheduler?.getBatchEnabled?.() ?? false; }

  /** The UtoReader instance. Exposed so apps can call its full API directly. */
  get reader() { return this._core.reader; }

  // ===========================================================================
  // Profiling
  // ===========================================================================

  /**
   * The UtoProfiler instance. Off by default. Call `utomata.profiler.enable()`
   * to start collecting timings. See docs/API.md.
   */
  get profiler() { return this._core.profiler; }

  // ===========================================================================
  // Blob codec
  // ===========================================================================

  /**
   * Encode the latest VALID sketch (last error-free program + the given
   * settings) into a portable capsule blob string (base64url,
   * suitable for a URL path segment). Returns null if nothing has compiled clean yet. If the live
   * program currently has errors, this returns the last valid program's blob
   * and emits a "blob.staleExport" warning on the system channel.
   *
   * @param {object} [settings] camera/seed/uniforms/etc, folded in opaquely.
   * @returns {Promise<string|null>}
   */
  encodeBlob(settings = {}) { return this._core.blobCodec.encodeBlob(settings); }

  /** As {@link encodeBlob}, but raw capsule bytes (for the PNG LSB carrier). */
  encodeBlobBytes(settings = {}) { return this._core.blobCodec.encodeBlobBytes(settings); }

  /**
   * Decode a capsule blob (string or bytes) → { v, settings, source } with
   * readable source. Orthogonal to compilation — to run a blob, compose:
   * `utomata.decodeBlob(str).then(s => utomata.compile(s.source, { set: true }))`.
   *
   * @param {string|Uint8Array} blob
   * @returns {Promise<{ v: number, settings: object, source: string }>}
   */
  decodeBlob(blob) { return this._core.blobCodec.decodeBlob(blob); }

  /** True once a program has compiled without errors (a blob is available). */
  hasExportableProgram() { return this._core.blobCodec.hasValidProgram(); }

  // ===========================================================================
  // Event channels
  // ===========================================================================

  /**
   * Subscribe to a system event by exact name. Returns an unsubscribe function.
   *
   * Common names: `program.state`, `compile.result`, `field.compile.result`,
   * `field.created`/`updated`/`removed`, `formation.*`, `viewport.*`,
   * `wgsl.diagnostic`, `gpu.diagnostic`, `gpu.uncapturedError`,
   * `system.stats`, `system.report`, `system.changed`,
   * `profile.<category>`, `profile.event`, `profile.summary`.
   *
   * @param {string} eventName
   * @param {(payload, ctx) => void} callback
   * @returns {() => void} unsubscribe
   */
  onSystemEvent(eventName, callback) {
    return this._core.onSystemEvent(eventName, callback);
  }

  /**
   * Subscribe to a renderer event by exact name. Common names: `viewport.position`,
   * `viewport.target`, `viewport.camera`, `viewport.mode`, `viewport.projection`,
   * `viewport.projectionMode`, `viewport.gridType`, `viewport.canvasChanged`,
   * `viewport.controlChanged`.
   *
   * @param {string} eventName
   * @param {(payload, ctx) => void} callback
   * @returns {() => void} unsubscribe
   */
  onRendererEvent(eventName, callback) {
    return this._core.onRendererEvent(eventName, callback);
  }

  /**
   * Subscribe to a frame event by exact name. Common names: `frame.fps`,
   * `frame.ticks`, `frame.render`.
   *
   * @param {string} eventName
   * @param {(payload, ctx) => void} callback
   * @returns {() => void} unsubscribe
   */
  onFrameEvent(eventName, callback) {
    return this._core.onFrameEvent(eventName, callback);
  }

  /** Shortcut for `onFrameEvent("frame.fps", cb)`. */
  onFpsUpdate(callback) {
    return this._core.onFpsUpdate(callback);
  }

  // ===========================================================================
  // Reports
  // ===========================================================================

  /**
   * Counts of fields/formations/viewports/triggers. The single source of
   * truth for app status displays — do NOT count `utomata._core.fields`
   * directly.
   */
  getStats() { return this._core.getStats(); }

  /** Full system report (stats + names + scheduler + renderer state). */
  getSystemReport() { return this._core.getSystemReport(); }

  /** Emit a system.report + system.changed event with the current report. */
  emitSystemReport(reason = "manual") { return this._core.emitSystemReport(reason); }

  /** Scheduler-only report. */
  getSchedulerReport() { return this._core.getSchedulerReport(); }

  /** Renderer-only report. */
  getRendererReport() { return this._core.getRendererReport(); }

  /** Runtime info captured at init time (mode, ownership, format, etc.). */
  getRuntimeInfo() { return this._core.getRuntimeInfo(); }
}
