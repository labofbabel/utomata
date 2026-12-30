/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtomataOrchestrator.js
// ============================================================================
// INTERNAL. The runtime engine behind the Utomata facade.
//
// Owns the GPU device + queue + context, the registries (fields, formations,
// viewports, triggers, uniforms), the Scheduler, the active renderer (VUtomata),
// the UtoReader, the UtoProfiler, and the full event emission machinery.
//
// Built and held by the Utomata facade (`src/core/Utomata.js`). External app
// code MUST NOT import or instantiate this class directly — the facade is the
// public surface and the only stable API. Internal lib classes (Field,
// FieldKernel, FieldRuntime, Formation, Scheduler, VUtomata, UtoReader,
// UtoProfiler) receive an orchestrator instance through their constructors
// and call it "utomata" by convention (the name predates the facade split).
//
// Behavior here is intentionally the original Utomata behavior — this is the
// engine, unchanged. Future refactors that change observable semantics belong
// in the facade unless they require new orchestrator capabilities.
// ============================================================================
//
// INITIALIZATION. One path, two independent choices (see core/initOptions.js):
//   canvas  given → configure it and draw into it;   absent → no surface
//   device  given → BORROWED (never destroyed here); absent → OWNED
// plus a clock: "auto" (own requestAnimationFrame loop) or "manual" (the host
// calls tick(timeMs)). destroy() releases only what this instance owns.
// ============================================================================


import { UtoCompiler } from "../compiler/UtoCompiler.js";
import { Formation } from "./Formation.js";
import { Field } from './Field.js';
import { Scheduler } from './Scheduler.js';
import { DataStream, STREAM_KIND } from './DataStream.js';
import { VUtomata } from '../render/VUtomata.js';
import { VUport } from '../render/VUport.js';

import { UtoReader } from "./UtoReader.js";
// [PROFILER]
import { UtoProfiler, djb2Hex } from "./UtoProfiler.js";
import { UtoBlobCodec } from "./UtoBlobCodec.js";
import { normalizeInitOptions } from "./initOptions.js";
import { outputsByViewport } from "../render/viewportOutputs.js";
import { DEFAULT_FIELD_NAME, DEFAULT_VIEWPORT_NAME, THUMBNAIL_FIELD_NAME } from "../lang/UtoLexicon.js";

const UTO_PARAMETER_CAPACITY = 32;
const UTO_PARAMETER_VEC4_BYTES = 16;
const UTO_PARAMETER_BUFFER_BYTES = UTO_PARAMETER_CAPACITY * UTO_PARAMETER_VEC4_BYTES;

class UtoParameter {
  constructor(name, value = [0, 0, 0], { version = 1, index = -1 } = {}) {
    this.name = UtoParameter.normalizeName(name);
    this.value = UtoParameter.normalizeVec3(value);
    this.version = Math.max(1, Number(version) || 1);
    this.index = Number.isInteger(index) ? index : -1;
  }

  static normalizeName(name) {
    if (typeof name !== "string") {
      throw new Error(`Uniform name must be string, got ${typeof name}`);
    }

    const normalized = name.trim();
    const publicName = normalized.startsWith("$") ? normalized.slice(1) : normalized;
    if (!publicName) {
      throw new Error("Uniform name must be a non-empty string");
    }

    return publicName;
  }

  static normalizeVec3(value) {
    if (typeof value === "number") {
      const n = Number(value);
      return [n, n, n];
    }

    const v = Array.isArray(value) || ArrayBuffer.isView(value)
      ? value
      : [0, 0, 0];

    const x = Number(v[0] ?? 0);
    const y = Number(v[1] ?? v[0] ?? 0);
    const z = Number(v[2] ?? v[1] ?? v[0] ?? 0);

    return [
      x,
      y,
      z,
    ];
  }

  set(value) {
    this.value = UtoParameter.normalizeVec3(value);
    this.version++;
    return this;
  }

  get cpuVec3() {
    return [...this.value];
  }

  get shaderVec4() {
    return [this.value[0], this.value[1], this.value[2], 0];
  }

  toRecord() {
    return {
      name: this.name,
      value: this.cpuVec3,
      version: this.version,
      index: this.index,
    };
  }
}


const DESTROYED_DURING_INIT = "Utomata: destroy() was called before init() finished.";

export class UtomataOrchestrator {
  constructor(input) {
    const options = normalizeInitOptions(input);
    for (const w of options.warnings) console.warn(`[Utomata] ${w}`);

    this.canvas = options.canvas;
    this._options = options;
    this.clock = options.clock;          // "auto" | "manual"

    this.renderEnabled = options.render; // master switch (true with a canvas)

    this.device = null;
    this.ownsDevice = false;
    this.ownsCanvasContext = false;
    this._overlayEnabled = options.overlay;
    this._destroyed = false;
    this._deviceLost = false;
    this._ownLoopId = null;
    this._gpuSampleCounter = 0;
    this._encoderLeases = new Map();   // GPUCommandEncoder -> [release fns]
    this.queue = null;
    this.context = null;
    this.presentationFormat = null;

    // Core registries
    this.fields = new Map();
    this._retiredFields = [];

    // External input streams (images / webcam / OSC) — read-only, fed
    // resources sampled like field deps. A lib-level resource map, separate
    // from the user-declared `fields` map. See DataStream.
    this.streams = new Map();

    this.uniforms = new Map();
    this._uniformNextIndex = 0;
    this._uniformPacking = new Float32Array(UTO_PARAMETER_CAPACITY * 4);
    this._uniformDirtySlots = new Set();
    this._uniformBuffer = null;
    this.outputChannels = new Map(); // keyed outputs (see setOutput)
    this._outputEnabled = true; // when false, emit()/emit warn once + no-op
    this._outputWarned = false; // one-shot guard so disabled output don't spam
    this._inputEnabled = true; // when false, stream create/feed warn once + no-op
    this._inputWarned = false; // one-shot guard for disabled input streams
    this._seed = 0; // project RNG seed (u32); 0 = identity salt
    this.formations = new Map();
    this.viewports = new Map();
    this.triggers = new Map();

    this._systemEventListeners = new Map();
    this._rendererEventListeners = new Map();
    this._frameEventListeners = new Map();

    this.compiler = new UtoCompiler();
    // Rendering
    this.renderer = null;
    this.vuRenderer = null;

    // store settings until a renderer exists
    this._pendingRenderSettings = null;

    this.scheduler = new Scheduler(this, {
      simHz: 60,
      maxTicksPerFrame: 120,
      offlineTimeStep: 1 / 60,
    });


    this.reader = null;

    // [PROFILER] Always present, off by default. Enable with utomata.profiler.enable().
    this.profiler = new UtoProfiler(this);

    // [BLOB] Codec peer: encode/decode the whole sketch (program + settings)
    // to a portable capsule blob. Tracks the last error-free program so
    // encodeBlob() always reflects the latest VALID sketch. See UtoBlobCodec.
    this.blobCodec = new UtoBlobCodec(this);

    // Last compiled textual program model (not GPU state)
    this._goodProgramSpec = {
      source: '',
      uniforms: {},   // name -> { name, kind, src, start, end, value? }
      fields: {},     // name -> { name, kind, src, start, end }
      formations: {},  // name -> { name, kind, src, start, end }
      viewports: {},     // name -> { name, kind, src, start, end }
      triggers: {},     // name -> { name, kind, src, start, end }
    };


  }

  // =========================================================
  // GPU init
  // =========================================================

  /** Set up the GPU. Calling it again returns the first call's result. */
  init() {
    if (this._destroyed) return Promise.reject(new Error("Utomata: init() called after destroy()."));
    this._initPromise ??= this._init().catch((err) => {
      this._initPromise = null;   // a failed init can be tried again
      throw err;
    });
    return this._initPromise;
  }

  async _init() {
    const gpu = globalThis.navigator?.gpu ?? null;
    let device = this._options.device;

    if (!device) {
      if (!gpu) throw new Error("WebGPU not supported in this environment.");
      const adapter = await gpu.requestAdapter();
      if (!adapter) throw new Error("Failed to get GPU adapter.");
      if (this._destroyed) throw new Error(DESTROYED_DURING_INIT);
      device = await adapter.requestDevice(utomataDeviceDescriptor(adapter));
      if (this._destroyed) {
        device.destroy();
        throw new Error(DESTROYED_DURING_INIT);
      }
      this.adapter = adapter;
    }

    this.device = device;
    this.deviceLimits = device.limits;
    this.queue = device.queue;
    this.ownsDevice = !this._options.device;

    if (this.canvas) {
      const format = gpu?.getPreferredCanvasFormat?.() ?? "bgra8unorm";
      const context = this.canvas.getContext("webgpu");
      context.configure({ device, format, alphaMode: "opaque" });
      this.context = context;
      this.presentationFormat = format;
      this.ownsCanvasContext = true;
    } else {
      // No surface. Formation pipelines still compile against this format.
      this.context = null;
      this.presentationFormat = "rgba8unorm";
      this.ownsCanvasContext = false;
    }

    // Uncaptured errors on a BORROWED device belong to its owner — listening
    // here would report the host's errors as utomata's.
    if (this.ownsDevice) this._installWebGPUErrorHandlers();
    this._watchDeviceLoss(device);

    this.ensureViewport(DEFAULT_VIEWPORT_NAME, { role: this.canvas ? "canvas" : "offscreen" });
    this.reader = new UtoReader(this);
    this._installDefaultRenderer();

    if (this._options.gizmo) this.renderer?.setGizmo?.(true);
    if (!this._options.controls) this.renderer?.setControlsEnabled?.(false);

    return this.getRuntimeInfo();
  }

  // Device loss (driver reset, or the owner destroyed a borrowed device):
  // go inert and say so. Recovery — a new device, new instances — is the
  // owner's job; utomata never recreates a device.
  _watchDeviceLoss(device) {
    device.lost?.then((info) => {
      if (this._destroyed || this.device !== device) return;
      this._deviceLost = true;
      this._stopOwnLoop();
      try { this.scheduler?.stop?.(); } catch { }
      try { this.renderer?.stop?.(); } catch { }
      this._emitSystemEvent("gpu.deviceLost", {
        reason: info?.reason ?? "unknown",
        message: info?.message ?? "",
        owned: this.ownsDevice,
      });
    });
  }

  _installDefaultRenderer() {
    if (!this.renderEnabled || this.renderer) return;

    const vu = new VUtomata(this);

    if (this._pendingRenderSettings && typeof vu.setSettings === "function") {
      vu.setSettings(this._pendingRenderSettings);
    }

    this.setRenderer(vu);
  }

  getRuntimeInfo() {
    return {
      clock: this.clock,
      renderEnabled: this.renderEnabled,
      ownsDevice: this.ownsDevice,
      ownsCanvasContext: this.ownsCanvasContext,
      hasCanvas: Boolean(this.canvas),
      hasContext: Boolean(this.context),
      format: this.presentationFormat,
    };
  }

  // ---------------------------------------------------------------------------
  // Device limits
  // ---------------------------------------------------------------------------

  // Negotiated ONCE at device creation (not re-run on live field resizes).
  // WebGPU otherwise hands back conservative default limits (8192 textures,
  // 256 MiB buffers) regardless of hardware; we raise the few that gate large
  // fields / surface meshes to the adapter's own maximums. Requesting exactly
  // the adapter max can never exceed it, so this never fails the request.
  _deviceDescriptor(adapter) {
    return utomataDeviceDescriptor(adapter);
  }

  // True if a texture of these dims fits the negotiated limits. Emits a
  // gpu.limitExceeded warning when it does not — so an oversized field gives a
  // clear diagnostic instead of a silent invalid texture -> uncaptured error.
  checkTextureDims(width, height = 1, depth = 1, label = "texture") {
    const lim = this.deviceLimits;
    if (!lim) return true;
    const is3D = (depth | 0) > 1;
    const cap = is3D ? (lim.maxTextureDimension3D ?? 2048) : (lim.maxTextureDimension2D ?? 8192);
    const dims = [width | 0, height | 0, is3D ? (depth | 0) : 1];
    if (dims.every((n) => n <= cap)) return true;
    this._emitSystemEvent?.("gpu.limitExceeded", {
      kind: "texture-dimension",
      severity: "warning",
      label,
      message: `${label} ${width}×${height}${is3D ? "×" + depth : ""} exceeds maxTextureDimension${is3D ? "3D" : "2D"}=${cap} on this GPU.`,
      requested: [width, height, depth],
      limit: cap,
    }, { source: "Utomata.limits" });
    return false;
  }

  // True if a buffer of byteSize fits the negotiated limits. `storage:true`
  // also checks maxStorageBufferBindingSize. Emits gpu.limitExceeded otherwise
  // — this is the path that turned a 4K surface mesh into an invalid buffer.
  checkBufferSize(byteSize, label = "buffer", { storage = false } = {}) {
    const lim = this.deviceLimits;
    if (!lim) return true;
    const maxBuf = lim.maxBufferSize ?? 268435456;
    const cap = storage ? Math.min(maxBuf, lim.maxStorageBufferBindingSize ?? 134217728) : maxBuf;
    if (byteSize <= cap) return true;
    this._emitSystemEvent?.("gpu.limitExceeded", {
      kind: "buffer-size",
      severity: "warning",
      label,
      message: `${label} needs ${(byteSize / 1048576).toFixed(1)} MiB but this GPU's limit is ${(cap / 1048576).toFixed(0)} MiB. Reduce the size or tessellation.`,
      requested: byteSize,
      limit: cap,
    }, { source: "Utomata.limits" });
    return false;
  }

  _installWebGPUErrorHandlers() {
    if (!this.device) return;
    if (this._webgpuErrorHandlersInstalled) return;

    this._webgpuErrorHandlersInstalled = true;

    this._lastUncapturedErrorKey = null;
    this._lastUncapturedErrorTime = 0;

    this._uncapturedErrorHandler = (event) => {
      const error = event.error;
      const message = error?.message || String(error);

      const payload = {
        kind: "webgpu-uncaptured",
        severity: "error",
        phase: "device.uncapturederror",
        label: "WebGPU uncaptured error",
        message,
        errorType: error?.constructor?.name || "GPUError",
        secondary: this._isSecondaryWebGPUError(message),
      };

      // Deduplicate hard. This event can fire every frame.
      const key = `${payload.phase}|${payload.errorType}|${message}`;
      const now = performance.now();
      const throttleMs = payload.secondary ? 5000 : 1500;

      const duplicate =
        this._lastUncapturedErrorKey === key &&
        now - this._lastUncapturedErrorTime < throttleMs;

      if (duplicate) return;

      this._lastUncapturedErrorKey = key;
      this._lastUncapturedErrorTime = now;

      // Emit to the host, but do not dump huge console objects here.
      this._emitSystemEvent?.("gpu.uncapturedError", payload, {
        source: "Utomata.device",
      });

      // Console policy:
      // secondary command-buffer errors should be debug/collapsed, not error spam.
      if (payload.secondary) {
        console.debug(`[Utomata] Secondary WebGPU error: ${message}`, payload);
      } else {
        console.warn(`[Utomata] WebGPU uncaptured error: ${message}`, payload);
      }
    };
    this.device.addEventListener("uncapturederror", this._uncapturedErrorHandler);
  }

  _isSecondaryWebGPUError(message = "") {
    return (
      message.includes("[Invalid CommandBuffer]") ||
      message.includes("invalid due to a previous error") ||
      message.includes("While calling [Queue].Submit")
    );
  }


  // =========================================================
  // COMPILE
  // =========================================================

  compile(sourceText, options = {}) {
    if (this._destroyed) throw new Error("Utomata: compile() called after destroy().");
    if (!this.device) throw new Error("Utomata: compile() needs the GPU. Wait for init() first: await utomata.init().");

    const {
      reason = "manual",
      set = false,
    } = options;

    const userSourceText = String(sourceText ?? "");

    // Retain the last authored source so a from-scratch recompile
    // (globalRecompile) can rebuild the whole program without the caller having
    // to re-supply it. This is the raw user source (before the system-default
    // injection below), i.e. exactly what the author wrote.
    this._lastUserSource = userSourceText;

    // [PROFILER] full sync compile burst (parse + setField loop)
    const __profCompile = this.profiler?.start("utomata.compile", {
      reason,
      sourceChars: userSourceText.length,
      sourceHash: djb2Hex(userSourceText),
    });

    // Empty user source is an explicit runtime refresh/clear.
    //
    // This does not mean "compile literally nothing".
    // Utomata always injects system defaults below, so compile("")
    // clears user-declared program assets while preserving internal defaults
    // such as #default.
    const isRefreshCompile = userSourceText.trim() === "";

    const defaults = `
// defaults
#${DEFAULT_FIELD_NAME}{
  dim = (16,16,1);
  set = (1.0, 0.0, 1.0);
  run = (1.0, 0.0, 1.0);
}

// export thumbnail: always allocated, never scheduler-stepped (see Scheduler),
// captured on demand by captureThumbnail(). The ^viewport reference is
// resolved BY NAME at encode time (FieldRuntime._renderViewportIntoTextures),
// so the capture can retarget it to the current canvas viewport without a
// recompile.
#${THUMBNAIL_FIELD_NAME}{
  dim = (256,256,1);
  set = (0.0, 0.0, 0.0);
  run = ^${DEFAULT_VIEWPORT_NAME};
}

`;

    const fullSourceText = defaults + userSourceText;

    this._lookupWarnings?.clear();
    const res = this.compiler.compileUtoProgram(fullSourceText || "", this);

    if (!res.ok) {
      __profCompile?.end({
        applied: false,
        blocked: true,
        reason: "compiler-failed",
      });
      return res;
    }

    const updates = Array.isArray(res.updates) ? res.updates : [];
    const deletions = Array.isArray(res.deletions) ? res.deletions : [];
    const applyPlan = this._buildCompileApplyPlan(res, { reason, set, refresh: isRefreshCompile });
    const rejectedBlockSet = new Set(applyPlan.rejectedBlocks || []);

    res.applyPlan = applyPlan;

    if (!applyPlan.applyProgram) {
      this._emitSystemEvent?.("program.compile", {
        reason,
        refresh: isRefreshCompile,
        set,
        applied: false,
        blocked: true,
        blockReason: applyPlan.reason,
        errors: Array.isArray(res.errors) ? res.errors.length : 0,
        updates: updates.length,
        deletions: deletions.length,
      });

      __profCompile?.end({
        applied: false,
        blocked: true,
        reason: applyPlan.reason,
        updates: updates.length,
        deletions: deletions.length,
      });

      return res;
    }

    const acceptedUpdates = updates.filter((upd) => this._compileChangeAccepted(applyPlan, upd, rejectedBlockSet));
    const acceptedDeletions = deletions.filter((del) => this._compileChangeAccepted(applyPlan, del, rejectedBlockSet));

    // Only used when compile(..., { set: true }) is requested.
    // Live coding compiles should leave set=false so existing field state survives.
    const touchedFields = new Set();

    // ------------------------------------------------------------
    // Deletions
    // ------------------------------------------------------------
    for (const del of acceptedDeletions) {
      switch (del.kind) {
        case "uniform":
          this.deleteUniform(del.name);
          break;

        case "field":
          this.deleteField(del.name);
          break;

        case "formation":
          this.deleteFormation(del.name);
          break;

        case "viewport":
          this.deleteViewport(del.name);
          break;

        case "trigger":
          this.deleteTrigger(del.name);
          break;

        default:
          console.warn("[Utomata.compile] Unknown deletion kind:", del);
          break;
      }
    }

    // ------------------------------------------------------------
    // Updates
    // ------------------------------------------------------------

    for (const upd of acceptedUpdates) {
      const { kind, name, def } = upd;

      switch (kind) {
        case "uniform":
          // Compiler already parsed value: def.value is vec3 or similar.
          this.setUniform(name, def.value);
          break;

        case "field":
          // def is the runtime config from _buildRuntimeFieldConfig.
          this.setField(name, def);
          touchedFields.add(name);
          break;

        case "formation":
          // def is the runtime config from _buildRuntimeFormationConfig.
          this.setFormation(name, def);
          break;

        case "viewport":
          this.setViewport(name, def);
          break;

        case "trigger":
          this.setTrigger(name, def);
          break;

        default:
          console.warn("[Utomata.compile] Unknown update kind:", upd);
          break;
      }
    }

    // The compile was applied to runtime, so the compiler may now advance its
    // diff baseline to this program. Blocked compiles return earlier (above)
    // and never reach here, keeping the baseline aligned with live state — so
    // an edit that was blocked mid-typing is still diffed (and applied) once
    // the source becomes valid again.
    this.compiler.commitProgram?.(res.compiledProgram);

    // [BLOB] Capture the last error-free source so encodeBlob() always reflects
    // the latest VALID program. Warnings are fine (they aren't errors); only
    // error/fatal diagnostics disqualify a program. An erroring edit leaves the
    // previous valid source in place, and encodeBlob() warns at request time.
    const __blobClean = !(res.errors || []).some(
      (e) => e.severity === "error" || e.severity === "fatal"
    );
    if (__blobClean) this.blobCodec.noteValidSource(this._lastUserSource);

    // Self-heal: the default viewport is infrastructure and must always exist.
    this.ensureViewport(DEFAULT_VIEWPORT_NAME);

    if (this.scheduler && res.textModel?.fields) {
      this.scheduler.setFieldOrder(Object.keys(res.textModel.fields));
    }

    // Important:
    // Normal live-code compiles MUST NOT call set(), because that destroys
    // the continuity of the running simulation.
    //
    // Project load/import can opt into this with compile(source, { set: true })
    // after first compiling an empty source to clear the old runtime.
    //
    // CLOCK POLICY: set() is the ONLY thing that zeroes step counts — the
    // global clock and each field's own step alike. A live-code compile
    // (set:false) NEVER resets the global clock, whether the sim is running or
    // paused: the transport is sacred, and scheduler tasks (global-clock
    // triggers, batch runs) stay anchored across edits. A field whose identity
    // changes mid-edit (e.g. dim) is re-created and re-seeded — ITS step
    // restarts at 0 because that re-seed is a field-level set — but the global
    // clock is untouched. compile(set:true) is an explicit program (re)start
    // with set semantics, so it resets the clock here, and the deferred
    // baseline scheduler.set() below re-anchors global and field steps
    // together once every kernel has compiled.
    if (set === true && this.scheduler?.resetClock) {
      this.scheduler.resetClock();
    }

    if (set && touchedFields.size) {
      for (const name of touchedFields) {
        const field = this.getField(name);
        if (!field) continue;

        try {
          field.set?.();
        } catch (err) {
          console.error(`[Utomata.compile] Field set failed: ${name}`, err);

          this._emitSystemEvent?.("field.set.error", {
            field: name,
            message: err?.message || String(err),
            stack: err?.stack,
          });
        }
      }

      // Uniform baseline. Field kernels compile asynchronously, and each field
      // auto-runs its own SET the moment its own kernel resolves (Field.js) — in
      // non-deterministic order. The per-field set() above also runs before the
      // kernels are ready. Either way, cross-field state can be seeded
      // inconsistently on load: a field/formation that samples another field
      // (e.g. instances positioned by a terrain field) may be set before its
      // dependency, causing first-load flicker that a manual set() then "fixes".
      //
      // So once EVERY kernel has compiled, run ONE ordered SET over all fields
      // in step order. This is the authoritative pass: every field starts from
      // the same baseline regardless of compile timing. Fire-and-forget so
      // compile() stays synchronous for callers.
      //
      // The promise is RETAINED (whenBaselineReady) because the clock must not
      // advance before it lands. Kernels compile asynchronously, so a caller
      // that starts running immediately after compile() would tick the global
      // clock while fields are still warming up — the fields miss those ticks
      // and their own `step` falls behind the global one. The scheduler holds
      // ticks until this resolves; see Scheduler.getTicksForFrame/runOffline.
      this._baselineReady = this.whenCompiled()
        .then(() => { this.scheduler?.set?.(); })
        .catch((err) => {
          console.error("[Utomata.compile] baseline set failed:", err);
        })
        .finally(() => { this._baselineReady = null; });
    }

    this._emitSystemEvent?.("program.compile", {
      reason,
      refresh: isRefreshCompile,
      set,
      applied: true,
      blocked: false,
      fieldsTouched: [...touchedFields],
      updates: acceptedUpdates.length,
      deletions: acceptedDeletions.length,
      rejectedUpdates: updates.length - acceptedUpdates.length,
      rejectedDeletions: deletions.length - acceptedDeletions.length,
    });

    // [PROFILER] close compile-burst span
    __profCompile?.end({
      applied: true,
      blocked: false,
      fieldsTouched: touchedFields.size,
      updates: acceptedUpdates.length,
      deletions: acceptedDeletions.length,
      rejectedUpdates: updates.length - acceptedUpdates.length,
      rejectedDeletions: deletions.length - acceptedDeletions.length,
    });

    return res;
  }

  _buildCompileApplyPlan(res, context = {}) {
    const errors = Array.isArray(res?.errors) ? res.errors : [];
    const structuralErrors = errors.filter((err) => this._isGlobalStructuralCompileError(err));

    // This is the runtime mutation gate. The compiler may still return a rich
    // partial result so a host can draw diagnostics, but the orchestrator
    // should only mutate live GPU/runtime state when the source shape is safe.
    //
    // Current global requirement:
    // - no text-parse syntax/macro errors that make block boundaries or
    //   property statements unreliable.
    //
    // Only structural source errors gate; semantic errors (unknown
    // function/identifier) deliberately do NOT. Utomata is live-coded, so a bad
    // symbol surfaces a diagnostic but the block still applies and degrades
    // gracefully at the backend (last-good kernel / emit-zero / #default).
    // Per-block gating is intentionally not pursued — the plumbing exists
    // (`rejectedBlocks` keyed `${kind}:${name}`, honored by _compileChangeAccepted)
    // but is left unused on purpose; turning it on would mean rejecting a block
    // before it reaches the backend, which conflicts with graceful degradation
    // and would only make sense as part of a full error-pipeline overhaul.
    if (structuralErrors.length) {
      return {
        applyProgram: false,
        reason: "structural-source-errors",
        context,
        globalErrors: structuralErrors,
        rejectedBlocks: [],
      };
    }

    return {
      applyProgram: true,
      reason: "accepted",
      context,
      globalErrors: [],
      rejectedBlocks: [],
    };
  }

  _isGlobalStructuralCompileError(err) {
    if (!err) return false;
    if (err.severity === "fatal") return true;

    // Parse-stage syntax errors are produced by the compiler's text model
    // parser before AST/backend work. They mean the authored program shape may
    // be partial: missing braces, missing semicolons, broken trigger parens,
    // missing property assignment operators, and related block-boundary issues.
    if (err.kind === "syntax" && err.stage === "parse") return true;

    // Macro expansion happens before the text model exists. A macro error can
    // make the expanded source disagree with the visible source, so it is not
    // safe to apply runtime mutations from that compile.
    if (err.kind === "macro") return true;

    return false;
  }

  _compileChangeAccepted(applyPlan, change, rejectedBlockSet = null) {
    if (!applyPlan?.applyProgram) return false;
    if (!rejectedBlockSet || typeof rejectedBlockSet.has !== "function") return true;

    const kind = change?.kind;
    const name = change?.name;
    if (!kind || name == null) return true;

    return !rejectedBlockSet.has(`${kind}:${name}`);
  }

  /**
   * Recompile the ENTIRE program from scratch — the live equivalent of
   * select-all → delete → paste the whole source back.
   *
   * A normal compile() diffs incrementally against the running program and
   * preserves continuity. This instead tears the runtime down to the system
   * defaults and rebuilds every block fresh, so it picks up nothing stale:
   *   1. compile("") diffs the current program to deletions, removing every
   *      user field/formation/viewport/trigger/uniform and emptying the
   *      compiler's diff baseline. #default is re-injected and survives.
   *   2. compile(source, { set:true }) rebuilds all blocks as new, re-seeds
   *      every field's SET kernel, and resets the global clock + trigger state.
   *
   * @param {{ source?: string }} [opts] source override; defaults to the last
   *        authored source seen by compile().
   * @returns {{ ok:boolean, fromScratch:true, errors:number,
   *             durationMs:number, result:object }}
   */
  globalRecompile({ source } = {}) {
    const now = () =>
      (typeof performance !== "undefined" && typeof performance.now === "function")
        ? performance.now()
        : Date.now();
    const startedAt = now();

    // Tolerate a stray non-string arg (e.g. an old `setAll` boolean) rather than
    // trying to compile it: fall back to the retained source.
    const src = typeof source === "string" ? source : (this._lastUserSource ?? "");

    // 1) Clear the live runtime + compiler baseline.
    this.compile("", { reason: "globalRecompile:clear" });

    // 2) Rebuild the whole program from source as a fresh start.
    const result = this.compile(src, { reason: "globalRecompile", set: true });

    this.scheduler?.markFieldOrderDirty?.();

    const summary = {
      ok: !!result?.ok,
      fromScratch: true,
      errors: Array.isArray(result?.errors) ? result.errors.length : 0,
      durationMs: now() - startedAt,
      result,
    };

    this._emitSystemEvent?.("program.globalRecompile", summary, {
      source: "Utomata.globalRecompile",
    });

    return summary;
  }


  // =========================================================
  // CONTROL
  // =========================================================


  start() {
    if (this._destroyed) throw new Error("Utomata: start() called after destroy().");
    this.scheduler.run();
    if (this.clock === "manual") return this;   // the host drives tick()

    if (this.renderer && typeof this.renderer.start === "function") {
      this.renderer.start();                    // rAF loop that calls tick()
    } else {
      this._startOwnLoop();                     // no renderer: a bare rAF loop
    }
    return this;
  }

  /**
   * Advance to `timeMs`: encode every simulation step due by then (per
   * setRate), draw this instance's canvas if it has one, submit. The single
   * frame routine — utomata's own loop calls it, and a host with
   * clock: "manual" calls it from its own loop. Returns the steps encoded.
   */
  tick(timeMs = globalThis.performance?.now?.() ?? Date.now()) {
    if (this._destroyed || this._deviceLost || !this.device) return 0;

    // [PROFILER] whole-frame span
    const __profFrame = this.profiler?.start("frame.total");

    // Live stream sources (webcam / video / canvas): upload each new frame
    // before encoding, so this frame's steps sample it. Queue writes precede
    // the submit below, so ordering is guaranteed.
    if (this.streams.size) {
      for (const st of this.streams.values()) if (st.source) st.pumpLive();
    }

    let encoder = this.device.createCommandEncoder();
    const submitAndRenew = () => {
      this.queue.submit([encoder.finish()]);
      this._releaseEncoderLeases(encoder);
      return (encoder = this.device.createCommandEncoder());
    };
    const ticksToRun = this.scheduler ? this.scheduler.encodeDueTicksForFrame(encoder, timeMs, submitAndRenew) : 0;
    if (this.scheduler?.needsSettle()) {
      submitAndRenew();   // its triggers wait for a copy: not behind the drawing
      this._settleAndCatchUp();
    }
    const timeSeconds = timeMs * 0.001;

    let rendered = false;
    if (this.renderEnabled && this.renderer && typeof this.renderer.render === "function") {
      // A field that reads a viewport draws the same formations within the step,
      // from the same uniform buffers, with the step before. Buffer writes land
      // before a submitted encoder runs, so the step goes first, on its own.
      if (ticksToRun > 0) submitAndRenew();
      // [PROFILER] render encode
      const __profRender = this.profiler?.start("frame.render");
      this.renderer.render(encoder, timeSeconds);
      __profRender?.end();
      rendered = true;
    }

    // [PROFILER] encoder.finish
    const __profFinish = this.profiler?.start("frame.encoderFinish");
    const commandBuffer = encoder.finish();
    __profFinish?.end();

    if (ticksToRun > 0 || rendered) {
      // [PROFILER] queue submit (sync part only)
      const __profSubmit = this.profiler?.start("frame.queueSubmit");
      this.queue.submit([commandBuffer]);
      __profSubmit?.end();
      this._collectRetiredFields();
    }
    this._releaseEncoderLeases(encoder);   // submitted, or nothing to submit
    if (ticksToRun > 0 || rendered) {

      // [PROFILER] sampled GPU wall-clock (async, doesn't block this frame).
      // Every Nth frame only: per-frame would add CPU↔GPU sync overhead.
      this._gpuSampleCounter += 1;
      if (this.profiler?.enabled && this._gpuSampleCounter % 30 === 0 &&
          typeof this.queue.onSubmittedWorkDone === "function") {
        const __profGpu = this.profiler.start("frame.gpuWallclock");
        const sampled = this._gpuSampleCounter;
        this.queue.onSubmittedWorkDone().then(() => __profGpu?.end({ sampledFrame: sampled }));
      }
    }

    this._emitFrameEvent?.("frame.render", { timeMs, timeSeconds });
    __profFrame?.end({ ticksToRun, rendered });
    return ticksToRun;
  }

  /**
   * Evaluate the triggers of the tick just submitted, then run the ticks that
   * waited for them, one by one. With clock: "manual" only the host runs ticks.
   */
  async _settleAndCatchUp() {
    const s = this.scheduler;
    await s.settle();
    while (this.clock !== "manual" && !this._destroyed && !this._deviceLost && s.canRunOwedTick()) {
      const encoder = this.device.createCommandEncoder({ label: "owed tick" });
      s.encodeOwedTick(encoder);
      this.queue.submit([encoder.finish()]);
      this._releaseEncoderLeases(encoder);
      await s.settle();
    }
  }

  /**
   * Hold a per-render resource until `encoder` has been submitted (see the
   * camera pool in VUport). Every path that submits an encoder which may carry
   * renders calls _releaseEncoderLeases(encoder) right after submitting.
   */
  _leaseUntilSubmitted(encoder, release) {
    if (!encoder) { release(); return; }
    let list = this._encoderLeases.get(encoder);
    if (!list) this._encoderLeases.set(encoder, (list = []));
    list.push(release);
  }

  _releaseEncoderLeases(encoder) {
    const list = this._encoderLeases.get(encoder);
    if (!list) return;
    this._encoderLeases.delete(encoder);
    for (const release of list) { try { release(); } catch { } }
  }

  // Auto clock without a renderer. requestAnimationFrame where it exists;
  // a ~60 Hz timer elsewhere (workers without rAF, Deno, Node).
  _startOwnLoop() {
    if (this._ownLoopId !== null) return;
    const hasRaf = typeof requestAnimationFrame === "function";
    const now = () => globalThis.performance?.now?.() ?? Date.now();
    const schedule = hasRaf ? (fn) => requestAnimationFrame(fn) : (fn) => setTimeout(() => fn(now()), 16);
    this._ownLoopCancel = hasRaf ? (id) => cancelAnimationFrame(id) : (id) => clearTimeout(id);
    const loop = (t) => {
      if (this._ownLoopId === null) return;
      this.tick(t);
      if (this._ownLoopId !== null) this._ownLoopId = schedule(loop);
    };
    this._ownLoopId = schedule(loop);
  }

  _stopOwnLoop() {
    if (this._ownLoopId === null) return;
    try { this._ownLoopCancel?.(this._ownLoopId); } catch { }
    this._ownLoopId = null;
  }

  /**
   * The GPU texture holding a field's latest state, for another library on
   * the same device to sample with no copy. A field that reads itself swaps
   * between two textures every step (`alternates: true`), so call this every
   * frame rather than keeping the texture. A texel divided by `scale` is the
   * value: I32 fields hold fixed-point integers, the other modes have scale 1.
   */
  getFieldTexture(name) {
    const field = this.getField(String(name ?? "").replace(/^#/, ""));
    if (!field) return null;
    const texture = field.getTexture?.();
    if (!texture) return null;
    return {
      texture,
      view: field.getTextureView(),
      epoch: field.getTextureEpoch(),
      step: field.step,
      format: texture.format,
      scale: field.getMode() === "INT" ? field.getScale() : 1,
      width: texture.width,
      height: texture.height,
      alternates: Boolean(field._isPingPong?.()),
    };
  }

  /** Show or hide the grids of all viewports. Each keeps its grid type. */
  setOverlay(on) {
    this._overlayEnabled = Boolean(on);
    return this._overlayEnabled;
  }

  /** Warn once per compile: lookups repeat every frame. */
  _warnLookup(message) {
    const seen = (this._lookupWarnings ??= new Set());
    if (seen.has(message)) return;
    seen.add(message);
    console.warn(message);
  }

  /**
   * Release everything this instance owns: clock, fields, formations,
   * viewports, streams, input listeners, its canvas context and — only if it
   * created it — its device. A borrowed device is left untouched. Idempotent.
   *
   * Field textures are freed after the GPU finishes work already submitted
   * (destroying them mid-frame is a validation error), so the returned promise
   * resolves when that has happened and the memory is really released.
   */
  destroy() {
    if (this._destroyed) return this._destroyDone ?? Promise.resolve();
    this._destroyed = true;
    const queue = this.queue;

    const safe = (fn) => { try { fn(); } catch (err) { console.warn("[Utomata] destroy:", err); } };

    this._stopOwnLoop();
    safe(() => this.scheduler?.kill());
    safe(() => this.renderer?.destroy?.());
    this.renderer = null;

    for (const f of this.fields.values()) safe(() => f.destroy?.());
    for (const rec of this._retiredFields ?? []) safe(() => rec.field?.destroy?.());
    for (const fm of this.formations.values()) safe(() => fm.destroy?.());
    for (const vp of this.viewports.values()) safe(() => vp.destroy?.());
    for (const st of this.streams.values()) safe(() => st.destroy?.());
    safe(() => this._uniformBuffer?.destroy?.());

    this.fields.clear();
    this._retiredFields = [];
    this.formations.clear();
    this.viewports.clear();
    this.streams.clear();
    this._uniformBuffer = null;

    if (this._uncapturedErrorHandler) {
      safe(() => this.device?.removeEventListener("uncapturederror", this._uncapturedErrorHandler));
      this._uncapturedErrorHandler = null;
    }
    if (this.ownsCanvasContext) safe(() => this.context?.unconfigure?.());
    const ownedDevice = this.ownsDevice ? this.device : null;

    // Deferred texture frees were queued behind onSubmittedWorkDone above;
    // a later call on the same queue settles after them.
    this._destroyDone = (queue && !ownedDevice && typeof queue.onSubmittedWorkDone === "function")
      ? queue.onSubmittedWorkDone().then(() => undefined, () => undefined)
      : Promise.resolve();
    if (ownedDevice) safe(() => ownedDevice.destroy());   // frees everything at once

    this.context = null;
    this.device = null;
    this.queue = null;
    return this._destroyDone;
  }

  get destroyed() { return this._destroyed; }

  stop(field = null) {
    if (field) {
      return this.scheduler.stopField(field);
    }

    this.scheduler.stopAllFields();
    this.scheduler.stop();
    return true;
  }

  kill() {
    this._stopOwnLoop();
    this.scheduler.kill();

    if (this.renderer && typeof this.renderer.kill === "function") {
      this.renderer.kill();
    }
  }

  // NOTE: orchestrator-level run()/set() control twins were removed. They had no
  // callers and silently diverged from the scheduler's semantics (e.g. the old
  // set() only re-seeded field state and skipped the clock/trigger reset that
  // scheduler.set() performs). Control flows through one surface now:
  //   - play/pause    -> scheduler.run() / scheduler.stop()  (via Utomata)
  //   - reset/global set -> scheduler.set()                  (via Utomata.reset)
  //   - per-field     -> scheduler.runField/stopField/setField
  // If an external caller was reaching orchestrator.run()/set() directly, it
  // will now throw — fix it to use the scheduler/Utomata facade above.

  async step() {
    await this.scheduler.settle();   // a realtime tick may still wait for its cells
    if (this._destroyed) return false;
    const encoder = this.device.createCommandEncoder();

    // Encode simulation work FIRST.
    this.scheduler.step(encoder);

    // Future reader/export hook:
    // If a trigger queued reads during scheduler.step(), encode readback copies
    // before the encoder is finished/submitted.
    if (
      this.reader &&
      typeof this.reader.encodePending === "function"
    ) {
      await this.reader.encodePending(encoder, {
        tick: this.scheduler.getTick?.() ?? this.scheduler.tick,
        mode: "manual",
      });
    }

    // Finish + submit AFTER all work has been encoded.
    const submitted = await this._submitCommandEncoderSafely(encoder, {
      label: "manual step",
      source: "Utomata.step",
    });

    if (!submitted) {
      return false;
    }
    await this.scheduler.settle();
    if (this._destroyed) return false;

    // Manual step does not necessarily need to block on GPU completion,
    // but if you want readbacks to resolve immediately, wait and flush.
    if (
      this.reader &&
      typeof this.reader.flush === "function"
    ) {
      await this.queue.onSubmittedWorkDone();
      await this.reader.flush({
        tick: this.scheduler.getTick?.() ?? this.scheduler.tick,
        mode: "manual",
      });
    }

    this._collectRetiredFields?.();

    return true;
  }



  // =========================================================
  // FIELDS
  // =========================================================
  setField(name, def) {
    const cfg = { ...(def || {}) };
    cfg.name = cfg.name || name;

    const existing = this.fields.get(name);

    if (existing) {
      const change = existing.update(cfg);

      if (change?.compileNeeded) {
        if (change.setAfterCompile) existing._kernel.requestSet();
        existing.compile();
      }

      if (this._fieldChangeInvalidatesSamplerKernels(change)) {
        this._notifyFieldPolicyDependents(name);
      }
    } else {
      const field = new Field(this, cfg);
      this.fields.set(name, field);
      // Fields that already read this name have been reading #default.
      this._notifyFieldPolicyDependents(name);
    }

    for (const formation of this.listFormations()) {
      const deps = formation.program?.fieldDeps || [];
      if (deps.includes(name)) {
        formation.markFieldTexturesDirty?.(name);
      }
    }

    if (this.scheduler) {
      this.scheduler.markFieldOrderDirty();
    }

    this._scheduleSampledFlagsRefresh();

    this._emitFieldChanged(existing ? "updated" : "created", name, def);
    return this.fields.get(name);
  }

  // ---------------------------------------------------------------------------
  // Sampling-graph flags
  // ---------------------------------------------------------------------------

  /**
   * Recompute, for every field, whether anything samples its TEXELS:
   * other fields' texture dependencies (program.dependencies — NOT
   * fieldParamDependencies, which read metadata uniforms, not textures)
   * and formations' fieldDeps. Fields not in the set may drop ping-pong
   * (Field.setExternallySampled -> live texture transition with state
   * copy). The default field is always considered sampled: getFieldForLookup
   * binds it as the fallback for ANY missing dependency, outside declared
   * dep lists.
   */
  _refreshExternallySampledFlags() {
    const sampled = new Set([DEFAULT_FIELD_NAME]);

    for (const field of this.listFields?.({ includeInternal: true }) ?? []) {
      const deps = field.program?.dependencies ?? field.dependencies ?? [];
      for (const dep of deps) sampled.add(dep);
    }

    for (const formation of this.listFormations?.() ?? []) {
      const deps = formation.program?.fieldDeps ?? [];
      for (const dep of deps) sampled.add(dep);
    }

    for (const viewport of this.viewports.values()) {
      for (const dep of viewport.program?.program?.dependencies ?? []) sampled.add(dep);
    }

    for (const field of this.listFields?.({ includeInternal: true }) ?? []) {
      field.setExternallySampled?.(sampled.has(field.name));
    }
  }

  /** The sets of outputs fields read of viewports, see render/viewportOutputs.js. */
  viewportOutputs() {
    const outputs = new Set();
    for (const field of this.fields.values()) {
      for (const reads of [field.program?.viewportDependencies, field._kernel?.viewportSampleNames]) {
        for (const set of outputsByViewport(reads ?? []).values()) outputs.add(set);
      }
    }
    return outputs;
  }

  /**
   * Debounced via microtask: a compile batch calls setField/deleteField/
   * setFormation many times in a row; flipping texture policies on every
   * intermediate graph state would churn copies. One refresh after the
   * batch settles.
   */
  _scheduleSampledFlagsRefresh() {
    if (this._sampledFlagsRefreshQueued) return;
    this._sampledFlagsRefreshQueued = true;

    queueMicrotask(() => {
      this._sampledFlagsRefreshQueued = false;
      try {
        this._refreshExternallySampledFlags();
      } catch (err) {
        console.warn("[Utomata] sampled-flags refresh failed:", err);
      }
    });
  }

  _fieldChangeInvalidatesSamplerKernels(change) {
    if (!change) return false;

    // These properties are currently baked into sampler-field WGSL at compile
    // time. Future dependency-metadata uniforms should plug into the same graph
    // but update uniform values instead of recompiling sampler kernels.
    // modeChanged is included because a dependency's mode decides the
    // sampler's texture declaration (i32 or f32).
    return Boolean(
      change.sizeChanged ||
      change.modeChanged ||
      change.coordDomChanged ||
      change.stateDomChanged ||
      change.boundChanged
    );
  }

  _fieldSamplesOrReadsMetadata(other, sourceName) {
    if (!other || !sourceName) return false;

    const program = other.program || {};
    if (program.dependencies?.includes?.(sourceName)) return true;
    if (program.fieldParamDependencies?.includes?.(sourceName)) return true;

    // Fallback for already-accepted kernels and older program shapes.
    return Boolean(other.dependencies?.includes?.(sourceName));
  }

  _notifyFieldPolicyDependents(sourceName) {
    for (const other of this.listFields ? this.listFields({ includeInternal: true }) : []) {
      if (!other || other.name === sourceName) continue;
      if (!this._fieldSamplesOrReadsMetadata(other, sourceName)) continue;

      const reason = `dependency ${sourceName} policy changed`;

      // This is the dependency-policy event graph. Sampler kernels recompile
      // because dependency
      // dim/coordDom/stateDom/bounds are still codegen inputs. Do not call set():
      // dependent fields must preserve their own texture data. A future uniform-
      // based dependency metadata path should replace this compile with a buffer
      // update at this exact seam.
      other._kernel?._invalidateKernelCandidate?.(reason);
      other.compileAsync?.({ force: true })?.catch?.((err) => {
        console.error(`[Utomata] Dependent field compile failed: ${other.name}`, err);
      });
    }
  }

  /**
   * Get a field by name (or null).
   */
  getField(name) {
    return this.fields.get(name) ?? null;
  }

  /**
   * Return array of Field instances (for rendering / updates).
   * Keeps backwards compatibility with existing code.
   */
  listFields({ includeInternal = true } = {}) {
    const all = Array.from(this.fields.values());
    return includeInternal ? all : all.filter((f) => !f.internal);
  }

  getFieldsInStepOrder() {
    return [...this.fields.values()].sort((a, b) =>
      String(a.name).localeCompare(String(b.name))
    );
  }

  deleteField(name) {
    const field = this.fields.get(name);
    if (!field) return false;
    if (field.internal) {
      console.warn(`[Utomata] deleteField: '${name}' is a reserved internal field; ignoring.`);
      return false;
    }

    // 1) Mark formations that depend on this field as needing a texture rebind.
    for (const formation of this.listFormations()) {
      const deps = formation.program?.fieldDeps || [];

      if (deps.includes(name)) {
        formation.markFieldTexturesDirty?.(name);
      }
    }

    // 2) Mark other fields' kernels dirty if a dependency disappears.
    for (const other of this.listFields ? this.listFields({ includeInternal: true }) : []) {
      if (other === field) continue;

      if (this._fieldSamplesOrReadsMetadata(other, name)) {
        other._kernel?._invalidateKernelCandidate?.(`dependency ${name} removed`);
        other.compileAsync?.({ force: true })?.catch?.((err) => {
          console.error(`[Utomata] Dependent field compile failed after removing ${name}: ${other.name}`, err);
        });
      }
    }

    // 3) Remove it from the map so getField/getFieldForLookup don't see it.
    const existed = this.fields.delete(name);

    if (!existed) return false;

    if (this.scheduler) {
      this.scheduler.markFieldOrderDirty();
    }

    // 4) Retire the field so stale in-flight GPU work can drain before destroy.
    this._emitFieldChanged("removed", name, field);
    if (typeof this._retireField === "function") {
      this._retireField(field);
    } else if (typeof field.destroy === "function") {
      field.destroy();
    }

    this._scheduleSampledFlagsRefresh();

    return true;
  }

  // =========================================================
  // INPUT STREAMS  (images / webcam / OSC — read-only fed resources)
  // =========================================================
  //
  // CRUD mirrors the field/formation/viewport surface (set/get/update/list/
  // delete) plus a data-feed (setStreamData) that mirrors the reader's output
  // channels. Streams are runtime resources that persist across compiles; the
  // compiler (later phase) resolves `<name>` to a registered stream.

  /**
   * Enable or disable input streams (image/webcam/OSC). When disabled, stream
   * creation and data feeds warn once + no-op; `<name>` references in the DSL
   * then sample as zero. Intended for exported scenes, where the live input
   * sources (and the host code that wires them) aren't present.
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setInputEnabled(enabled) {
    this._inputEnabled = !!enabled;
    if (this._inputEnabled) this._inputWarned = false;
    return this._inputEnabled;
  }

  /** Whether input streams are enabled (default true). */
  getInputEnabled() {
    return this._inputEnabled;
  }

  /** Create or replace a named input stream. Returns the DataStream. */
  setStream(name, opts = {}) {
    if (!this._inputEnabled) {
      this._warnDisabled("Input streams", "_inputWarned");
      return null;
    }
    if (!name) return null;
    const existing = this.streams.get(name);
    if (existing) existing.destroy();
    const stream = new DataStream(this, name, opts);
    this.streams.set(name, stream);
    this._emitSystemEvent?.("stream.set", { name, kind: stream.kind });
    return stream;
  }

  getStream(name) {
    return this.streams.get(name) ?? null;
  }

  listStreams() {
    return Array.from(this.streams.values());
  }

  /**
   * Registered stream names (map keys). Consumed by the compiler to
   * recognize a `STREAM(id)` reference as a valid stream dependency and suppress
   * the field MISSING_FIELD_REFERENCE warning, and by hosts to know
   * which `<id>` tokens are data-streams vs value inputs.
   */
  getStreamNames() {
    return Array.from(this.streams.keys());
  }

  hasStream(name) {
    return this.streams.has(name);
  }

  /** Reconfigure an existing stream (kind/format/size); creates it if absent. */
  updateStream(name, opts = {}) {
    const stream = this.streams.get(name);
    if (!stream) return this.setStream(name, opts);
    stream.update(opts);
    this._emitSystemEvent?.("stream.updated", { name, kind: stream.kind });
    return stream;
  }

  deleteStream(name) {
    const stream = this.streams.get(name);
    if (!stream) return false;
    stream.destroy();
    this.streams.delete(name);
    this._emitSystemEvent?.("stream.removed", { name });
    return true;
  }

  /**
   * Feed data into a stream. `source` is an ImageBitmap / video source (IMAGE/
   * WEBCAM) or a Float32Array (OSC). Auto-creates the stream if missing so the
   * app can feed-then-configure. Returns true on success.
   */
  setStreamData(name, source, opts = {}) {
    if (!this._inputEnabled) {
      this._warnDisabled("Input streams", "_inputWarned");
      return false;
    }
    let stream = this.streams.get(name);
    if (!stream) stream = this.setStream(name, opts);
    if (!stream) return false;
    const ok = stream.setData(source, opts);
    if (ok) this._emitSystemEvent?.("stream.data", { name, dims: stream.getDims() });
    return ok;
  }

  /**
   * Convenience image loader: fetch a URL/path, decode to an ImageBitmap, and
   * feed it into an IMAGE stream. Async. Used for tests (e.g. inputTest.png)
   * and simple loads; a host may also decode itself and call setStreamData.
   */
  async loadStreamImage(name, url, opts = {}) {
    if (typeof fetch !== "function" || typeof createImageBitmap !== "function") {
      console.warn(`[Utomata] loadStreamImage: fetch/createImageBitmap unavailable in this environment.`);
      return false;
    }
    try {
      const res = await fetch(url);
      const blob = await res.blob();
      const bitmap = await createImageBitmap(blob);
      if (!this.streams.get(name)) this.setStream(name, { kind: STREAM_KIND.IMAGE, ...opts });
      return this.setStreamData(name, bitmap, opts);
    } catch (err) {
      console.warn(`[Utomata] loadStreamImage("${name}", "${url}") failed —`, err?.message || err);
      return false;
    }
  }

  /**
   * Bind a live image-like source (HTMLVideoElement, canvas, OffscreenCanvas)
   * to a stream; the engine uploads each new frame from tick(). null detaches.
   * Creates the stream (kind WEBCAM) if absent. Returns the DataStream or null.
   */
  setStreamSource(name, source, opts = {}) {
    if (!this._inputEnabled) {
      this._warnDisabled("Input streams", "_inputWarned");
      return null;
    }
    let stream = this.streams.get(name);
    if (!stream && !source) return null;
    if (!stream) stream = this.setStream(name, { kind: STREAM_KIND.WEBCAM, ...opts });
    if (!stream) return null;
    stream.setSource(source, opts._media ?? null);
    this._emitSystemEvent?.("stream.source", { name, live: !!source });
    return stream;
  }

  /**
   * Open a camera into a WEBCAM stream and keep it live. The stream is
   * registered synchronously (before the first await), so a compile issued
   * right after this call already binds it; it samples black until the first
   * frame. Resolves to { name, width, height, deviceId, video }. Rejects with
   * the browser's own error (NotAllowedError, NotFoundError, …) so the page can
   * tell the viewer why; the stream then stays registered and black.
   * The camera is released by deleteStream(name), a replacing setStream, or
   * destroy().
   * @param {string} name
   * @param {{ deviceId?: string, width?: number, height?: number,
   *           facingMode?: string }} [opts]
   */
  async openWebcam(name, opts = {}) {
    if (!name) throw new Error("openWebcam: a stream name is required.");
    if (!this._inputEnabled) {
      this._warnDisabled("Input streams", "_inputWarned");
      throw new Error("openWebcam: input streams are disabled (setInputEnabled(false)).");
    }
    const md = globalThis.navigator?.mediaDevices;
    if (typeof md?.getUserMedia !== "function" || typeof document === "undefined") {
      throw new Error(
        "openWebcam: no camera API here. It needs a page (not a worker or Node) " +
        "served over https:// or from localhost."
      );
    }

    // Reuse a stream registered before compile (keeps its texture and every
    // bind group built on it); otherwise register one now.
    let stream = this.streams.get(name);
    if (!stream) stream = this.setStream(name, { kind: STREAM_KIND.WEBCAM });
    else if (stream.kind !== STREAM_KIND.WEBCAM) stream = this.updateStream(name, { kind: STREAM_KIND.WEBCAM });

    const video = {};
    if (opts.deviceId) video.deviceId = { exact: opts.deviceId };
    if (opts.facingMode) video.facingMode = opts.facingMode;
    if (opts.width) video.width = { ideal: opts.width };
    if (opts.height) video.height = { ideal: opts.height };

    const media = await md.getUserMedia({
      audio: false,
      video: Object.keys(video).length ? video : true,
    });

    // The stream may have been replaced or deleted while the prompt was up.
    if (this._destroyed || this.streams.get(name) !== stream) {
      media.getTracks().forEach((t) => t.stop());
      throw new Error(`openWebcam("${name}"): the stream was removed before the camera opened.`);
    }

    const el = document.createElement("video");
    el.muted = true;
    el.playsInline = true;
    el.setAttribute("playsinline", "");
    el.srcObject = media;
    // Not awaited: play() settles only once a frame arrives, and a camera
    // that is slow to deliver must not hang this call. pumpLive() waits for
    // readyState >= 2 on its own.
    el.play()?.catch?.(() => { });

    this.setStreamSource(name, el, { _media: media });
    const s = media.getVideoTracks()[0]?.getSettings?.() || {};
    return {
      name,
      width: s.width || el.videoWidth || 0,
      height: s.height || el.videoHeight || 0,
      deviceId: s.deviceId || null,
      video: el,
    };
  }

  // Utomata.js
  getFieldForLookup(name) {
    // No name at all → default
    if (!name) {
      return this.fields?.get(DEFAULT_FIELD_NAME) ?? null;
    }

    // Direct
    const direct = this.fields?.get(name);
    if (direct) return direct;

    // Input streams resolve as read-only, field-shaped deps (so the kernel's
    // compile-time dependency metadata — mode/dims/etc. — is taken from the
    // stream, and the runtime binds the stream's texture). Keeps the two
    // resolution paths (compile vs bind) consistent.
    const stream = this.streams?.get(name);
    if (stream) return stream;

    // Fallback
    const def = this.fields?.get(DEFAULT_FIELD_NAME);
    if (!def) {
      this._warnLookup(
        `[Utomata] getFieldForLookup: missing '${name}' and no #${DEFAULT_FIELD_NAME}.`
      );
      return null;
    }

    this._warnLookup(
      `[Utomata] getFieldForLookup: missing '${name}', using #${DEFAULT_FIELD_NAME} instead.`
    );
    return def;
  }

  /**
   * Called by Field when its texture backing changes (e.g. resize).
   * Inform all formations that sample that field so they can rebuild
   * their texture bind groups.
   */
  onFieldResized(fieldName) {
    if (!this.formations) return;

    for (const formation of this.formations.values?.() ?? this.formations) {
      if (
        formation &&
        typeof formation.markFieldTexturesDirty === "function"
      ) {
        formation.markFieldTexturesDirty(fieldName);
      }
    }
  }


  _retireField(field) {
    if (!field) return;

    field.retireForDeferredDestroy?.();

    this._retiredFields.push({
      field,
      framesLeft: 10,
    });
  }

  _collectRetiredFields() {
    if (!this._retiredFields || this._retiredFields.length === 0) return;

    const keep = [];

    for (const rec of this._retiredFields) {
      rec.framesLeft -= 1;

      if (rec.framesLeft <= 0) {
        rec.field.destroy?.();
      } else {
        keep.push(rec);
      }
    }

    this._retiredFields = keep;
  }

  // =========================================================
  // FORMATIONS
  // =========================================================

  setFormation(name, spec) {

    if (typeof name !== "string" || !name) {
      throw new Error(`Formation name must be a non-empty string`);
    }

    const cfg = spec || {};
    const existing = this.formations.get(name);

    if (existing && typeof existing.update === "function") {
      existing.update(cfg);
      this._emitFormationChanged("updated", name, spec);
      this._scheduleSampledFlagsRefresh();
      return existing;
    }

    const formation = new Formation(this, name, cfg);
    this.formations.set(name, formation);

    this._emitFormationChanged("created", name, spec);
    this._scheduleSampledFlagsRefresh();

    return formation;
  }

  getFormation(name) {
    return this.formations.get(name) ?? null;
  }

  listFormations() {
    return Array.from(this.formations.values());
  }

  deleteFormation(name) {
    const f = this.formations.get(name);
    if (f && typeof f.destroy === "function") {
      f.destroy();
    }

    const existed = this.formations.delete(name);

    if (!existed) return false;

    // 5) Notify structural listeners.
    this._emitFormationChanged("removed", name, existed);

    this._scheduleSampledFlagsRefresh();

    return true;
  }


  // =========================================================
  // VIEWPORTS
  // =========================================================


  setViewport(name, spec = {}) {
    if (typeof name !== "string" || !name) {
      throw new Error(`Viewport name must be a non-empty string`);
    }

    const cfg = spec.program || spec || {};
    const existing = this.viewports.get(name);

    if (existing && typeof existing.update === "function") {
      const controlled = this.renderer?.getControlViewport?.() === name;

      existing.update(cfg, { resetHome: true });
      this._scheduleSampledFlagsRefresh();
      existing.setViewportProps?.(cfg.props || {});

      if (controlled) {
        this.renderer?.activeController?.syncFromViewport?.();
        existing.emitCameraState?.();
      }

      this._emitViewportChanged("updated", name);
      return existing;
    }

    const viewport = new VUport(this, name, cfg);
    this.viewports.set(name, viewport);
    this._scheduleSampledFlagsRefresh();

    this._emitViewportChanged("created", name);

    return viewport;
  }

  listViewports({ includeInternal = true } = {}) {
    const all = Array.from(this.viewports.values());
    return includeInternal ? all : all.filter((v) => !v.internal);
  }

  getViewport(name = DEFAULT_VIEWPORT_NAME) {
    return this.viewports.get(name) || null;
  }

  getViewportForLookup(name = DEFAULT_VIEWPORT_NAME) {
    const requestedName = name || DEFAULT_VIEWPORT_NAME;
    const direct = this.viewports.get(requestedName);
    if (direct) return direct;

    const fallback = this.viewports.get(DEFAULT_VIEWPORT_NAME);
    if (fallback) {
      this._warnLookup(
        `[Utomata] getViewportForLookup: missing '^${requestedName}', using ^${DEFAULT_VIEWPORT_NAME} instead.`
      );
      return fallback;
    }

    this._warnLookup(
      `[Utomata] getViewportForLookup: missing '^${requestedName}' and no ^${DEFAULT_VIEWPORT_NAME} viewport.`
    );
    return null;
  }

  // Create a viewport if it is missing; merge props into it.
  ensureViewport(name, props = null) {
    let vp = this.viewports.get(name);

    if (!vp) {
      vp = new VUport(this, name);
      this.viewports.set(name, vp);
      this._emitViewportChanged("created", name);
    }

    if (props) {
      if (typeof vp.setViewportProps === "function") {
        vp.setViewportProps(props);
      } else {
        vp.props = {
          ...(vp.props || {}),
          ...props,
        };
      }

      this._emitViewportChanged("updated", name);
    }

    return vp;
  }

  deleteViewport(name) {
    const vp = this.viewports.get(name);
    if (vp?.internal) {
      console.warn(`[Utomata] deleteViewport: '${name}' is a reserved internal viewport; ignoring.`);
      return false;
    }
    const wasCanvasViewport = name !== DEFAULT_VIEWPORT_NAME && this.getCanvasViewport?.() === name;
    const f = this.viewports.get(name);
    if (f && typeof f.destroy === "function") {
      f.destroy();
    }

    const existed = this.viewports.delete(name);
    if (!existed) return false;
    this._scheduleSampledFlagsRefresh();

    if (wasCanvasViewport) {
      this.renderer?.setCanvasViewport?.(DEFAULT_VIEWPORT_NAME, {
        previous: name,
        force: true,
      });
    }
    this.renderer?.releaseControl?.(name);

    this._emitViewportChanged("removed", name);

    return true;
  }


  // =========================================================
  // TRIGGERS
  // =========================================================

  setTrigger(name, spec) {
    if (typeof name !== "string" || !name) {
      throw new Error(`Trigger name must be a non-empty string`);
    }

    const def = spec || {};
    this.triggers.set(name, def);

    if (this.scheduler && typeof this.scheduler.onTriggerChanged === "function") {
      this.scheduler.onTriggerChanged(name, def);
    }

    return def;
  }

  getTrigger(name) {
    return this.triggers.get(name) || null;
  }

  listTriggers() {
    return Array.from(this.triggers.entries()).map(([name, def]) => ({
      name,
      def,
      enabled: this.scheduler
        ? this.scheduler.isTriggerEnabled(name)
        : true,
    }));
  }

  deleteTrigger(name) {
    const existed = this.triggers.delete(name);

    if (this.scheduler && typeof this.scheduler.onTriggerDeleted === "function") {
      this.scheduler.onTriggerDeleted(name);
    }

    return existed;
  }

  enableTrigger(name) {
    if (this.scheduler && typeof this.scheduler.enableTrigger === "function") {
      this.scheduler.enableTrigger(name);
    }
  }

  disableTrigger(name) {
    if (this.scheduler && typeof this.scheduler.disableTrigger === "function") {
      this.scheduler.disableTrigger(name);
    }
  }


  // =========================================================
  // UNIFORMS (from compiler)
  // =========================================================

  _applyCompiledUniformDef(name, def) {
    if (!def) return;

    // Compiler gives { kind, name, src, start, end, value: [x,y,z] }
    const v = def.value;

    if (!Array.isArray(v)) {
      console.warn(`[UtoCompiler] Uniform '${name}' has no numeric value; ignoring.`);
      return;
    }

    this.setUniform(name, v);
  }

  setUniform(name, value) {
    const uniformName = UtoParameter.normalizeName(name);

    const existing = this.uniforms.get(uniformName);

    if (existing) {
      existing.set(value);
      this._writeUniformSlot(existing);
    } else {
      const param = new UtoParameter(uniformName, value);
      this.uniforms.set(uniformName, param);
      this._writeUniformSlot(param);
    }

    return this; // chaining
  }

  hasUniform(name) {
    return this.uniforms.has(UtoParameter.normalizeName(name));
  }

  getUniformRecord(name) {
    const u = this.uniforms.get(UtoParameter.normalizeName(name));
    return u ? u.toRecord() : null;
  }

  getUniform(name) {
    const u = this.uniforms.get(UtoParameter.normalizeName(name));
    return u ? u.cpuVec3 : [0, 0, 0];
  }

  getUniformVec3(name) {
    return this.getUniform(name);
  }

  getUniformVec4(name) {
    const u = this.uniforms.get(UtoParameter.normalizeName(name));
    return u ? u.shaderVec4 : [0, 0, 0, 0];
  }

  listUniforms() {
    return Array.from(this.uniforms.values(), (u) => u.toRecord());
  }

  listUniformNames() {
    return [...this.uniforms.keys()];
  }

  deleteUniform(name) {
    const uniformName = UtoParameter.normalizeName(name);
    const existing = this.uniforms.get(uniformName);
    if (!existing) return false;

    this.uniforms.delete(uniformName);
    this._clearUniformSlot(existing.index);
    return true;
  }

  getUniformBinding(name) {
    const u = this.uniforms.get(UtoParameter.normalizeName(name));
    if (u && !this._isUniformIndex(u.index)) {
      u.index = this._allocateUniformIndex();
      this._writeUniformSlot(u);
    }
    return u ? { name: u.name, index: u.index, version: u.version } : null;
  }

  getUniformBindings(names = []) {
    const out = [];
    const seen = new Set();
    for (const rawName of names || []) {
      const name = UtoParameter.normalizeName(rawName);
      if (seen.has(name)) continue;
      seen.add(name);
      const binding = this.getUniformBinding(name);
      if (binding) out.push(binding);
    }
    return out;
  }

  getUniformCapacity() {
    return UTO_PARAMETER_CAPACITY;
  }

  getUniformBuffer() {
    return this._uniformBuffer;
  }

  ensureUniformBuffer() {
    if (!this.device) return null;

    if (!this._uniformBuffer) {
      this._uniformBuffer = this.device.createBuffer({
        label: "Utomata global parameters",
        size: UTO_PARAMETER_BUFFER_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._uniformDirtySlots = new Set(
        Array.from({ length: UTO_PARAMETER_CAPACITY }, (_, i) => i)
      );
    }

    return this._uniformBuffer;
  }

  syncUniformBuffer() {
    const buffer = this.ensureUniformBuffer();
    if (!buffer || !this.queue || this._uniformDirtySlots.size === 0) return buffer;

    for (const index of this._uniformDirtySlots) {
      if (!this._isUniformIndex(index)) continue;
      const offset = index * UTO_PARAMETER_VEC4_BYTES;
      const slice = this._uniformPacking.subarray(index * 4, index * 4 + 4);
      this.queue.writeBuffer(buffer, offset, slice.buffer, slice.byteOffset, UTO_PARAMETER_VEC4_BYTES);
    }

    this._uniformDirtySlots.clear();
    return buffer;
  }

  _allocateUniformIndex() {
    if (this._uniformNextIndex >= UTO_PARAMETER_CAPACITY) {
      throw new Error(
        `Uniform capacity exceeded (${UTO_PARAMETER_CAPACITY}). Use fields/textures or another data API for larger parameter sets.`
      );
    }

    return this._uniformNextIndex++;
  }

  _writeUniformSlot(param) {
    if (!param || !this._isUniformIndex(param.index)) return;

    const base = param.index * 4;
    this._uniformPacking[base + 0] = Number(param.value[0] ?? 0);
    this._uniformPacking[base + 1] = Number(param.value[1] ?? 0);
    this._uniformPacking[base + 2] = Number(param.value[2] ?? 0);
    this._uniformPacking[base + 3] = 0;
    this._uniformDirtySlots.add(param.index);
  }

  _clearUniformSlot(index) {
    if (!this._isUniformIndex(index)) return;

    const base = index * 4;
    this._uniformPacking[base + 0] = 0;
    this._uniformPacking[base + 1] = 0;
    this._uniformPacking[base + 2] = 0;
    this._uniformPacking[base + 3] = 0;
    this._uniformDirtySlots.add(index);
  }

  _isUniformIndex(index) {
    return Number.isInteger(index) && index >= 0 && index < UTO_PARAMETER_CAPACITY;
  }


  // =========================================================
  // Output channels (bindings)
  // =========================================================
  //
  // An output is a named output channel that the DSL refers to via
  // emit(#field, key). The lib owns readback + encoding + timing; the client
  // (app / CLI / page) owns what to do with the bytes, supplied as `onData`.
  // Stored in a Map keyed by name, mirroring fields / uniforms conventions.
  //
  // options:
  //   format   "PNG" | "TXT" | "RAW" | "JSONL"   (how the lib encodes)
  //   onData   (payload) => void|Promise          client data sink
  //   ...rest  passed through to the encoder (mapping/min/max/normalized,
  //            targetKey for jsonl, sample defaults, etc.)

  setOutput(key, options = {}) {
    if (typeof key !== "string" || !key) {
      throw new Error(`[Utomata] output key must be a non-empty string, got ${typeof key}`);
    }

    const { format = "PNG", onData, ...rest } = options || {};
    const existing = this.outputChannels.get(key);

    this.outputChannels.set(key, {
      key,
      format: String(format).toUpperCase(),
      // Keep an earlier callback if this update omits one (lets a host set the
      // format and the sink in separate calls).
      onData: typeof onData === "function" ? onData : (existing?.onData ?? null),
      options: { ...rest },
      version: existing ? existing.version + 1 : 1,
    });

    return this; // chaining
  }

  getOutput(key) {
    return this.outputChannels.get(key) ?? null;
  }

  listOutputs() {
    const out = [];
    for (const [key, ch] of this.outputChannels.entries()) {
      out.push({ key, format: ch.format, hasSink: !!ch.onData, version: ch.version });
    }
    return out;
  }

  deleteOutput(key) {
    return this.outputChannels.delete(key);
  }

  /**
   * Execute an output now: read back + encode `source` per the channel's
   * format, hand the payload to the channel's onData sink, and emit a
   * lightweight `output.emit` system event. Called by the DSL emit() firing (later)
   * and by clients/tests today. `runtimeOpts` overrides channel options (e.g.
   * sample coords from emit(#A[x,y], key)).
   *
   * @returns {Promise<object|null>} the encoded payload, or null on failure.
   */
  /**
   * Settle every field's kernel: START any pending rebuild, then await it, and
   * repeat until nothing is dirty. Lets a client (the batch runner) guarantee a
   * recompile (e.g. from a DSL next()) is LIVE before the simulation continues,
   * instead of running the superseded kernel for a few ticks.
   *
   * Starting the build here is the load-bearing part. A live field's rebuild is
   * normally kicked LAZILY — the scheduler retries every tick and calls
   * compileAsync() from FieldRuntime._encodeKernelOnce. Right after a compile()
   * no build is in flight yet, so merely awaiting `_compilePromise` would
   * await nothing and return immediately. Worse, an invalidated
   * kernel keeps its previous `pipeline` object (supersession), so those ticks
   * don't stall — they silently execute the OLD program.
   *
   * Loops because a build can be superseded mid-flight by a newer candidate,
   * which leaves the kernel dirty again once its promise resolves. Bounded so a
   * pathological invalidation cycle can't hang the caller. Kernels that failed
   * are marked clean and cached as rejected, so they are not retried here.
   */
  /**
   * Resolves once the load-time baseline SET has run — i.e. every kernel has
   * compiled and all fields have been seeded together. Resolves immediately
   * when nothing is pending (no compile in flight, or a program with no
   * fields at all).
   *
   * The scheduler waits on this before letting the clock advance, so the
   * global step can never run ahead of the fields during warm-up.
   */
  async whenBaselineReady() {
    if (this._baselineReady) await this._baselineReady;
  }

  /** True while a load-time baseline SET is still pending. */
  isBaselinePending() {
    return !!this._baselineReady;
  }

  async whenCompiled() {
    const MAX_ROUNDS = 8;

    for (let round = 0; round < MAX_ROUNDS; round++) {
      const ps = [];

      for (const f of this.fields.values()) {
        const kernel = f?._kernel;
        if (!kernel) continue;

        if (kernel._kernelDirty && !kernel._compilePromise) {
          kernel.compileAsync();
        }
        if (kernel._compilePromise) ps.push(kernel._compilePromise);
      }

      // Formations too: a field can read a viewport that draws them.
      for (const f of this.formations?.values?.() ?? []) {
        if (!this.device) break;
        for (const outputs of ["color", ...this.viewportOutputs()]) {
          f.ensurePipeline(this.device, this.presentationFormat || "bgra8unorm", outputs);
        }
        if (f.compilePromise) ps.push(f.compilePromise);
      }

      for (const vp of this.viewports?.values?.() ?? []) {
        vp.program?.ensure();
        if (vp.program?.promise) ps.push(vp.program.promise);
      }

      if (ps.length === 0) return;

      await Promise.allSettled(ps);
    }

    console.warn(
      `[Utomata] whenCompiled: still compiling after ${MAX_ROUNDS} rounds; continuing anyway.`
    );
  }

  /**
   * Enable or disable output (DSL emit(), u.emit(), u.read()).
   * When disabled, those become a one-time console warning + no-op. For
   * pages with nowhere to put readback or file output.
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setOutputEnabled(enabled) {
    this._outputEnabled = !!enabled;
    if (this._outputEnabled) this._outputWarned = false;
    return this._outputEnabled;
  }

  /** Whether output is enabled (default true). */
  getOutputEnabled() {
    return this._outputEnabled;
  }

  /** One-shot console warning when a disabled subsystem is used. */
  _warnDisabled(subsystem, flagKey) {
    if (this[flagKey]) return;
    this[flagKey] = true;
    console.warn(`[Utomata] ${subsystem} is disabled in this scene.`);
  }

  /**
   * Keyless diagnostic read: read `source` as text and emit it as an `output.text`
   * system event. Backs DSL `emit(#A[0,0])` (no output key) — the only form
   * usable in an embedded player, since capsules carry no channel bindings.
   *
   * Emits ONLY the event; nothing is written to the console here. Hosts that
   * want visible output subscribe to "output.text". Returns the payload, or null if output is disabled
   * or the read failed.
   *
   * With coords → a single cell's value. Without → a summary line only (dims,
   * step, mode), never a whole-field dump: a keyless emit is a diagnostic print,
   * and full-field data belongs on a real output channel.
   *
   * @param {string} source  field ref, e.g. "#A"
   * @param {{x:number,y?:number,z?:number}|null} [coords]
   * @returns {Promise<object|null>}
   */
  async emitText(source, coords = null, component = null) {
    const [event] = await this.emitBatch([{ key: null, source, coords, component }]);
    return event;
  }

  async emit(key, source, runtimeOpts = {}) {
    if (!this._outputEnabled) {
      this._warnDisabled("Output", "_outputWarned");
      return null;
    }

    const job = this._logJob({ key, source, options: runtimeOpts });
    if (!job) return null;

    this.reader ??= new UtoReader(this);
    const [result] = await this.reader.produceMany([job.request]);
    return this._deliverOutput(job, result);
  }

  /**
   * Several reads in ONE GPU round trip: every read is recorded into one
   * encoder, submitted once, and the buffers are mapped together. Delivery
   * then runs in the given order, exactly as one-at-a-time calls would:
   * each keyed entry's onData is awaited, then its `output.emit` event, before
   * the next entry's. Used by the scheduler for the consecutive emit()s of a
   * trigger.
   *
   * What batching changes: every read happens before the first onData. So
   * an onData that changes a binding (or a field) cannot affect a later read
   * of the same batch — it reads the state as it was when the batch began,
   * which is also the state the trigger fired on.
   *
   * Entry: { key, source, coords?, component?, options? }. key null → a
   * keyless `output.text` read. Returns one result per entry: the enriched
   * payload (or an array of them, one per plane, for a whole volume), the
   * output.text event, or null (output disabled, unknown binding or field).
   *
   * @param {Array<object>} entries
   * @returns {Promise<Array<object|object[]|null>>}
   */
  async emitBatch(entries) {
    if (!this._outputEnabled) {
      this._warnDisabled("Output", "_outputWarned");
      return entries.map(() => null);
    }

    this.reader ??= new UtoReader(this);

    const jobs = entries.map((entry) => this._logJob(entry));
    const live = jobs.filter(Boolean);
    const results = await this.reader.produceMany(live.map((job) => job.request));
    live.forEach((job, i) => { job.result = results[i]; });

    const out = [];
    for (const job of jobs) {
      out.push(job ? await this._deliverOutput(job, job.result) : null);
    }
    return out;
  }

  /** Resolve one entry into a read request (null: unknown binding). */
  _logJob({ key = null, source, coords = null, component = null, options = null }) {
    // A keyless emit without coordinates is a summary line, not a whole read.
    const fromCoords = key == null && !coords ? {} : emitCoordsOptions(coords);
    const opts = { ...(options ?? fromCoords) };
    if (component) opts.component = component;

    if (key == null) {
      return { key: null, source, coords, component, request: { source, format: "TXT", options: opts } };
    }

    const ch = this.outputChannels.get(key);
    if (!ch) {
      console.warn(`[Utomata] emit: unknown output "${key}"`);
      return null;
    }

    return {
      key,
      ch,
      source,
      request: { source, format: ch.format, options: { ...ch.options, ...opts } },
    };
  }

  /** Hand a read result to its sink: onData + output.emit, or a output.text event. */
  async _deliverOutput(job, result) {
    if (!result) return null;

    // globalStep = the scheduler's tick at read time (monotonic across field
    // resets), so clients can name outputs by global step instead of the
    // field's own step (which resets). Matches the trigger global-step value.
    const globalStep = this.scheduler?.tick ?? null;

    if (job.key == null) {
      const payload = result;
      const { coords, component } = job;
      const values = coords ? (payload.samples?.[0]?.value ?? null) : null;
      const at = coords ? [coords.x, coords.y, coords.z].filter((v) => v !== undefined).join(",") : "";
      const dims = [payload.width, payload.height, payload.depth > 1 ? payload.depth : null].filter((v) => v != null).join("x");

      // Preformatted so every host renders a keyless emit identically.
      const text = coords
        ? `#${payload.field}[${at}]${component ? `.${component}` : ""} step ${payload.step} → ${formatCellValue(values)}`
        : `#${payload.field} ${dims} ${payload.mode} step ${payload.step}`;

      const event = {
        text,
        field: payload.field,
        coords: coords ? { ...coords } : null,
        value: values,
        step: payload.step,
        globalStep,
      };

      this._emitSystemEvent?.("output.text", event, { source: "Utomata.emitText" });
      return event;
    }

    const { ch } = job;
    const delivered = [];
    for (const payload of [result].flat()) {
      const enriched = {
        key: ch.key,
        format: ch.format,
        source: job.source,
        globalStep,
        ...payload,
      };

      if (typeof ch.onData === "function") {
        await ch.onData(enriched);
      }

      // Lightweight signal for observers (no heavy data on the event).
      const signal = { key: ch.key, format: ch.format, field: enriched.field, step: enriched.step };
      if (enriched.z != null) signal.z = enriched.z;
      this._emitSystemEvent?.("output.emit", signal, { source: "Utomata.emit" });

      delivered.push(enriched);
    }

    return Array.isArray(result) ? delivered : delivered[0];
  }


  // =========================================================
  // Renderer
  // =========================================================


  setRendering(flag = null) {
    if (flag === null) {
      this.renderEnabled = !this.renderEnabled;
    } else {
      this.renderEnabled = Boolean(flag);
    }
  }

  getRendering() {
    return this.renderEnabled;
  }


  setRenderer(renderer) {
    this.renderer = renderer;

    if (renderer instanceof VUtomata) {
      this.vuRenderer = renderer;
    }

    if (
      this._pendingFpsListeners &&
      typeof renderer?.onFpsUpdate === "function"
    ) {
      for (const cb of this._pendingFpsListeners) {
        renderer.onFpsUpdate(cb);
      }

      this._pendingFpsListeners.clear();
    }

    return renderer;
  }

  /**
   * Set global render settings for the active renderer (if any), and remember
   * them so they can be applied when a renderer is created later (e.g. inside
   * start()).
   */
  setRenderSettings(opts) {
    if (!opts) return this;

    this._pendingRenderSettings = {
      ...(this._pendingRenderSettings || {}),
      ...opts,
    };

    if (this.renderer && typeof this.renderer.setSettings === "function") {
      this.renderer.setSettings(this._pendingRenderSettings);
    }

    return this;
  }



  // =========================================================
  // IMAGE EXPORT
  // =========================================================


  async read(source, encoding = "TXT", options = {}) {
    if (!this._outputEnabled) {
      this._warnDisabled("Output", "_outputWarned");
      return null;
    }

    if (!this.reader) {
      this.reader = new UtoReader(this);
    }

    return await this.reader.read(source, encoding, options);
  }

  /**
   * One-shot export thumbnail: render the CURRENT canvas viewport into the
   * internal #thumbnail field (256x256x1, injected with the system defaults,
   * never scheduler-stepped) and return the reader's PNG payload
   * ({ blob, ... }) without downloading. Pure orchestration of existing
   * machinery:
   *
   *   1. Compile the kernel if needed (the scheduler normally does this by
   *      retrying every tick; a one-shot has no retry).
   *   2. Step the field with the scheduler's OWN sequence — encodeStep +
   *      commitStep — so viewport render, run dispatch, step accounting,
   *      ping-pong swap, and present publish all happen exactly as for any
   *      live field. The only capture-specific twist: getViewportForLookup
   *      is instance-shadowed for the duration so the kernel's `^default`
   *      resolves to the requested viewport.
   *   3. Read back through the normal reader PNG path (download:false).
   *
   *   (Two dead ends, do not revisit: swapping kernel.viewportSampleNames —
   *   defeated by the bind-group cache; and raw _encodeKernelOnce — no
   *   publish, and a step-0 dispatch executes the SET frame, so the reader
   *   images an unpublished/black state.)
   *
   * @param {string|null} viewportName  viewport to capture; defaults to the
   *                                    renderer's current canvas viewport.
   * @param {object} options            extra UtoReader PNG options.
   * @returns {Promise<{ blob: Blob }|null>} reader payload, or null if the
   *          thumbnail field is unavailable (e.g. output disabled).
   */
  async captureThumbnail(viewportName = null, options = {}) {
    const field = this.getField?.(THUMBNAIL_FIELD_NAME);
    if (!field || !field._kernel || !field._runtime) {
      console.warn("[Utomata.captureThumbnail] #thumbnail field unavailable.");
      return null;
    }

    const vpName =
      viewportName ||
      this.renderer?.getCanvasViewport?.() ||
      DEFAULT_VIEWPORT_NAME;
    const vp =
      (typeof this.getViewportForLookup === "function"
        ? this.getViewportForLookup(vpName)
        : this.getViewport?.(vpName)) ?? null;
    if (!vp) {
      console.warn(`[Utomata.captureThumbnail] viewport '${vpName}' not found.`);
      return null;
    }

    // Step the field EXACTLY the way the scheduler steps every live field:
    // FieldRuntime.encodeStep (viewport render + run dispatch, with the real
    // step accounting) followed by FieldRuntime.commitStep (ping-pong swap +
    // present publish + step uniform). Nothing hand-rolled: earlier versions
    // re-implemented the dispatch and produced black images twice over —
    // no publish (reader reads the published side), and a step-0 dispatch
    // (WGSL executes the SET frame when sim.step == 0, not the run program).
    const runtime = field._runtime;

    // The thumbnail is never scheduler-stepped, so nothing has compiled its
    // kernel (live fields compile as a side effect of the scheduler retrying
    // every tick). encodeStep would just no-op while the async compile runs.
    await field._kernel.compileAsync();
    if (!field._kernel.pipeline) {
      console.warn("[Utomata.captureThumbnail] thumbnail kernel failed to compile.");
      return null;
    }

    // Skip the WGSL set frame: a never-started field's first dispatch is
    // index 0, which computes `set` (black), not `run`. Marking the field
    // started makes this dispatch index this.step + 1 — the run program.
    if (!runtime._fieldStarted) runtime._fieldStarted = true;

    // Route the kernel's `^default` reference to the requested viewport for
    // the duration of this capture, at the exact seam encodeStep resolves
    // viewport names (getViewportForLookup). Instance shadow over the
    // prototype method; removed in finally.
    if (vpName !== DEFAULT_VIEWPORT_NAME) {
      const proto = Object.getPrototypeOf(this);
      this.getViewportForLookup = (name) =>
        name === DEFAULT_VIEWPORT_NAME
          ? vp
          : proto.getViewportForLookup.call(this, name);
    }

    try {
      const timeSeconds = (performance?.now?.() ?? Date.now()) / 1000;
      // tick 0 satisfies shouldStepOnTick for any rate (tick % rate === 0).
      const tick = 0;
      const encoder = this.device.createCommandEncoder({
        label: "Utomata thumbnail capture",
      });
      runtime.planStep(tick);
      const ok = runtime.encodeStep(encoder, tick, timeSeconds);
      if (!ok) {
        console.warn("[Utomata.captureThumbnail] thumbnail step did not dispatch — no image captured.");
        return null;
      }
      runtime.commitStep(tick, encoder);
      this.queue.submit([encoder.finish()]);
      this._releaseEncoderLeases(encoder);
    } finally {
      delete this.getViewportForLookup;
    }

    return await this.read(`#${THUMBNAIL_FIELD_NAME}`, "PNG", {
      download: false,
      print: false,
      ...options,
    });
  }


  //////////////////////////////
  // SEEDING / RANDOMNESS
  //////////////////////////////

  /**
   * Set the project RNG seed. Mixed as a global salt into every field's
   * random helpers (rand(), LATT noise). Per-call seeds and the field step
   * still layer on top — this only shifts which deterministic world you get.
   *
   * Accepts:
   *   - a number        e.g. 42
   *   - a hex string    e.g. "0xc0ffee"  (also bare numbers like 0xc0ffee)
   *   - a label string  e.g. "lichen-field"  (FNV-1a hashed)
   *
   * The seed is scalar and applied equally to all random channels, so rand(1)
   * remains greyscale while rand(1,2,3) remains full-colour. The default seed
   * 0 is an identity salt: worlds are bit-identical to never calling setSeed.
   *
   * @param {string|number} seed
   * @returns {this}
   */
  setSeed(seed) {
    const scalarSeed = Array.isArray(seed) ? seed[0] : seed;
    this._seed = _seedToU32(scalarSeed ?? 0);
    return this;
  }

  /** Current project seed as a u32 scalar. */
  getSeed() {
    return this._seed >>> 0;
  }

  //////////////////////////////
  // GLOBAL EVENTS / READBACK API
  //////////////////////////////

  _onEvent(mapName, eventName, callback) {
    if (typeof callback !== "function") return () => { };

    if (!this[mapName]) {
      this[mapName] = new Map();
    }

    if (!this[mapName].has(eventName)) {
      this[mapName].set(eventName, new Set());
    }

    const set = this[mapName].get(eventName);
    set.add(callback);

    return () => {
      set.delete(callback);
    };
  }

  _emitEvent(mapName, eventName, payload = {}, ctx = {}) {
    if (!this[mapName]) {
      this[mapName] = new Map();
    }

    const set = this[mapName].get(eventName);
    if (!set) return;

    for (const fn of set) {
      try {
        fn(payload, ctx);
      } catch (err) {
        console.error(`[Utomata] listener error: ${eventName}`, err);
      }
    }
  }

  onSystemEvent(eventName, callback) {
    return this._onEvent("_systemEventListeners", eventName, callback);
  }

  onRendererEvent(eventName, callback) {
    return this._onEvent("_rendererEventListeners", eventName, callback);
  }

  onFrameEvent(eventName, callback) {
    return this._onEvent("_frameEventListeners", eventName, callback);
  }

  _emitSystemEvent(eventName, payload = {}, ctx = {}) {
    this._emitEvent("_systemEventListeners", eventName, payload, {
      source: "Utomata",
      ...ctx,
    });
  }

  // Awaitable lifecycle dispatch: output failures must reach the batch runner.
  // Ordinary UI/frame notifications retain their synchronous dispatch path.
  async _emitSystemEventAsync(eventName, payload = {}, ctx = {}) {
    for (const fn of this._systemEventListeners?.get(eventName) ?? []) {
      await fn(payload, { source: "Utomata", ...ctx });
    }
  }

  _emitRendererEvent(eventName, payload = {}, ctx = {}) {
    this._emitEvent("_rendererEventListeners", eventName, payload, {
      source: "Utomata.renderer",
      ...ctx,
    });
  }

  _emitFrameEvent(eventName, payload = {}, ctx = {}) {
    this._emitEvent("_frameEventListeners", eventName, payload, {
      source: "Utomata.frame",
      ...ctx,
    });
  }

  // Optional compatibility.
  onFpsUpdate(callback) {
    return this.onFrameEvent("frame.fps", callback);
  }


  //////////////////////////////
  // REPORTS
  //////////////////////////////

  getStats() {
    return {
      fields: this.listFieldNames({ includeInternal: false }).length,
      formations: this.formations?.size ?? 0,
      viewports: this.listViewportNames({ includeInternal: false }).length,
      triggers: this.listTriggerNames?.().length ?? 0,
    };
  }

  getSystemReport() {
    return {
      stats: this.getStats(),
      fields: this.listFieldNames(),
      formations: this.listFormationNames(),
      viewports: this.listViewportNames(),
      triggers: this.listTriggerNames(),
      scheduler: this.getSchedulerReport(),
      renderer: this.getRendererReport(),
    };
  }

  emitSystemReport(reason = "manual") {
    const report = this.getSystemReport();

    this._emitSystemEvent("system.report", report, { reason });
    this._emitSystemEvent("system.changed", report, { reason });

    return report;
  }

  listFieldNames({ includeInternal = true } = {}) {
    return this.listFields({ includeInternal }).map((f) => f.name);
  }

  listFormationNames() {
    return this.formations ? [...this.formations.keys()] : [];
  }

  listViewportNames({ includeInternal = true } = {}) {
    return this.listViewports({ includeInternal }).map((v) => v.name);
  }

  listTriggerNames() {
    const triggers = this.triggers || this.scheduler?.triggers;

    if (!triggers) return [];
    if (triggers instanceof Map) return [...triggers.keys()];
    if (Array.isArray(triggers)) return [...triggers];

    return Object.keys(triggers);
  }

  getSchedulerReport() {
    if (!this.scheduler) return { exists: false };

    if (typeof this.scheduler.getReport === "function") {
      return {
        exists: true,
        ...this.scheduler.getReport(),
      };
    }

    return {
      exists: true,
      running: !!this.scheduler.running,
      tick: this.scheduler.tick ?? 0,
      simHz: this.scheduler.simHz,
      maxTicksPerFrame: this.scheduler.maxTicksPerFrame,
      offlineTimeStep: this.scheduler.offlineTimeStep,
    };
  }

  getRendererReport() {
    if (!this.renderer) return { exists: false };

    return {
      exists: true,
      canvasViewport: this.renderer.getCanvasViewport?.() ?? null,
      controlViewport: this.renderer.getControlViewport?.() ?? null,
      controllerMode: this.renderer.controllerMode ?? null,
      running: !!this.renderer._running,
    };
  }


  //////////////////////////////
  // SMALL CONVENIENCE ACCESSORS
  //////////////////////////////

  getCanvasViewport() {
    return this.renderer?.getCanvasViewport?.() ?? null;
  }

  getControlViewport() {
    return this.renderer?.getControlViewport?.() ?? null;
  }

  getActiveCanvasViewport() {
    const name = this.getCanvasViewport();
    return name ? this.getViewport(name) : null;
  }

  //////////////////////////////
  // STRUCTURAL EVENT HELPERS
  //////////////////////////////

  _emitFieldChanged(kind, name, field = null) {
    const payload = {
      kind,
      name,
      fields: this.listFieldNames(),
      stats: this.getStats(),
      field,
    };

    this._emitSystemEvent(`field.${kind}`, payload);
    this._emitSystemEvent("fields.changed", payload);
    this._emitSystemEvent("system.stats", payload.stats);
  }

  _emitFormationChanged(kind, name, formation = null) {
    const payload = {
      kind,
      name,
      formations: this.listFormationNames(),
      stats: this.getStats(),
      formation,
    };

    this._emitSystemEvent(`formation.${kind}`, payload);
    this._emitSystemEvent("formations.changed", payload);
    this._emitSystemEvent("system.stats", payload.stats);
  }

  _emitViewportChanged(kind, name, viewport = null) {
    const payload = {
      kind,
      name,
      viewports: this.listViewportNames(),
      stats: this.getStats(),
      viewport,
    };

    this._emitSystemEvent(`viewport.${kind}`, payload);
    this._emitSystemEvent("viewports.changed", payload);
    this._emitSystemEvent("system.stats", payload.stats);
  }




  /**
   * Submit `encoder` and report GPU errors. The submission itself happens
   * before this returns, so GPU work keeps the order of the calls; only the
   * verdict is awaited. @returns {Promise<boolean>} whether it was accepted
   */
  async _submitCommandEncoderSafely(encoder, { label = "command encoder", source = "Utomata" } = {}) {
    const { device, queue } = this;   // destroy() clears both during the waits
    if (!encoder || !device) return false;

    // Run `fn` in an error scope of its own; no wait between push and pop.
    const scoped = (fn) => {
      device.pushErrorScope("validation");
      let thrown = null;
      try { fn(); } catch (err) { thrown = err; }
      return { thrown, verdict: device.popErrorScope() };
    };

    let commandBuffer = null;
    const phases = [
      ["webgpu-command-encoding", "commandEncoder.finish", "command encoding", scoped(() => { commandBuffer = encoder.finish(); })],
    ];
    if (commandBuffer) {
      phases.push(["webgpu-submit", "queue.submit", "submit", scoped(() => queue.submit([commandBuffer]))]);
    }
    // Submitted or rejected, the encoder's recorded commands are settled:
    // per-render resources leased to it can be reused.
    this._releaseEncoderLeases(encoder);

    const verdicts = await Promise.all(phases.map(([, , , { verdict }]) => verdict.catch(() => null)));

    for (let i = 0; i < phases.length; i++) {
      const [kind, phase, what, { thrown }] = phases[i];
      const error = thrown ?? verdicts[i];
      if (!error) continue;
      if (this._destroyed) return false;

      const message = error.message || String(error);
      const payload = {
        kind,
        severity: "error",
        phase,
        label,
        message,
        ...(thrown ? { stack: thrown.stack } : { errorType: error.constructor?.name || "GPUValidationError" }),
        secondary: this._isSecondaryWebGPUError?.(message) ?? false,
      };
      this._emitSystemEvent?.("gpu.diagnostic", payload, { source });
      const log = payload.secondary ? console.debug : console.warn;
      log(`[Utomata] ${label} ${what} ${thrown ? "failed" : "rejected"}: ${message}`, payload);
      return false;   // a bad encoding makes the submit fail too: one report
    }

    return true;
  }

}


// --- Device request ------------------------------------------------------
// What utomata asks of a GPUDevice. WebGPU hands out conservative default
// limits (8192-texel textures, 256 MiB buffers) regardless of hardware; raise
// the few that gate large fields to the adapter's own maximums (requesting
// exactly the adapter max can never fail). Optional features, when offered:
//   timestamp-query     — GPU pass timing
//   float32-filterable  — lets another library LINEARLY filter a float field
export function utomataDeviceDescriptor(adapter) {
  const lim = adapter?.limits || {};
  const requiredLimits = {};
  for (const key of ["maxTextureDimension2D", "maxTextureDimension3D", "maxBufferSize", "maxStorageBufferBindingSize"]) {
    const v = lim[key];
    if (typeof v === "number" && Number.isFinite(v)) requiredLimits[key] = v;
  }
  const requiredFeatures = ["timestamp-query", "float32-filterable"]
    .filter((f) => adapter?.features?.has?.(f));
  return { requiredLimits, requiredFeatures, label: "utomata" };
}

/** A GPUDevice configured the way utomata wants it, for a host to share. */
export async function requestUtomataDevice({ adapter = null, powerPreference } = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!adapter && !gpu) throw new Error("WebGPU not supported in this environment.");
  const a = adapter ?? (await gpu.requestAdapter(powerPreference ? { powerPreference } : undefined));
  if (!a) throw new Error("Failed to get GPU adapter.");
  return a.requestDevice(utomataDeviceDescriptor(a));
}

// --- Keyless emit formatting -------------------------------------------------
// Render a sampled cell ([r,g,b,a]) for a `output.text` line. Trailing alpha is
// dropped when it is the opaque default, so the common RGB case reads clean.
// Values are fixed to 4 decimals: enough to see a simulation move, short
// enough that a per-tick read stays scannable.
/**
 * Read options for DSL emit() coordinates: a cell at [x], [x, y] or [x, y, z]
 * (normalized, like every coordinate in the language), or the whole field.
 */
function emitCoordsOptions(coords) {
  if (!coords) return { fullField: true };
  const opts = { x: coords.x, normalized: true };
  if (coords.y !== undefined) opts.y = coords.y;
  if (coords.z !== undefined) opts.z = coords.z;
  return opts;
}

function formatCellValue(value) {
  if (typeof value === "number") return Number.isFinite(value) ? value.toFixed(4) : String(value);
  if (!Array.isArray(value)) return "null";

  const parts = value.map((v) => (Number.isFinite(v) ? Number(v).toFixed(4) : String(v)));
  if (parts.length === 4 && value[3] === 1) parts.pop();

  return parts.join(", ");
}

// --- Seed helpers ----------------------------------------------------------
// Resolve a seed input (number, hex string, or label) to a u32 base value.
function _seedToU32(value) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return (value >>> 0);
  }
  if (typeof value === "string") {
    const s = value.trim();
    // Numeric / hex string ("0xc0ffee", "42") -> parse directly.
    if (/^[+-]?(0x[0-9a-f]+|\d+)$/i.test(s)) {
      return (Number(s) >>> 0);
    }
    // Arbitrary label -> FNV-1a (32-bit).
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0);
  }
  return 0;
}
