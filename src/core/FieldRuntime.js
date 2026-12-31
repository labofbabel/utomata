/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FieldRuntime.js
// ============================================================================
// One of three classes that make up a Field. Owns all GPU resources and the
// per-tick dispatch path: textures (state + viewport),
// uniform buffers, bind groups, and the compute pass encoding for set() and
// encodeStep().
//
// Reads compiled outputs from `this.field._kernel` (pipeline, bindingLayout,
// dependencies, viewportSampleNames, workgroup sizes).
// Reads field params (size/mode/scale/program/etc.) via `this.field`.
//
// Does not compile, emit WGSL, or own the compile state machine. Those live
// on FieldKernel.
// ============================================================================

import { COLOR, OUTPUT_FORMATS, outputsByViewport } from "../render/viewportOutputs.js";
import { viewId, viewKeyFor } from "./viewKey.js";
import { textureKind, viewOfKind, constantView } from "./depTextures.js";
import { DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";

const FIELD_PHASE_SET = 0;
const FIELD_PHASE_RUN = 1;

export class FieldRuntime {

  /**
   * @param {import('./Field.js').Field} field - parent facade.
   */
  constructor(field) {
    this.field = field;

    // ---- step uniforms ------------------------------------------------------
    // Uniform writes land before a submitted encoder runs, so each dispatch in
    // an encoder needs a buffer of its own. These are the ones not in use.
    this._simBuffers = [];
    this._simData = null;   // CPU staging

    // ---- state textures -----------------------------------------------------
    // One texture (A) when nothing reads the field while it is written; two
    // (A/B), swapped every step, otherwise. See Field._isPingPong. With one,
    // read and write are the same texture.
    this.textureA = null;
    this.textureB = null;
    this.readTex = null;
    this.writeTex = null;
    this.readView = null;
    this.writeView = null;

    // ---- viewport-rendered textures (one per declared viewport dep) --------
    this.viewportTextures = new Map();

    // ---- bind groups (rebuilt when textures or pipeline change) ------------
    this.bindGroup = null;          // legacy/general; runtime uses run/set below per dispatch
    this.runBindGroup = null;
    this.setBindGroup = null;
    this.uniformBindGroup = null;

    // Dispatch bind-group cache keyed by bound-resource identity.
    // Cleared on texture/pipeline invalidation; identity-keyed entries from
    // dead resources never hit again, the cap bounds growth.
    this._dispatchBindGroups = new Map();

    // ---- step counter / tick state -----------------------------------------
    // `step` = index of the latest computed frame (0-based). `_fieldStarted` is
    // false until the first RUN dispatch, so that first run uses index 0 (the
    // SET frame). See encodeStep().
    this.step = 0;
    this._fieldStarted = false;
    this._newSteps = null;   // see takeNewSteps()
    this._steppedThisTick = false;
    this._plan = null;   // { step } between planStep() and commitStep(); step is null at rest

    // Bumped whenever the current read texture changes (swap, reallocation,
    // one <-> two textures), not every tick: a field on rate N keeps its view
    // for N ticks, so bind-group caches keyed on it stay hot.
    this._textureEpoch = 0;
  }

  // ---------------------------------------------------------------------------
  // Public dispatch entrypoints
  // ---------------------------------------------------------------------------

  /**
   * Run the field's SET kernel once, resetting step to 0. If no encoder is
   * provided, creates and submits its own command buffer. Drops silently if
   * the pipeline is not yet ready.
   */
  set(context = {}) {
    const field = this.field;
    if (!field._isAlive) return false;

    const kernel = field._kernel;
    if (kernel._compilePromise && !kernel.pipeline) {
      // Pipeline not ready (compile in flight). Drop the set silently.
      return false;
    }

    const ownEncoder = !context.encoder;
    const encoder = context.encoder || field.device.createCommandEncoder();
    const timeSeconds = typeof context.simTimeSeconds === "number" ? context.simTimeSeconds : 0;

    this.step = 0;
    this._fieldStarted = false;
    this._newSteps = null;
    this._steppedThisTick = false;
    this._plan = null;

    field.utomata.encodeViewportPoses?.(encoder, [kernel.dependencies ?? []]);
    const ok = this._encodeKernelOnce(encoder, {
      phase: FIELD_PHASE_SET,
      step: 0,
      globalStep: field.utomata?.scheduler?.tick ?? 0,
      timeSeconds,
      label: `Field ${field.name} set`,
    });

    if (ok && field._isPingPong()) this._swapTextures();

    if (ownEncoder) {
      if (typeof field.utomata._submitCommandEncoderSafely === "function") {
        field.utomata._submitCommandEncoderSafely(encoder, {
          label: `Field ${field.name} set`,
          source: `Field:${field.name}`,
        });
      } else {
        field.utomata.queue.submit([encoder.finish()]);
      }
    }

    return ok;
  }

  /**
   * Decide whether the field runs on this tick, and as which step. The scheduler
   * plans every field before it encodes any, so that `#A.step` read in another
   * field does not depend on the order of the fields.
   */
  planStep(tick, forced = false) {
    const field = this.field;
    const { limit, loop } = field;
    let step = this._fieldStarted ? this.step + 1 : 0;
    if (loop && limit > 0 && step >= limit) step = 0;   // the step that shows `set`
    // Forced by `step(#A)`: also while stopped, off its beat or past its limit.
    const due = field._isAlive && (field._hasOwnRun() || this._ruleIndex() > 0)
      && (forced || (!field._paused && field.shouldStepOnTick(tick) && (limit === null || step < limit)));
    this._plan = { step: due ? step : null };
  }

  /**
   * Which rule the pipeline runs: 0 = the field's own, else a place in its list.
   * An edited rule keeps its key, a trigger with a new name keeps its text. A
   * rule that is no longer in the program gives way to the field's own.
   */
  _ruleIndex() {
    const { _rule: rule, _kernel: { bindingLayout } } = this.field;
    if (!rule) return 0;
    const rules = bindingLayout?.rules ?? [];
    const at = rules.findIndex(({ keys }) => keys.includes(rule.key));
    if (at < 0) return 1 + rules.findIndex(({ src }) => src === rule.src);
    rule.src = rules[at].src;
    return 1 + at;
  }

  /**
   * The steps taken since triggers were last tested, as ranges [first, last];
   * null for none. A field that loops starts a new range each time round.
   */
  takeNewSteps() {
    const steps = this._newSteps;
    this._newSteps = null;
    return steps;
  }

  _noteStep(step) {
    const ranges = (this._newSteps ??= []);
    const latest = ranges.at(-1);
    if (latest && latest[1] === step - 1) {
      latest[1] = step;
      return;
    }
    if (ranges.length > 2) ranges.splice(1, 1);   // the rounds between the first and the last are the same
    ranges.push([step, step]);
  }

  /** `#A.step` as other fields read it: on the tick being encoded, or else the last. */
  get stepOnTick() {
    return this._plan?.step != null && this.field._kernel.pipeline ? this._plan.step : this.step;
  }

  /**
   * Encode one RUN dispatch for this tick, if the field is due. The scheduler
   * calls this for every field every tick, after planStep().
   */
  // Returns true iff the field actually dispatched a RUN this tick. This is
  // informational for the scheduler — the global clock advances every tick
  // regardless of whether any field stepped (see Scheduler CLOCK POLICY).
  //
  // `this.step` is left equal to the index of the frame just computed (the same
  // value the kernel ran with), NOT a post-incremented "next" value — so a
  // formation reading `#A.step` sees the step the displayed state was made with,
  // matching bare `step`. The kernel dispatch values are unchanged (0,1,2,…):
  // set() leaves step 0 and `_fieldStarted` false, so the first scheduled run
  // dispatches index 0 (the SET frame, selected by `sim.step == 0` in WGSL);
  // thereafter the index advances by one per executed run.
  encodeStep(encoder, tick, timeSeconds = 0, drawings = new Map()) {
    this._steppedThisTick = false;
    if (!this._plan) this.planStep(tick);
    const { step } = this._plan;
    if (step === null || !this.field._isAlive) return false;

    this._renderViewportIntoTextures(encoder, timeSeconds, drawings);
    if (!this.field._isAlive) return false;

    this._steppedThisTick = this._encodeKernelOnce(encoder, {
      phase: FIELD_PHASE_RUN,
      step,
      globalStep: tick,
      timeSeconds,
      label: `Field ${this.field.name} run`,
    });
    return this._steppedThisTick;
  }

  /**
   * Called by the scheduler after all fields have encoded for a tick. Swaps
   * ping-pong textures.
   */
  commitStep() {
    const field = this.field;
    const plan = this._plan;
    this._plan = null;
    if (!field._isAlive) return;
    if (!this._steppedThisTick) return;

    // Only now: until then the textures, and so the pictures drawn while
    // encoding, are those of the step before.
    this.step = plan.step;
    this._fieldStarted = true;
    this._noteStep(plan.step);

    if (field._isPingPong()) this._swapTextures();

    this._steppedThisTick = false;
  }

  // ---------------------------------------------------------------------------
  // Single-dispatch internals
  // ---------------------------------------------------------------------------

  /** A uniform buffer of `size` bytes for one dispatch, back in the pool once `encoder` is submitted. */
  _simBuffer(size, encoder) {
    const { field } = this;
    let buffer = this._simBuffers.pop();
    if (buffer && buffer.size !== size) {   // the kernel reads the steps of more fields, or fewer
      buffer.destroy();
      buffer = null;
    }
    buffer ??= field.device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      label: `Field ${field.name} step-uniforms`,
    });
    field.utomata._leaseUntilSubmitted(encoder, () => {
      if (this._simBuffers) this._simBuffers.push(buffer);
      else buffer.destroy();
    });
    return buffer;
  }

  _destroySimBuffers() {
    for (const buffer of this._simBuffers ?? []) buffer.destroy();
    this._simBuffers = null;
  }

  /** Encode one compute dispatch for the given phase. Returns false if no pipeline. */
  _encodeKernelOnce(encoder, {
    phase = FIELD_PHASE_RUN,
    step = 0,
    globalStep = 0,
    timeSeconds = 0,
    label = `Field ${this.field.name} dispatch`,
  } = {}) {
    const field = this.field;
    const kernel = field._kernel;

    if (!field._isAlive) return false;

    if (kernel._kernelDirty || !kernel.pipeline) {
      const kernelKey = kernel._makeKernelKey();
      if (kernel._lastRejectedKernelKey === kernelKey) return Boolean(kernel.pipeline);
      if (!kernel._compilePromise) kernel.compileAsync();
      if (!kernel.pipeline) return false;
    }

    const isSet = (phase >>> 0) === FIELD_PHASE_SET;
    const names = kernel.bindingLayout?.steps ?? [];
    const uniformBuffer = this._simBuffer(32 + 16 * Math.ceil(names.length / 4), encoder);
    if (this._simData?.byteLength !== uniformBuffer.size) this._simData = new ArrayBuffer(uniformBuffer.size);
    const data = this._simData;   // writeBuffer copies it
    const view = new DataView(data);

    // SimUniforms: time(0) step(4) phase(8) globalStep(12) seed.xyz(16/20/24) rule(28)
    // The project seed is scalar; it is replicated into the vec3 uniform to
    // preserve the existing WGSL layout.
    const rawSeed = field.utomata._seed ?? 0;
    const seed = Array.isArray(rawSeed) ? (rawSeed[0] ?? 0) : rawSeed;
    view.setFloat32(0, timeSeconds, true);
    view.setUint32(4, step >>> 0, true);
    view.setUint32(8, phase >>> 0, true);
    view.setUint32(12, globalStep >>> 0, true);
    view.setUint32(16, seed >>> 0, true);
    view.setUint32(20, seed >>> 0, true);
    view.setUint32(24, seed >>> 0, true);
    view.setUint32(28, this._ruleIndex(), true);

    names.forEach((name, i) => {
      const source = field.utomata.getFieldForLookup?.(name);
      view.setFloat32(32 + 4 * i, source?._runtime?.stepOnTick ?? 0, true);
    });

    field.device.queue.writeBuffer(uniformBuffer, 0, data);

    // Rebuild bind group for this phase against the matching uniform buffer.
    this._updateBindGroup(uniformBuffer, isSet);

    if (!field._isAlive) return false;

    const bindGroup = isSet ? this.setBindGroup : this.runBindGroup;
    if (!bindGroup) {
      // _updateBindGroup refused (e.g. dep mode changed under a STATE-role
      // binding — see the mode-change seam there). Skip this dispatch; the
      // pending recompile restores it.
      return false;
    }
    const uniformBindGroup = this._updateUniformBindGroup();
    const pass = encoder.beginComputePass({ label });
    pass.setPipeline(kernel.pipeline);
    pass.setBindGroup(0, bindGroup);
    if (uniformBindGroup) pass.setBindGroup(1, uniformBindGroup);

    const wx = Math.ceil(field.size[0] / kernel.workgroupSizeX);
    const wy = Math.ceil(field.size[1] / kernel.workgroupSizeY);
    const wz = Math.ceil((field.size[2] ?? 1) / (kernel.workgroupSizeZ ?? 1));
    pass.dispatchWorkgroups(wx, wy, wz);
    pass.end();

    return true;
  }

  // ---------------------------------------------------------------------------
  // Bind group construction
  // ---------------------------------------------------------------------------

  /**
   * Resolve the dispatch bind group for one phase. Resources only change
   * identity on swaps/reallocs/pipeline commits, so bind groups are CACHED
   * by resource-identity key — steady-state ping-pong
   * alternates between two cached entries with zero createBindGroup. The
   * per-dispatch work that remains is gathering current views (which also
   * checks that each dep still has the compiled kind) and one Map lookup.
   */
  _updateBindGroup(simBuffer, isSet = false) {
    const field = this.field;
    const kernel = field._kernel;
    if (!kernel.bindingLayout || !kernel.pipeline) return;

    const b = kernel.bindingLayout;
    const entries = [];

    // No bind group = this dispatch is skipped (see _encodeKernelOnce).
    const skip = () => {
      if (isSet) this.setBindGroup = null;
      else this.runBindGroup = null;
    };

    // A kernel compiled when the field read itself cannot run on a single
    // texture; the recompile that made it single is on its way.
    if (b.selfInput != null && this.readTex === this.writeTex) return skip();

    // Self input
    if (b.selfInput !== null && b.selfInput !== undefined) {
      entries.push({ binding: b.selfInput, resource: this.readView });
    }

    // Self output
    if (b.selfOutput !== null && b.selfOutput !== undefined) {
      entries.push({ binding: b.selfOutput, resource: this.writeView });
    }

    // Local sim uniform (phase-specific)
    if (b.sim !== null && b.sim !== undefined) {
      entries.push({ binding: b.sim, resource: { buffer: simBuffer } });
    }

    // Field dependencies (#R, #N1, etc.)
    if (b.deps && Array.isArray(kernel.dependencies)) {
      for (const depName of kernel.dependencies) {
        const bindingIndex = b.deps[depName];
        if (bindingIndex === undefined || bindingIndex === null) continue;

        const policy = b.depPolicies?.[depName];
        if (!policy) {
          throw new Error(
            `[Field:${field.name}] Missing dependency sampling policy for dependency '${depName}'.`
          );
        }

        const kind = { is3D: policy.dimensionality === "3d", isInt: policy.valueMode === "INT" };
        const depField = this._getDependencyField(depName);
        let view = viewOfKind(depField, kind);

        if (!view && depField) {
          const live = textureKind(depField);
          // The dep changed mode or dimensionality after this kernel was
          // compiled. The orchestrator has queued our recompile.
          if (live.is3D !== kind.is3D || live.isInt !== kind.isInt) return skip();
        }

        if (!view) {
          console.warn(
            `[Field:${field.name}] No texture for dependency '${depName}' – reading zeros.`
          );
          view = constantView(field.device, kind, 0, field.getScale());
        }

        entries.push({ binding: bindingIndex, resource: view });
      }
    }

    // Viewport dependencies (views cached on the texture).
    if (b.viewportDeps && this.viewportTextures) {
      for (const [vpName, bindingIndex] of Object.entries(b.viewportDeps)) {
        if (bindingIndex === undefined || bindingIndex === null) continue;
        const tex = this.viewportTextures.get(vpName);
        const view = tex?._utView ?? constantView(field.device, {}, 0);
        entries.push({ binding: bindingIndex, resource: view });
      }
    }

    // Cache lookup keyed by the identity of every bound resource plus the
    // pipeline (a committed recompile invalidates layouts).
    if (!this._dispatchBindGroups) this._dispatchBindGroups = new Map();
    const key =
      viewId(kernel.pipeline) + "|" +
      viewKeyFor(entries.map((e) => e.resource.buffer ?? e.resource));

    let bindGroup = this._dispatchBindGroups.get(key);
    if (!bindGroup) {
      const layout = kernel.pipeline.getBindGroupLayout(0);
      bindGroup = field.device.createBindGroup({ layout, entries });
      // Defensive cap: identity churn (rapid realloc) resets rather than grows.
      // Room for a few dozen passes in one tick, each with its own buffer.
      if (this._dispatchBindGroups.size >= 128) this._dispatchBindGroups.clear();
      this._dispatchBindGroups.set(key, bindGroup);
    }

    if (isSet) this.setBindGroup = bindGroup;
    else this.runBindGroup = bindGroup;
  }

  _updateUniformBindGroup() {
    const field = this.field;
    const kernel = field._kernel;
    const uniformLayout = kernel.bindingLayout?.uniforms;

    if (!uniformLayout || !kernel.pipeline) {
      this.uniformBindGroup = null;
      return null;
    }

    const buffer = field.utomata.syncUniformBuffer?.();
    if (!buffer) {
      this.uniformBindGroup = null;
      return null;
    }

    if (!this.uniformBindGroup) {
      this.uniformBindGroup = field.device.createBindGroup({
        layout: kernel.pipeline.getBindGroupLayout(uniformLayout.group),
        entries: [
          {
            binding: uniformLayout.binding,
            resource: { buffer },
          },
        ],
      });
    }

    return this.uniformBindGroup;
  }

  _getDependencyField(depName) {
    return this.field.utomata.getFieldForLookup?.(depName) ?? null;
  }

  // ---------------------------------------------------------------------------
  // Texture allocation / lifecycle
  // ---------------------------------------------------------------------------

  /** Allocate the state textures for the field's current size, mode and policy. */
  _allocateTextures() {
    const field = this.field;
    // Warn before allocating an oversized texture (otherwise WebGPU hands
    // back an invalid one that only errors later, at first use).
    field.utomata?.checkTextureDims?.(
      field.size[0], field.size[1], field.size[2] ?? 1, `Field:${field.name}`
    );

    this.textureA = this._createStateTexture("A");
    this.textureB = field._isPingPong() ? this._createStateTexture("B") : null;
    this.readTex = this.textureA;
    this.writeTex = this.textureB ?? this.textureA;
    this.readView = this.readTex.createView();
    this.writeView = this.textureB ? this.textureB.createView() : this.readView;
    this._textureEpoch++;
  }

  _createStateTexture(slot) {
    const field = this.field;
    const texture = field.device.createTexture({
      label: `Field:${field.name}/state/${slot}`,
      size: {
        width: field.size[0],
        height: field.size[1],
        depthOrArrayLayers: field.size[2] ?? 1,
      },
      dimension: field._is3D() ? "3d" : "2d",
      format: this._getStateTextureFormat(),
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });
    texture._utDebugName = `Field:${field.name}:${slot}`;
    return texture;
  }

  _destroyTextures() {
    // Deferred until current GPU work finishes (avoids "Destroyed texture
    // used in submit").
    this._scheduleTextureRecycle([this.textureA, this.textureB]);
    this.textureA = null;
    this.textureB = null;
    this.readTex = null;
    this.writeTex = null;
    this.readView = null;
    this.writeView = null;
    this._clearBindGroups();
  }

  /**
   * Switch between one and two state textures, keeping the current state: the
   * read texture stays, and the write texture is added or dropped. So adding
   * or removing a reader never resets a running simulation.
   */
  _applyResourcePolicyChange() {
    const pingPong = this.field._isPingPong();
    if (!this.readTex || pingPong === Boolean(this.textureB)) return;

    this.textureA = this.readTex;
    if (pingPong) {
      this.textureB = this._createStateTexture("B");
      this.writeTex = this.textureB;
      this.writeView = this.textureB.createView();
    } else {
      this._scheduleTextureRecycle([this.writeTex]);
      this.textureB = null;
      this.writeTex = this.readTex;
      this.writeView = this.readView;
    }
    this._textureEpoch++;
    this._clearBindGroups();
  }

  _clearBindGroups() {
    this.bindGroup = null;
    this.runBindGroup = null;
    this.setBindGroup = null;
    this._dispatchBindGroups.clear();
  }

  _destroyViewportTextures() {
    if (!this.viewportTextures) return;
    const all = [...this.viewportTextures.values()];
    if (all.length) this._scheduleTextureRecycle(all);
    this.viewportTextures.clear();
  }

  _swapTextures() {
    // Swap by REFERENCE — views are created once at allocation and must
    // keep stable identities across swaps. Consumer bind-group caches
    // (parity sampling) key on view identity; a
    // fresh createView() per swap would defeat the cache forever (and cost
    // a per-field-per-tick view creation for nothing).
    const oldRead = this.readTex;
    const oldReadView = this.readView;
    this.readTex = this.writeTex;
    this.writeTex = oldRead;
    this.readView = this.writeView;
    this.writeView = oldReadView;
    this._textureEpoch++;
  }

  /** Defer texture destruction until queue work currently submitted completes. */
  _scheduleTextureRecycle(textures) {
    const texList = (textures || []).filter(Boolean);
    if (!texList.length) return;

    const queue = this._getQueue();
    if (!queue || typeof queue.onSubmittedWorkDone !== "function") {
      for (const tex of texList) {
        try { tex.destroy(); } catch (_) { }
      }
      return;
    }

    queue.onSubmittedWorkDone()
      .then(() => {
        for (const tex of texList) {
          try { tex.destroy(); } catch (_) { }
        }
      })
      .catch((err) => {
        console.warn(
          `[Field:${this.field.name}] onSubmittedWorkDone rejected while recycling textures:`,
          err
        );
        for (const tex of texList) {
          try { tex.destroy(); } catch (_) { }
        }
      });
  }

  _getQueue() {
    if (this.field.utomata && this.field.utomata.queue) return this.field.utomata.queue;
    return this.field.device?.queue ?? null;
  }

  _getStateTextureFormat() {
    if (this.field.mode === "FLOAT") {
      // At-rest precision. Must agree with the
      // kernel's texture_storage_2d declaration (profile.storageFormat());
      // both key off Field.store, and store changes go through the same
      // realloc + dropIncompatiblePipeline path as mode changes.
      const store = this.field.store ?? "F32";
      if (store === "F16") return "rgba16float";
      if (store === "U8") return "rgba8unorm";
      return "rgba32float";
    }
    if (this.field.mode === "INT") return "rgba32sint";
    throw new Error(`[Field:${this.field.name}] Unknown mode "${this.field.mode}"`);
  }

  /**
   * GPU texture memory accounting for this field (profiler consumption).
   * Sizes read from the live GPUTexture objects, so policy transitions
   * (one or two textures, store formats) are reflected
   * automatically.
   */
  getMemoryInfo() {
    const bytesPerPixel = (format) => {
      if (format === "rgba16float") return 8;
      if (format === "rgba16float") return 8;
      if (/8unorm|^r32float$/.test(format)) return 4;
      return 16; // rgba32float / rgba32sint
    };
    const texBytes = (tex) =>
      tex ? tex.width * tex.height * (tex.depthOrArrayLayers ?? 1) * bytesPerPixel(tex.format) : 0;

    const breakdown = [];
    if (this.textureA) breakdown.push({ role: "state A", format: this.textureA.format, bytes: texBytes(this.textureA) });
    if (this.textureB) breakdown.push({ role: "state B", format: this.textureB.format, bytes: texBytes(this.textureB) });
    for (const [name, tex] of this.viewportTextures) {
      breakdown.push({ role: `viewport:${name}`, format: tex.format, bytes: texBytes(tex) });
    }

    return {
      policy: this.field._getResourcePolicy(),
      mode: this.field.mode,
      store: this.field.store ?? "F32",
      textureCount: breakdown.length,
      bytes: breakdown.reduce((a, b) => a + b.bytes, 0),
      breakdown,
    };
  }

  // ---------------------------------------------------------------------------
  // Texture accessors (public via Field facade)
  // ---------------------------------------------------------------------------

  /** The texture holding the latest state, in the field's own format. */
  getTexture() {
    if (!this.readTex) {
      console.warn(`[Field:${this.field.name}] getTexture() called but no textures allocated yet.`);
    }
    return this.readTex;
  }

  /**
   * View of the latest state. A ping-pong field alternates between two views
   * that are each stable, so cache bind groups by view identity.
   */
  getTextureView() {
    return this.readView;
  }

  getViewportTexture(name = DEFAULT_VIEWPORT_NAME) {
    return this.viewportTextures.get(name) || null;
  }

  getViewportTextureView(name = DEFAULT_VIEWPORT_NAME) {
    const tex = this.viewportTextures.get(name);
    return tex ? (tex._utView ?? tex.createView()) : null;
  }

  // ---------------------------------------------------------------------------
  // Viewport-rendered textures (one per declared viewport dep)
  // ---------------------------------------------------------------------------

  /**
   * `drawings`: what the fields before this one drew in the same pass. All read the
   * state before the pass, so a drawing of the same size is the same, and is copied.
   */
  _renderViewportIntoTextures(encoder, timeSeconds, drawings) {
    const field = this.field;
    const sampleNames = field._kernel?.viewportSampleNames ?? [];

    // What an edit stopped reading.
    for (const [read, tex] of this.viewportTextures) {
      if (sampleNames.includes(read)) continue;
      this.viewportTextures.delete(read);
      this._scheduleTextureRecycle([tex]);
    }
    if (!sampleNames.length) return;

    const ut = field.utomata;
    if (!ut || typeof ut.getViewport !== "function") return;

    const [w, h] = this._pictureSize();

    for (const [vpName, outputs] of outputsByViewport(sampleNames)) {
      const vp = typeof ut.getViewportForLookup === "function"
        ? ut.getViewportForLookup(vpName)
        : ut.getViewport(vpName);
      if (!vp) {
        console.warn(`[Field:${field.name}] viewport '${vpName}' not found.`);
        continue;
      }
      const textures = new Map(outputs.split("+").map((output) => [output, this._ensureViewportTexture(vpName, output)]));
      const viewOf = (output) => textures.get(output)?._utView ?? null;

      const key = `${vpName} ${field.size[0]}x${field.size[1]}`;
      const drawn = drawings.get(key);
      if (drawn && [...textures.keys()].every((output) => drawn.has(output))) {
        for (const [output, texture] of textures) {
          encoder.copyTextureToTexture({ texture: drawn.get(output) }, { texture }, [w, h]);
        }
        continue;
      }
      drawings.set(key, new Map([...(drawn ?? []), ...textures]));

      vp.render(encoder, timeSeconds, {
        outputs,
        colorView: viewOf(COLOR),
        depthView: viewOf("depth"),
        normalView: viewOf("normal"),
        targetWidth: w,
        targetHeight: h,
        aspect: field.size[0] === 1 || field.size[1] === 1 ? 1 : w / h,
        clear: true,
        includeDebugOverlay: false,
      });
    }
  }

  /**
   * A viewport is drawn at the size of the field that reads it, each layer of a 3D
   * one. For a row or a column of cells it is a square, of which they see the middle:
   * drawn one cell high, a row would show next to nothing of the scene.
   */
  _pictureSize() {
    const [w, h] = this.field.size;
    const square = Math.min(Math.max(w, h), 1024);
    return [w === 1 ? square : w, h === 1 ? square : h];
  }

  /** The texture a drawing of the viewport fills for this field. */
  _ensureViewportTexture(vpName, output = COLOR) {
    const read = output === COLOR ? vpName : `${vpName}.${output}`;
    const existing = this.viewportTextures.get(read);
    if (existing) return existing;

    const field = this.field;
    const device = field.device;
    const [w, h] = this._pictureSize();
    const format = OUTPUT_FORMATS[output] ?? (field.utomata.presentationFormat || "bgra8unorm");

    const tex = device.createTexture({
      label: `Field:${field.name}/Viewport:${read}`,
      size: { width: w, height: h },
      format,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });
    // Cached view: used both as render attachment and binding;
    // creating one per dispatch defeated the bind-group cache key.
    tex._utView = tex.createView();
    this.viewportTextures.set(read, tex);
    return tex;
  }
}
