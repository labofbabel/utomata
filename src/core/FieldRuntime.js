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
// per-tick dispatch path: textures (state + present + mirror + viewport),
// uniform buffers, bind groups, and the compute pass encoding for set() and
// encodeStep().
//
// Reads compiled outputs from `this.field._kernel` (pipeline, bindingLayout,
// dependencies, viewportSampleNames, workgroup sizes, mirror pipeline).
// Reads field params (size/mode/scale/program/etc.) via `this.field`.
//
// Does not compile, emit WGSL, or own the compile state machine. Those live
// on FieldKernel.
// ============================================================================

import { viewId, viewKeyFor } from "./viewKey.js";
import { DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";

const FIELD_PHASE_SET = 0;
const FIELD_PHASE_RUN = 1;

// Set true to give FLOAT ping-pong fields a public mirror texture again:
// publicTex is allocated, the per-tick publish copy runs, and
// getPresentableRead() serves the mirror instead of the read view. The default
// (false) allocates only A+B and skips the copy (the copy path disables itself
// when publicTex is absent). INT fields always keep their mirror.
const PRESENT_VIA_PUBLIC_MIRROR = false;

export class FieldRuntime {

  /**
   * @param {import('./Field.js').Field} field - parent facade.
   */
  constructor(field) {
    this.field = field;
    const device = field.device;

    // ---- per-phase uniform buffers (read by main pipeline) -----------------
    // Phase-isolated so a set() dispatch and a run() dispatch in flight at
    // the same time cannot clobber each other's phase/step values.
    this.runUniformBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      label: `Field ${field.name} run-uniforms`,
    });
    this.setUniformBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      label: `Field ${field.name} set-uniforms`,
    });
    // CPU staging for the per-phase writeBuffer (lazy-allocated on first use).
    this._setUniformData = null;
    this._setUniformView = null;
    this._runUniformData = null;
    this._runUniformView = null;

    // ---- public texture -----------------------------------------------------
    // Stable external face for formations/UI/export. FLOAT direct fields write
    // directly here; FLOAT ping-pong publishes current state here; INT
    // uses this as the float mirror.
    this.publicTex = null;
    this.publicView = null;

    // ---- private state textures (ping-pong / INT) ---------------------------
    this.textureA = null;
    this.textureB = null;
    this.readTex = null;
    this.writeTex = null;
    this.readView = null;
    this.writeView = null;

    // ---- aliases read by debug and API code ----------------------------------
    this.presentTex = null;
    this.presentView = null;
    this.mirrorTex = null;
    this.mirrorView = null;

    // ---- viewport-rendered textures (one per declared viewport dep) --------
    this.viewportTextures = new Map();

    // ---- 1×1 fallback for unbound dependencies -----------------------------
    this._fallbackTexture = null;
    this._fallbackTextureView = null;

    // ---- bind groups (rebuilt when textures or pipeline change) ------------
    this.bindGroup = null;          // legacy/general; runtime uses run/set below per dispatch
    this.runBindGroup = null;
    this.setBindGroup = null;
    this.uniformBindGroup = null;
    this.mirrorPublishBindGroup = null;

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
    this._steppedThisTick = false;

    // ---- presentable-read epoch (parity sampling) ---------------------------
    // Monotonic counter bumped on every texture-identity change visible to
    // consumers: ping-pong swap, (re)allocation, resource-policy change.
    // NOT bumped per tick — a field on rate N keeps a stable read view (and
    // epoch) for N ticks, so consumer bind-group caches stay hot under the
    // scheduler's per-field rates.
    this._presentEpoch = 0;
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
    this._steppedThisTick = false;

    const ok = this._encodeKernelOnce(encoder, {
      phase: FIELD_PHASE_SET,
      step: 0,
      globalStep: field.utomata?.scheduler?.tick ?? 0,
      timeSeconds,
      label: `Field ${field.name} set`,
    });

    if (ok && field._isPingPong()) this._swapTextures();
    if (ok) this._encodePresentPublish(encoder);

    field.utomata.setInternalUniform(`field_${field.name}_step`, [this.step, 0, 0]);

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
   * Encode one RUN dispatch for this tick, if the field is due. The scheduler
   * calls this for every field every tick; the field decides whether to act
   * based on rate/paused/alive.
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
  encodeStep(encoder, tick, timeSeconds = 0) {
    const field = this.field;
    this._steppedThisTick = false;

    if (!field._isAlive) return false;

    // A DSL `step(#A)` armed one manual advance (Field.stepOnce). It overrides
    // BOTH gates below — the field steps once even while stopped and even off
    // its rate beat. Consumed before every other guard so a request can never
    // accumulate across ticks or survive as a stale advance. The one case it
    // is silently spent is a dispatch that fails downstream because the kernel
    // is still compiling; the compile(set:true) load path re-anchors all fields
    // once kernels are ready, so early-tick requests are throwaway regardless.
    const forced = field._consumeStepOnce();

    if (!field._hasRunProgram()) return false;
    if (field._paused && !forced) return false;

    const frameStep = this._fieldStarted ? this.step + 1 : 0;

    if (!forced && !field.shouldStepOnTick(tick)) return false;

    this._renderViewportIntoTextures(encoder, timeSeconds);
    if (!field._isAlive) return false;

    const ok = this._encodeKernelOnce(encoder, {
      phase: FIELD_PHASE_RUN,
      step: frameStep,
      globalStep: tick,
      timeSeconds,
      label: `Field ${field.name} run`,
    });
    if (!ok) return false;

    this.step = frameStep;
    this._fieldStarted = true;
    this._steppedThisTick = true;
    return true;
  }

  /**
   * Called by the scheduler after all fields have encoded for a tick. Swaps
   * ping-pong textures, encodes the presentable publish, updates the step
   * uniform.
   */
  commitStep(tick, encoder = null) {
    const field = this.field;
    if (!field._isAlive) return;
    if (!this._steppedThisTick) return;

    if (field._isPingPong()) this._swapTextures();
    if (encoder) this._encodePresentPublish(encoder);

    field.utomata.setInternalUniform(`field_${field.name}_step`, [this.step, 0, 0]);
    this._steppedThisTick = false;
  }

  // ---------------------------------------------------------------------------
  // Single-dispatch internals
  // ---------------------------------------------------------------------------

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

    // Pick the phase-isolated uniform buffer + staging arrays.
    const isSet = (phase >>> 0) === FIELD_PHASE_SET;
    const uniformBuffer = isSet ? this.setUniformBuffer : this.runUniformBuffer;

    if (isSet) {
      if (!this._setUniformData) {
        this._setUniformData = new ArrayBuffer(32);
        this._setUniformView = new DataView(this._setUniformData);
      }
    } else {
      if (!this._runUniformData) {
        this._runUniformData = new ArrayBuffer(32);
        this._runUniformView = new DataView(this._runUniformData);
      }
    }
    const view = isSet ? this._setUniformView : this._runUniformView;
    const data = isSet ? this._setUniformData : this._runUniformData;

    // SimUniforms: time(0) step(4) phase(8) globalStep(12) seed.xyz(16/20/24) _pad2(28)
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
    view.setUint32(28, 0, true);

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
   * runs the dep mode-mismatch gap guard) and one Map lookup.
   */
  _updateBindGroup(simBuffer = this.runUniformBuffer, isSet = false) {
    const field = this.field;
    const kernel = field._kernel;
    if (!kernel.bindingLayout || !kernel.pipeline) return;

    const b = kernel.bindingLayout;
    const entries = [];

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

        const textureRole = policy.textureRole;
        const depField = this._getDependencyField(depName);
        let view = null;

        // Mode or dimensionality change: a STATE-role binding is declared at compile
        // time with the dep's native sample type (i32 for INT) AND texture
        // dimension (texture_3d for a volume dep). If the dep's mode OR
        // dimensionality changed since this pipeline compiled, its state
        // texture no longer matches the binding and the bind group would be a
        // WebGPU validation error. Skip this dispatch; the orchestrator has
        // already queued our recompile (_fieldChangeInvalidatesSamplerKernels
        // includes modeChanged + sizeChanged, and a 2D<->3D flip is a size
        // change). PRESENTABLE bindings are immune (always rgba32float 2D).
        if (depField && textureRole === "STATE") {
          const depIs3D = typeof depField._is3D === "function" && depField._is3D();
          const policyIs3D = policy.dimensionality === "3d";
          if (depField.getMode?.() !== policy.valueMode || depIs3D !== policyIs3D) {
            if (isSet) this.setBindGroup = null;
            else this.runBindGroup = null;
            return;
          }
        }

        if (depField) {
          if (textureRole === "STATE") {
            if (typeof depField.getStateTextureView !== "function") {
              throw new Error(
                `[Field:${field.name}] Dependency '${depName}' requires STATE texture, but the field does not expose getStateTextureView().`
              );
            }
            view = depField.getStateTextureView();
          } else if (textureRole === "PRESENTABLE") {
            // Parity-sampling read: the committed
            // read view. Identity changes feed the cache key below.
            if (typeof depField.getPresentableRead === "function") {
              view = depField.getPresentableRead().view;
            } else if (typeof depField.getTextureView === "function") {
              view = depField.getTextureView();
            } else {
              throw new Error(
                `[Field:${field.name}] Dependency '${depName}' requires PRESENTABLE texture, but the field exposes neither getPresentableRead() nor getTextureView().`
              );
            }
          } else {
            throw new Error(
              `[Field:${field.name}] Unknown dependency textureRole '${textureRole}' for dependency '${depName}'.`
            );
          }
        }

        if (!view) {
          console.warn(
            `[Field:${field.name}] No texture for dependency '${depName}' – using local fallback.`
          );
          view = this._getFallbackTextureView();
        }

        entries.push({ binding: bindingIndex, resource: view });
      }
    }

    // Viewport dependencies (views cached on the texture).
    if (b.viewportDeps && this.viewportTextures) {
      for (const [vpName, bindingIndex] of Object.entries(b.viewportDeps)) {
        if (bindingIndex === undefined || bindingIndex === null) continue;
        const tex = this.viewportTextures.get(vpName);
        const view = tex?._utView ?? this._getFallbackTextureView();
        entries.push({ binding: bindingIndex, resource: view });
      }
    }

    // Cache lookup keyed by the identity of every bound resource plus the
    // pipeline (a committed recompile invalidates layouts). Phases key
    // apart naturally via their distinct sim buffers.
    if (!this._dispatchBindGroups) this._dispatchBindGroups = new Map();
    const key =
      viewId(kernel.pipeline) + "|" +
      viewKeyFor(entries.map((e) => e.resource.buffer ?? e.resource));

    let bindGroup = this._dispatchBindGroups.get(key);
    if (!bindGroup) {
      const layout = kernel.pipeline.getBindGroupLayout(0);
      bindGroup = field.device.createBindGroup({ layout, entries });
      // Defensive cap: identity churn (rapid realloc) resets rather than grows.
      if (this._dispatchBindGroups.size >= 16) this._dispatchBindGroups.clear();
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
    const uto = this.field.utomata;
    if (typeof uto.getFieldForLookup === "function") {
      const field = uto.getFieldForLookup(depName);
      if (field) return field;
    }
    // Fall back to an input stream of the same name. A DataStream is field-
    // shaped (getPresentableRead / getStateTextureView / _is3D), so a `#name`
    // dependency that resolves to a stream binds its texture on the normal
    // dep path — "a stream is a read-only field you feed". This is what lets a
    // field sample an image/webcam/OSC stream through the existing pipeline.
    if (typeof uto.getStream === "function") {
      const stream = uto.getStream(depName);
      if (stream) return stream;
    }
    return null;
  }

  _getFallbackTextureView() {
    if (this._fallbackTextureView) return this._fallbackTextureView;
    const device = this.field.device;
    if (!device) return null;

    this._fallbackTexture = device.createTexture({
      size: [1, 1, 1],
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const data = new Float32Array([0, 0, 0, 1]);  // opaque black
    device.queue.writeTexture(
      { texture: this._fallbackTexture },
      data,
      { bytesPerRow: 16, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 }
    );
    this._fallbackTextureView = this._fallbackTexture.createView();
    return this._fallbackTextureView;
  }

  // ---------------------------------------------------------------------------
  // Texture allocation / lifecycle
  // ---------------------------------------------------------------------------

  _allocateTextures() {
    const field = this.field;
    this._ensurePublicTexture();

    const policy = field._getResourcePolicy();
    if (policy === "FLOAT_DIRECT") {
      this._destroyStateTextures();
    } else {
      this._ensureStateTextures();
    }

    this._configureTextureRoles();
    this._presentEpoch++;
  }

  _destroyTextures() {
    // Defer destruction until current GPU work finishes (avoids "Destroyed
    // texture used in submit" warnings).
    const textures = [this.textureA, this.textureB, this.publicTex].filter(Boolean);
    if (textures.length) this._scheduleTextureRecycle(textures);

    this.textureA = null;
    this.textureB = null;
    this.publicTex = null;
    this.readTex = null;
    this.writeTex = null;
    this.readView = null;
    this.writeView = null;
    this.publicView = null;
    this.mirrorTex = null;
    this.presentTex = null;
    this.mirrorView = null;
    this.presentView = null;

    this.mirrorPublishBindGroup = null;
    this._dispatchBindGroups.clear();
    // NOTE: mirror pipeline + shader module live on FieldKernel; destroying
    // textures invalidates the mirror bind group but NOT the pipeline.
  }

  _applyResourcePolicyChange() {
    this._ensurePublicTexture();

    if (this.field._getResourcePolicy() === "FLOAT_DIRECT") {
      this._destroyStateTextures();
    } else {
      this._ensureStateTextures();
    }

    this._configureTextureRoles();
    this._presentEpoch++;
  }

  /**
   * Live policy transition: FLOAT fields flip
   * between single-texture (FLOAT_DIRECT) and ping-pong when the sampling
   * graph changes around them. Unlike _applyResourcePolicyChange, this
   * COPIES the current state across so live-coding (adding/removing a
   * sampler) never resets a running simulation.
   */
  _transitionResourcePolicy(oldPolicy, newPolicy) {
    const field = this.field;
    const device = field.device;

    const copy = (src, dst) => {
      if (!src || !dst) return;
      const encoder = device.createCommandEncoder({
        label: `Field:${field.name}/policy-transition-copy`,
      });
      encoder.copyTextureToTexture(
        { texture: src },
        { texture: dst },
        { width: field.size[0], height: field.size[1], depthOrArrayLayers: 1 }
      );
      if (typeof field.utomata._submitCommandEncoderSafely === "function") {
        field.utomata._submitCommandEncoderSafely(encoder, {
          label: `Field:${field.name}/policy-transition`,
          source: `Field:${field.name}`,
        });
      } else {
        field.utomata.queue.submit([encoder.finish()]);
      }
    };

    if (oldPolicy === "FLOAT_DIRECT" && newPolicy === "FLOAT_PINGPONG") {
      // Becoming sampled: state lives in publicTex. Bring up A/B, seed the
      // read side with the current state, then release the mirror (not
      // needed for FLOAT ping-pong).
      const src = this.publicTex;
      this._ensureStateTextures();
      copy(src, this.readTex);
      this._ensurePublicTexture();   // recycles the mirror (policy says no)
      this._configureTextureRoles();
      this._presentEpoch++;
    } else if (oldPolicy === "FLOAT_PINGPONG" && newPolicy === "FLOAT_DIRECT") {
      // Becoming unsampled: state lives in the read texture. Bring up the
      // single public texture, seed it, drop A/B.
      const src = this.readTex;
      this._ensurePublicTexture();   // policy already direct -> creates
      copy(src, this.publicTex);
      this._destroyStateTextures();
      this._configureTextureRoles();
      this._presentEpoch++;
    } else {
      // Unexpected pair (INT never transitions here) — fall back to the
      // generic realloc; content is re-seeded by the caller's policy.
      this._applyResourcePolicyChange();
    }

    // Bind groups reference old views either way.
    this.bindGroup = null;
    this.runBindGroup = null;
    this.setBindGroup = null;
    this._dispatchBindGroups.clear();
  }

  /**
   * Whether this field needs the public (presentable) texture at all:
   *   INT          — it is the float mirror (mandatory).
   *   FLOAT_DIRECT — it IS the storage (single-texture policy).
   *   FLOAT ping-pong — NOT needed: consumers read the parity
   *                  read view directly. (Legacy switch restores it.)
   */
  _needsPublicTexture() {
    if (PRESENT_VIA_PUBLIC_MIRROR) return true;
    if (this.field.mode === "INT") return true;
    return this.field._getResourcePolicy() === "FLOAT_DIRECT";
  }

  _ensurePublicTexture() {
    if (!this._needsPublicTexture()) {
      // Policy says no mirror: release any existing one (e.g. after
      // an INT -> FLOAT flip) and run mirror-less. The FLOAT publish copy
      // self-disables on publicTex == null.
      if (this.publicTex) {
        this._scheduleTextureRecycle([this.publicTex]);
        this.publicTex = null;
        this.publicView = null;
      }
      return;
    }

    if (this.publicTex && this.publicView) return;

    const field = this.field;
    const device = field.device;
    const size = { width: field.size[0], height: field.size[1] };

    // INT mirror is always rgba32float (presentable floats). FLOAT_DIRECT
    // uses the public texture AS storage, so it must match the kernel's
    // storage format (Field.store).
    const format = field.mode === "INT"
      ? "rgba32float"
      : this._getStateTextureFormat();

    this.publicTex = device.createTexture({
      label: `Field:${field.name}/public`,
      size,
      format,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });
    this.publicTex._utDebugName = `Field:${field.name}:public`;
    this.publicView = this.publicTex.createView();
  }

  _ensureStateTextures() {
    if (this.textureA && this.textureB && this.readView && this.writeView) return;

    const field = this.field;
    const device = field.device;
    // Volumes allocate dimension "3d" state textures (A/B only, no mirror;
    // readers sample the volume directly).
    const is3D = field._is3D();
    const size = {
      width: field.size[0],
      height: field.size[1],
      depthOrArrayLayers: field.size[2] ?? 1,
    };
    const dimension = is3D ? "3d" : "2d";
    const stateFormat = this._getStateTextureFormat();

    // Warn before allocating an oversized state texture (otherwise WebGPU
    // hands back an invalid texture that only errors later, at first use).
    field.utomata?.checkTextureDims?.(
      size.width, size.height, size.depthOrArrayLayers, `Field:${field.name}`
    );

    this.textureA = device.createTexture({
      label: `Field:${field.name}/${field.mode}/state/A`,
      size,
      dimension,
      format: stateFormat,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });

    this.textureB = device.createTexture({
      label: `Field:${field.name}/${field.mode}/state/B`,
      size,
      dimension,
      format: stateFormat,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });

    this.textureA._utDebugName = `Field:${field.name}:A`;
    this.textureB._utDebugName = `Field:${field.name}:B`;
    this.readTex = this.textureA;
    this.writeTex = this.textureB;
    this.readView = this.readTex.createView();
    this.writeView = this.writeTex.createView();
  }

  _destroyStateTextures() {
    const textures = [this.textureA, this.textureB].filter(Boolean);
    if (textures.length) this._scheduleTextureRecycle(textures);

    this.textureA = null;
    this.textureB = null;
    this.readTex = null;
    this.writeTex = null;
    this.readView = null;
    this.writeView = null;
    this.mirrorPublishBindGroup = null;
    this._dispatchBindGroups.clear();
  }

  _configureTextureRoles() {
    const policy = this.field._getResourcePolicy();

    if (policy === "FLOAT_DIRECT") {
      this.readTex = this.publicTex;
      this.writeTex = this.publicTex;
      this.readView = this.publicView;
      this.writeView = this.publicView;
    } else if (!this.readTex || !this.writeTex) {
      this.readTex = this.textureA;
      this.writeTex = this.textureB;
      this.readView = this.readTex?.createView?.() ?? null;
      this.writeView = this.writeTex?.createView?.() ?? null;
    }

    if (this.field.mode === "INT") {
      this.mirrorTex = this.publicTex;
      this.mirrorView = this.publicView;
      this.presentTex = null;
      this.presentView = null;
    } else {
      this.presentTex = this.publicTex;
      this.presentView = this.publicView;
      this.mirrorTex = null;
      this.mirrorView = null;
    }
  }

  _destroyViewportTextures() {
    if (!this.viewportTextures) return;
    const all = [...this.viewportTextures.values()];
    if (all.length) this._scheduleTextureRecycle(all);
    this.viewportTextures.clear();
  }

  _swapTextures() {
    if (this.field._getResourcePolicy() === "FLOAT_DIRECT") return;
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
    this._presentEpoch++;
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
   * (mirror-less ping-pong, single-texture, store formats) are reflected
   * automatically.
   */
  getMemoryInfo() {
    const bytesPerPixel = (format) => {
      if (format === "rgba16float") return 8;
      if (format === "rgba8unorm" || format === "bgra8unorm" || format === "rgba8unorm-srgb") return 4;
      return 16; // rgba32float / rgba32sint
    };
    const texBytes = (tex) =>
      tex ? tex.width * tex.height * (tex.depthOrArrayLayers ?? 1) * bytesPerPixel(tex.format) : 0;

    const breakdown = [];
    if (this.textureA) breakdown.push({ role: "state A", format: this.textureA.format, bytes: texBytes(this.textureA) });
    if (this.textureB) breakdown.push({ role: "state B", format: this.textureB.format, bytes: texBytes(this.textureB) });
    if (this.publicTex) breakdown.push({ role: "public", format: this.publicTex.format, bytes: texBytes(this.publicTex) });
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

  /** Current state texture (the one a viewer would read). */
  getTexture() {
    if (!this.readTex && !this.writeTex && !this.publicTex) {
      console.warn(`[Field:${this.field.name}] getTexture() called but no textures allocated yet.`);
      return null;
    }
    const tex = this.field._isPingPong() ? this.readTex : this.writeTex;
    if (!tex) {
      console.warn(`[Field:${this.field.name}] getTexture() found no active texture (readTex/writeTex both null).`);
    }
    return tex;
  }

  /**
   * Presentable view (older accessor; prefer getPresentableRead()).
   * INT / FLOAT_DIRECT = the public texture; FLOAT ping-pong = the current
   * read view, whose IDENTITY CHANGES on every swap — callers
   * must not cache the returned view across ticks (use getPresentableRead's
   * epoch, or key caches on view identity).
   */
  getTextureView() {
    return this.publicView ?? this.readView;
  }

  /**
   * Parity-sampling read protocol: the committed
   * presentable state with an identity epoch.
   *
   *   FLOAT ping-pong  -> current read view. Identity alternates between two
   *                       STABLE view objects (see _swapTextures); content is
   *                       always last-committed state, because the scheduler
   *                       encodes all dispatches before committing any swaps.
   *   FLOAT direct     -> readView IS publicView (single texture).
   *   INT              -> the float mirror (publicView); raw i32 state is
   *                       never presentable.
   *
   * Consumers cache bind groups keyed on view identity (a 2-entry cache
   * covers steady-state ping-pong) and/or watch `epoch` for change
   * detection. `epoch` bumps on swaps and reallocations, never per tick —
   * fields on slow rates keep caches hot.
   *
   * FLOAT ping-pong fields allocate NO public mirror and pay NO per-tick
   * publish copy (the copy path disables itself on publicTex == null).
   * PRESENT_VIA_PUBLIC_MIRROR restores the mirror for A/B testing.
   */
  getPresentableRead() {
    const view = (this.field.mode === "INT" || PRESENT_VIA_PUBLIC_MIRROR)
      ? this.publicView
      : (this.readView ?? this.publicView);
    return { view, epoch: this._presentEpoch };
  }

  /**
   * Native/raw state view. Identity changes on ping-pong. Backends use this
   * when they need native semantics (e.g. cross-field int reads).
   */
  getStateTextureView() {
    if (this.field._getResourcePolicy() === "FLOAT_DIRECT") return this.publicView;
    return this.field._isPingPong() ? this.readView : this.writeView;
  }

  getViewportTexture(name = DEFAULT_VIEWPORT_NAME) {
    return this.viewportTextures.get(name) || null;
  }

  getViewportTextureView(name = DEFAULT_VIEWPORT_NAME) {
    const tex = this.viewportTextures.get(name);
    return tex ? (tex._utView ?? tex.createView()) : null;
  }

  getTextureDebugInfo(role = "PRESENTABLE") {
    const field = this.field;
    if (role === "STATE") {
      return {
        role,
        texture: this.readTex?._utDebugName || this.readTex?.label,
        mode: field.mode,
        step: this.step,
        view: "readView",
      };
    }
    if (field.mode === "INT") {
      return {
        role,
        texture: this.mirrorTex?._utDebugName || this.mirrorTex?.label,
        mode: field.mode,
        step: this.step,
        view: "mirrorView",
      };
    }
    const tex = this.getTexture();
    return {
      role,
      texture: tex?._utDebugName || tex?.label,
      mode: field.mode,
      step: this.step,
      view: "getTextureView/current",
    };
  }

  // ---------------------------------------------------------------------------
  // Viewport-rendered textures (one per declared viewport dep)
  // ---------------------------------------------------------------------------

  _renderViewportIntoTextures(encoder, timeSeconds) {
    const field = this.field;
    const sampleNames = field._kernel?.viewportSampleNames;
    if (!sampleNames || !sampleNames.length) return;

    const ut = field.utomata;
    if (!ut || typeof ut.getViewport !== "function") return;

    const [w, h] = field.size;

    for (const vpName of sampleNames) {
      const vp = typeof ut.getViewportForLookup === "function"
        ? ut.getViewportForLookup(vpName)
        : ut.getViewport(vpName);
      if (!vp) {
        console.warn(`[Field:${field.name}] viewport '${vpName}' not found.`);
        continue;
      }
      const tex = this._ensureViewportTexture(vpName);
      if (!tex) continue;

      const colorView = tex._utView ?? tex.createView();
      vp.render(encoder, timeSeconds, {
        colorView,
        targetWidth: w,
        targetHeight: h,
        clear: true,
        includeDebugOverlay: false,
      });
    }
  }

  _ensureViewportTexture(vpName) {
    const existing = this.viewportTextures.get(vpName);
    if (existing) return existing;

    const field = this.field;
    const device = field.device;
    const [w, h] = field.size;
    const format = field.utomata.presentationFormat || "bgra8unorm";

    const tex = device.createTexture({
      label: `Field:${field.name}/Viewport:${vpName}`,
      size: { width: w, height: h },
      format,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    // Cached view: used both as render attachment and binding;
    // creating one per dispatch defeated the bind-group cache key.
    tex._utView = tex.createView();
    this.viewportTextures.set(vpName, tex);
    return tex;
  }

  // ---------------------------------------------------------------------------
  // Present-publish (float copy / int mirror)
  // ---------------------------------------------------------------------------

  /** Choose the right publish path for the current mode. */
  _encodePresentPublish(encoder) {
    if (this.field.mode === "INT") {
      this._encodeUintMirrorPublish(encoder);
      return;
    }
    if (this.field.mode === "FLOAT") {
      this._encodeFloatPresentPublish(encoder);
    }
  }

  /** Float mode: copy current state into the stable present texture. */
  _encodeFloatPresentPublish(encoder) {
    const field = this.field;
    if (field.mode !== "FLOAT") return;
    if (!this.publicTex) return;

    const src = this.getTexture();
    if (!src) return;
    if (src === this.publicTex) return;

    encoder.copyTextureToTexture(
      { texture: src },
      { texture: this.publicTex },
      { width: field.size[0], height: field.size[1], depthOrArrayLayers: 1 }
    );
  }

  /** INT mode: dispatch the mirror-publish compute kernel into mirrorTex. */
  _encodeUintMirrorPublish(encoder) {
    const field = this.field;
    const kernel = field._kernel;
    if (field.mode !== "INT") return;
    if (!kernel.mirrorPublishPipeline) return;

    this._updateUintMirrorPublishBindGroup();

    if (!this.mirrorPublishBindGroup) {
      throw new Error(
        `Field "${field.name}" could not create uint mirror publish bind group.`
      );
    }

    const pass = encoder.beginComputePass({
      label: `Field ${field.name} uint mirror publish`,
    });
    pass.setPipeline(kernel.mirrorPublishPipeline);
    pass.setBindGroup(0, this.mirrorPublishBindGroup);

    const wx = Math.ceil(field.size[0] / kernel.workgroupSizeX);
    const wy = Math.ceil(field.size[1] / kernel.workgroupSizeY);
    pass.dispatchWorkgroups(wx, wy);
    pass.end();
  }

  /** Build or refresh the mirror publish bind group. */
  _updateUintMirrorPublishBindGroup() {
    const field = this.field;
    const kernel = field._kernel;
    if (field.mode !== "INT") return;
    if (!kernel.mirrorPublishPipeline) return;
    if (!this.readView || !this.mirrorView) return;

    const layout = kernel.mirrorPublishPipeline.getBindGroupLayout(0);
    this.mirrorPublishBindGroup = field.device.createBindGroup({
      label: `Field:${field.name}/int/mirror-publish-bindgroup`,
      layout,
      entries: [
        { binding: 0, resource: this.readView },
        { binding: 1, resource: this.mirrorView },
      ],
    });
  }
}
