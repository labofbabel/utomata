/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Field.js
// ============================================================================
// A self-contained simulation unit. The user-facing concept "a field" is
// implemented as three cooperating classes:
//
//   Field        (this file)  — facade. Identity, params, lifecycle, public API,
//                                diagnostics emission, getter proxies.
//   FieldKernel  (sibling)    — compile pipeline. WGSL emit, shader module,
//                                createComputePipelineAsync, supersession.
//   FieldRuntime (sibling)    — GPU resources + per-tick dispatch. Textures,
//                                uniforms, bind groups, set/encodeStep/commit.
//
// Field owns the public API; the other two are internal helpers reached via
// `field._kernel` and `field._runtime`. Other lib classes (Scheduler, Utomata)
// should call methods on Field, not on the helpers directly. App code should
// not reach into Field at all — go through Utomata.
//
// Field params are divided by update cost:
// - compile params (mode/scale/sample/coordDom/stateDom/bound/program/size)
//   invalidate the kernel;
// - resource params (mode/size/program.usesSelf) may reconfigure textures;
// - schedule params (rate) are runtime-only.
//
// DIAGNOSTICS POLICY
// ----------------------------------------------------------------------------
// User-facing problems leave the engine as `wgsl.diagnostic` /
// `compile.result` system events (see _emitDiagnosticOnce /
// _emitCompileResult); the host decides how to show them. The engine does not
// print them. `consoleMirror` is a TESTING flag, default false: flip it true
// while bug-hunting to also echo to the console. FormationPipelineStager and
// WGSLFormationBackend follow the same pattern.
// ============================================================================

import { FieldKernel } from './FieldKernel.js';
import { FieldRuntime } from './FieldRuntime.js';
import { normalizeEnum, enumConstants } from '../lang/lexiconQueries.js';
import {
  resolveEnumParam,
  resolveScaleParam,
  intContainmentReasons,
  storeContainmentReason,
} from './fieldParamNormalize.js';
import { UTO_DEFAULTS } from '../lang/UtoDefaults.js';
import { sizeIs3D } from './fieldDims.js';
import { DEFAULT_FIELD_NAME, THUMBNAIL_FIELD_NAME } from '../lang/UtoLexicon.js';

export class Field {

  /**
   * @param {object} utomata - parent Utomata instance.
   * @param {object} [config] - initial params (name, size, mode, scale, domain, program, ...).
   */
  constructor(utomata, config = {}) {
    this.utomata = utomata;
    this.device = utomata.device;

    // ---- identity / lifecycle ---------------------------------------------
    this._isAlive = true;
    this.name = config.name;

    // Internal/system fields (the default field) are always present but never
    // shown in user-facing lists and not user-deletable. See UtoLexicon.
    this.internal = config.internal === true || this.name === DEFAULT_FIELD_NAME
      || this.name === THUMBNAIL_FIELD_NAME;

    // ---- diagnostics dedup state (used by _emitDiagnosticOnce / _emit*) ----
    // Initialized before param normalization: normalizers may emit warnings.
    this.lastDiagnostics = [];
    this._lastDiagnosticKey = null;
    this._lastDiagnosticTime = 0;
    this._lastCompileResultKey = null;

    // ---- immutable params (throw if changed via update) -------------------
    this.size = this._containDepth(Array.isArray(config.size) ? [...config.size] : [256, 256, 1]);
    this.mode = this._normalizeMode(config.mode);
    this.store = this._normalizeStore(config.store);
    this.scale = this._normalizeScale(config.scale, this.mode);
    this.eps = this._normalizeEps(config.eps);

    // Requested (authored) values, kept separate from the EFFECTIVE
    // mode/store so containment demotions are never sticky: the guards
    // re-derive effective from requested on every update.
    this._requestedMode = this.mode;
    this._requestedStore = this.store;

    // ---- sampling params --------------------------------------------------
    this.coordDom = this._normalizeDomain(config.coordDom, "coordDom");
    this.stateDom = this._normalizeDomain(config.stateDom, "stateDom");
    this.sample = this._normalizeSample(config.sample);
    this.bound = this._normalizeBound(config.bound);

    // ---- scheduling -------------------------------------------------------
    this.rate = this._normalizeRate(config.rate);
    this._paused = false;

    // One-shot manual advance (DSL `step(#A)`). When armed, the next
    // encodeStep dispatches once even if the field is paused or off its rate
    // beat, then disarms. See stepOnce().
    this._stepOnceRequested = false;

    // ---- sampling-graph flag ------------------------------------------------
    // True = some field/formation samples this field's texels, so dynamic
    // non-self-reading fields must ping-pong (previous-tick stability).
    // Maintained by the orchestrator (_refreshExternallySampledFlags);
    // defaults to true — the safe direction — until the graph is computed.
    this._isExternallySampled = true;

    // ---- debug strings / AST (not used to build the program) --------------
    this.setSrc = typeof config.setSrc === "string" ? config.setSrc : "vec(0.0, 0.0, 0.0)";
    this.hasRun = config.hasRun !== false;
    this.runSrc = typeof config.runSrc === "string" ? config.runSrc : (this.hasRun ? this.setSrc : null);
    this.setAST = config.setAST ?? "vec(0.0, 0.0, 0.0)";
    this.runAST = config.runAST ?? "vec(0.0, 0.0, 0.0)";

    // ---- program IR (the thing the kernel compiles) -----------------------
    this.program = config.program || null;

    // ---- subordinate helpers (kernel + runtime) ---------------------------
    this._kernel = new FieldKernel(this);
    this._runtime = new FieldRuntime(this);

    // Apply dynamic options (rate, program, size). Must come after
    // _kernel/_runtime exist because update() may invalidate kernel candidates.
    this.update(config || {});

    // Allocate textures if none yet. (publicTex alone is not a valid
    // sentinel: FLOAT ping-pong fields have no mirror.)
    if (!this._runtime.publicTex && !this._runtime.readTex) {
      this._runtime._allocateTextures();
    }

    // Report size + initial step to internal field metadata.
    this.utomata.setInternalUniform(`field_${this.name}_size`, this.size);
    this.utomata.setInternalUniform(`field_${this.name}_step`, [0, 0, 0]);

    // Initial compilation. WebGPU shader/pipeline diagnostics are async, so we
    // kick a compile and chain set() after it accepts. The kernel owns its own
    // _compilePromise; we don't need to mirror it here.
    this._kernel.compileAsync()
      .then((ok) => {
        if (ok && this._isAlive) this.set();
        return ok;
      })
      .catch((err) => {
        this._emitDiagnosticOnce({
          kind: "javascript-exception",
          severity: "error",
          phase: "constructor.initialCompile",
          message: err?.message || String(err),
          stack: err?.stack,
        });
        return false;
      });
  }

  // ===========================================================================
  // Public API
  // ===========================================================================

  /**
   * Apply incoming config diffs.
   *
   * Returns a change policy:
   * - compileNeeded: kernel candidate must be rebuilt.
   * - setAfterCompile: run SET after that rebuild accepts.
   * - resourcePolicyChanged/sizeChanged: texture backing changed.
   */
  update(config = {}) {
    if (!this._isAlive) {
      return this._makeChangeResult();
    }

    const oldPolicy = this._getResourcePolicy();
    const oldBehavior = this._getBehaviorPolicy();
    const oldMode = this.mode;
    const oldStore = this.store;
    const oldScale = this.scale;
    const oldEps = this.eps;
    const oldSample = this.sample;
    const oldCoordDom = this.coordDom;
    const oldStateDom = this.stateDom;
    const oldBound = this.bound;

    const oldSize = this.size;
    const newSize = Array.isArray(config.size)
      ? this._containDepth([...config.size])
      : oldSize;

    let sizeChanged = false;
    if (
      newSize &&
      (newSize[0] !== oldSize[0] ||
        newSize[1] !== oldSize[1] ||
        newSize[2] !== oldSize[2])
    ) {
      this.size = [...newSize];
      sizeChanged = true;
    }

    if (Object.prototype.hasOwnProperty.call(config, "mode")) {
      this.mode = this._normalizeMode(config.mode);
      this._requestedMode = this.mode;
    }
    if (Object.prototype.hasOwnProperty.call(config, "store")) {
      this.store = this._normalizeStore(config.store);
      this._requestedStore = this.store;
    }
    if (Object.prototype.hasOwnProperty.call(config, "scale")) {
      this.scale = this._normalizeScale(config.scale, this.mode);
    }
    if (Object.prototype.hasOwnProperty.call(config, "eps")) {
      this.eps = this._normalizeEps(config.eps);
    }
    if (Object.prototype.hasOwnProperty.call(config, "sample")) this.sample = this._normalizeSample(config.sample);
    if (Object.prototype.hasOwnProperty.call(config, "coordDom")) this.coordDom = this._normalizeDomain(config.coordDom, "coordDom");
    if (Object.prototype.hasOwnProperty.call(config, "stateDom")) this.stateDom = this._normalizeDomain(config.stateDom, "stateDom");
    if (Object.prototype.hasOwnProperty.call(config, "bound")) {
      this.bound = this._normalizeBound(config.bound);
    }
    if (Object.prototype.hasOwnProperty.call(config, "rate")) this.rate = this._normalizeRate(config.rate);
    if (Object.prototype.hasOwnProperty.call(config, "hasRun")) this.hasRun = config.hasRun !== false;

    let programChanged = false;
    if (config.program) {
      if (this.program !== config.program) {
        this.program = config.program;
        programChanged = true;
      }
    }

    // INT containment: demote to FLOAT if the program/params need features
    // INT mode does not support yet. Runs after param absorption and before
    // change detection so a demotion flows through the normal mode-change
    // path (texture realloc + recompile).
    this._applyIntModeContainment();
    this._applyStoreContainment();

    const modeChanged = this.mode !== oldMode;
    const storeChanged = this.store !== oldStore;
    const scaleChanged = this.scale !== oldScale;
    const epsChanged =
      !oldEps ||
      this.eps[0] !== oldEps[0] ||
      this.eps[1] !== oldEps[1] ||
      this.eps[2] !== oldEps[2];
    const sampleChanged = this.sample !== oldSample;
    const coordDomChanged = this.coordDom !== oldCoordDom;
    const stateDomChanged = this.stateDom !== oldStateDom;
    const boundChanged = this.bound !== oldBound;
    const compileParamChanged =
      modeChanged ||
      storeChanged ||
      scaleChanged ||
      epsChanged ||
      sampleChanged ||
      coordDomChanged ||
      stateDomChanged ||
      boundChanged;
    const newPolicy = this._getResourcePolicy();
    const resourcePolicyChanged = newPolicy !== oldPolicy;
    const newBehavior = this._getBehaviorPolicy();
    const behaviorPolicyChanged = newBehavior !== oldBehavior;

    if (typeof config.setSrc === "string") this.setSrc = config.setSrc;
    if (Object.prototype.hasOwnProperty.call(config, "runSrc")) {
      this.runSrc = typeof config.runSrc === "string" ? config.runSrc : null;
    }
    if (Object.prototype.hasOwnProperty.call(config, "setAST")) this.setAST = config.setAST;
    if (Object.prototype.hasOwnProperty.call(config, "runAST")) this.runAST = config.runAST;

    // ---- react to changes -------------------------------------------------
    // NOTE: size change happens before kernel invalidation so the next compile
    // sees the new size in _makeKernelKey. There's still a known race: an
    // in-flight compile against the old size may still be running here, and
    // its bind groups (built later by runtime) would reference the new textures.
    // The supersession check in FieldKernel catches this only if the kernelKey
    // actually changed; size IS in the kernelKey, so we're fine.
    if (sizeChanged || modeChanged || storeChanged) {
      if (modeChanged || storeChanged) {
        // The last-good pipeline declares the OLD texture format (sample
        // type for mode, storage format for store); dispatching it against
        // the textures reallocated below is a WebGPU validation error.
        // Pause dispatch until the new candidate commits. (Also covers
        // INT->FLOAT and store containment demotions.)
        this._kernel.dropIncompatiblePipeline(
          modeChanged ? "mode changed" : "store changed"
        );
      }
      this._runtime._destroyTextures();
      this._runtime._destroyViewportTextures();
      this._runtime._allocateTextures();

      this.utomata.setInternalUniform(`field_${this.name}_size`, this.size);

      if (typeof this.utomata.onFieldResized === "function") {
        this.utomata.onFieldResized(this.name);
      }
    } else if (resourcePolicyChanged) {
      this._runtime._applyResourcePolicyChange();
    }


    const compileNeeded = sizeChanged || programChanged || compileParamChanged;

    if (compileNeeded) {
      this._kernel._invalidateKernelCandidate(
        [
          sizeChanged ? "size" : "",
          programChanged ? "program" : "",
          compileParamChanged ? "compile params" : "",
        ].filter(Boolean).join("+") + " changed"
      );
    }

    return this._makeChangeResult({
      sizeChanged,
      programChanged,
      compileParamChanged,
      resourcePolicyChanged,
      behaviorPolicyChanged,
      modeChanged,
      storeChanged,
      scaleChanged,
      sampleChanged,
      coordDomChanged,
      stateDomChanged,
      boundChanged,
      compileNeeded,
      setAfterCompile:
        sizeChanged ||
        resourcePolicyChanged ||
        (programChanged && oldBehavior === "FLOAT_STATIC_DIRECT" && newBehavior === "FLOAT_STATIC_DIRECT") ||
        modeChanged ||
        storeChanged ||
        scaleChanged ||
        stateDomChanged,
    });
  }

  /** Compatibility wrapper: starts a compile, returns the kernel's promise. */
  compile() { return this._kernel.compileAsync(); }

  /** Async form: explicit promise return. Pass { force: true } to ignore the rejected-cache. */
  compileAsync(options) { return this._kernel.compileAsync(options); }

  /** Run the SET kernel once. See FieldRuntime.set for options. */
  set(context) { return this._runtime.set(context); }

  /** Scheduler calls this per-tick. Field decides whether to actually dispatch. */
  encodeStep(encoder, tick, timeSeconds = 0) {
    return this._runtime.encodeStep(encoder, tick, timeSeconds);
  }

  /** Scheduler calls this after the tick to swap ping-pong and publish. */
  commitStep(tick, encoder = null) {
    return this._runtime.commitStep(tick, encoder);
  }

  /** Unpause (does not start the scheduler — only clears the per-field pause). */
  run() { this._paused = false; }

  /** Pause this field (the scheduler still ticks but encodeStep no-ops). */
  stop() { this._paused = true; }

  /**
   * Arm a single manual advance: the next tick dispatches one RUN for this
   * field even if it is paused or off its `rate` beat, then disarms. Does NOT
   * unpause — a stopped field takes exactly one step and stays stopped.
   *
   * The advance is deferred to the next tick rather than encoded inline
   * because triggers are evaluated AFTER encodeSimulationTick, and a second
   * RUN dispatch in the same encoder would clobber the phase-shared
   * `runUniformBuffer` the tick's own dispatch reads (queue.writeBuffer lands
   * before the command buffer executes). Deferring reuses the normal per-tick
   * path, which is already correct.
   */
  stepOnce() { this._stepOnceRequested = true; }

  /** Consume the one-shot advance flag. True iff a manual step was armed. */
  _consumeStepOnce() {
    const armed = this._stepOnceRequested;
    this._stepOnceRequested = false;
    return armed;
  }

  /**
   * Logical death: mark as not alive so it won't encode anymore. GPU resources
   * are left intact so any in-flight work can finish; call destroy() to free.
   */
  retireForDeferredDestroy() {
    this._isAlive = false;
    this._paused = true;
    this._stepOnceRequested = false;
    this._runtime._steppedThisTick = false;
  }

  /**
   * Depth normalization. Depth is a positive integer; > 1 makes the field
   * 3D (state textures allocate dimension "3d", kernels gain the z lane).
   * Unsupported combinations are handled by the policy rules (I32 + 3D
   * demotes to FLOAT).
   */
  _containDepth(size) {
    const z = Number(size[2] ?? 1);
    size[2] = Number.isFinite(z) ? Math.max(1, Math.trunc(z)) : 1;
    return size;
  }

  /**
   * THE single 3D branch point. All 3D behavior keys off this predicate;
   * scattered `size[2] > 1` checks at call sites are forbidden (enforced by
   * tests/node/test-3d-boundary.mjs).
   */
  _is3D() {
    return sizeIs3D(this.size);
  }

  /** Resize without going through update(). Destroys + reallocates textures. */
  resize(width, height = 1, depth = 1) {
    const contained = this._containDepth([width, height, depth]);
    depth = contained[2];
    if (width === this.size[0] && height === this.size[1] && depth === this.size[2]) return;
    this.size[0] = width;
    this.size[1] = height;
    this.size[2] = depth;

    this._runtime._destroyTextures();
    this._runtime._allocateTextures();
    this._kernel._invalidateKernelCandidate("resize");

    this.utomata.onFieldResized?.(this.name);
    this.utomata.setInternalUniform(`field_${this.name}_size`, this.size);
  }

  /** Free GPU resources. Idempotent. */
  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._isAlive = false;
    this._paused = true;
    this._stepOnceRequested = false;

    this._runtime._destroyTextures();
    if (this._runtime.viewportTextures) this._runtime._destroyViewportTextures();

    if (this._runtime._fallbackTexture) {
      this._runtime._fallbackTexture.destroy();
      this._runtime._fallbackTexture = null;
      this._runtime._fallbackTextureView = null;
    }

    // Per-phase uniform buffers (FieldRuntime constructor).
    this._runtime.runUniformBuffer?.destroy?.();
    this._runtime.setUniformBuffer?.destroy?.();
    this._runtime.runUniformBuffer = null;
    this._runtime.setUniformBuffer = null;

    // Drop references; the kernel's pipeline objects will be GC'd.
    this._kernel.kernel = null;
    this._kernel.pipeline = null;
    this._runtime.bindGroup = null;
    this.program = null;
  }

  // ---- public param accessors ----------------------------------------------

  getWidth() { return this.size[0]; }
  getHeight() { return this.size[1]; }
  getStep() { return this._runtime.step; }
  isPaused() { return this._paused; }
  getRate() { return this.rate; }
  getMode() { return this.mode ?? UTO_DEFAULTS.field.mode; }
  getScale() { return this.scale ?? UTO_DEFAULTS.field.scale; }
  getStore() { return this.store ?? UTO_DEFAULTS.field.store; }

  getSources() { return { set: this.setSrc, run: this.runSrc }; }

  /** Replace set/run sources and force a recompile. */
  setSources({ set, run }) {
    if (typeof set === "string") this.setSrc = set;
    if (typeof run === "string") this.runSrc = run || this.setSrc;
    this._kernel._invalidateKernelCandidate("sources changed");
    return this._kernel.compileAsync({ force: true });
  }

  setRate(rate) {
    this.rate = rate;
    // NOTE: this._updateInterval is never read elsewhere — likely vestigial,
    // kept for API parity with the pre-split version.
    this._updateInterval = this.rate && this.rate > 0 ? 1.0 / this.rate : null;
  }

  // ---- public texture accessors (delegate to runtime) ----------------------

  getTexture() { return this._runtime.getTexture(); }
  getTextureView() { return this._runtime.getTextureView(); }
  /** Parity-sampling read: { view, epoch }. See FieldRuntime.getPresentableRead. */
  getPresentableRead() { return this._runtime.getPresentableRead(); }
  getStateTextureView() { return this._runtime.getStateTextureView(); }
  getViewportTexture(name) { return this._runtime.getViewportTexture(name); }
  getViewportTextureView(name) { return this._runtime.getViewportTextureView(name); }
  getTextureDebugInfo(role) { return this._runtime.getTextureDebugInfo(role); }

  // ---- getter proxies for compatibility with code that reads field.<x> -----
  // Other engine classes (Scheduler, profiler, etc.) read these.
  // Internal: not part of the public API.

  get pipeline() { return this._kernel.pipeline; }
  get bindingLayout() { return this._kernel.bindingLayout; }
  get kernel() { return this._kernel.kernel; }
  get shaderModule() { return this._kernel.shaderModule; }
  get shaderCode() { return this._kernel.shaderCode; }
  get dependencies() { return this._kernel.dependencies; }
  get workgroupSizeX() { return this._kernel.workgroupSizeX; }
  get workgroupSizeY() { return this._kernel.workgroupSizeY; }
  get viewportSampleNames() { return this._kernel.viewportSampleNames; }
  get mirrorPublishPipeline() { return this._kernel.mirrorPublishPipeline; }
  get mirrorPublishShaderModule() { return this._kernel.mirrorPublishShaderModule; }

  get _compilePromise() { return this._kernel._compilePromise; }
  get _kernelDirty() { return this._kernel._kernelDirty; }
  get _lastRejectedKernelKey() { return this._kernel._lastRejectedKernelKey; }
  get _lastAcceptedKernelKey() { return this._kernel._lastAcceptedKernelKey; }

  get bindGroup() { return this._runtime.bindGroup; }
  get runBindGroup() { return this._runtime.runBindGroup; }
  get setBindGroup() { return this._runtime.setBindGroup; }
  get textureA() { return this._runtime.textureA; }
  get textureB() { return this._runtime.textureB; }
  get readTex() { return this._runtime.readTex; }
  get writeTex() { return this._runtime.writeTex; }
  get readView() { return this._runtime.readView; }
  get writeView() { return this._runtime.writeView; }
  get presentTex() { return this._runtime.presentTex; }
  get presentView() { return this._runtime.presentView; }
  get mirrorTex() { return this._runtime.mirrorTex; }
  get mirrorView() { return this._runtime.mirrorView; }
  get viewportTextures() { return this._runtime.viewportTextures; }
  get runUniformBuffer() { return this._runtime.runUniformBuffer; }
  get setUniformBuffer() { return this._runtime.setUniformBuffer; }
  get step() { return this._runtime.step; }
  set step(v) { this._runtime.step = v; }

  // ===========================================================================
  // Internal: queries / predicates
  // ===========================================================================

  /** Runtime private-state path: dynamic fields and self-read fields need it. */
  _isPingPong() {
    if (this.mode === "INT") return true;
    // 3D fields always ping-pong: FLOAT_DIRECT writes into the public
    // texture, which is 2D-shaped plumbing, so the single-texture
    // optimization does not apply to volumes.
    if (this._is3D()) return true;
    if (this.program && this.program.usesSelf) return true;
    // A dynamic field that does not read itself
    // needs ping-pong ONLY to give samplers a stable previous-tick texture.
    // If the dependency graph says nobody samples it, it writes in place
    // (single texture). The orchestrator owns the graph fact and pushes it
    // via setExternallySampled(); the default (true) is the safe direction.
    if (this._hasRunProgram()) return this._isExternallySampled !== false;
    return false;
  }

  /**
   * Sampling-graph seam. Called by the orchestrator whenever the
   * field/formation dependency graph changes. A policy flip transitions
   * textures LIVE, copying current state so live-coding (adding/removing a
   * sampler of this field) never resets the simulation.
   */
  setExternallySampled(sampled) {
    const next = Boolean(sampled);
    if (this._isExternallySampled === next) return;

    const oldPolicy = this._getResourcePolicy();
    this._isExternallySampled = next;
    if (!this._isAlive) return;

    const newPolicy = this._getResourcePolicy();
    if (newPolicy === oldPolicy) return;

    // Kernel is policy-agnostic for non-self-reading fields (no selfInput
    // binding either way), so this is a texture transition only — no
    // recompile, no pipeline drop.
    this._runtime._transitionResourcePolicy(oldPolicy, newPolicy);
  }

  _getResourcePolicy() {
    if (this.mode === "INT") return "INT_LEGACY";
    return this._isPingPong() ? "FLOAT_PINGPONG" : "FLOAT_DIRECT";
  }

  _getBehaviorPolicy() {
    if (this.mode === "INT") return "INT_LEGACY";
    if (this._isPingPong()) return "FLOAT_PINGPONG";
    // Dynamic single-texture (unsampled, not self-reading) is a
    // DISTINCT behavior from static-direct — it keeps running and must NOT
    // inherit the static-field "re-set() on program edit" rule in update()
    // (that would reset a live simulation's continuity).
    if (this._hasRunProgram()) return "FLOAT_DYNAMIC_DIRECT";
    return "FLOAT_STATIC_DIRECT";
  }

  _hasRunProgram() {
    return Boolean(this.program?.hasRun ?? this.hasRun);
  }

  _makeChangeResult(overrides = {}) {
    const result = {
      changed: false,
      sizeChanged: false,
      programChanged: false,
      compileParamChanged: false,
      resourcePolicyChanged: false,
      behaviorPolicyChanged: false,
      modeChanged: false,
      storeChanged: false,
      scaleChanged: false,
      sampleChanged: false,
      coordDomChanged: false,
      stateDomChanged: false,
      boundChanged: false,
      compileNeeded: false,
      setAfterCompile: false,
      ...overrides,
    };
    result.changed =
      result.sizeChanged ||
      result.programChanged ||
      result.compileParamChanged ||
      result.resourcePolicyChanged ||
      result.behaviorPolicyChanged;
    return result;
  }

  shouldStepOnTick(tick) { return tick % this.rate === 0; }

  _isUnitDomain() { return this.stateDom === "UNIT"; }
  _isSignedDomain() { return this.stateDom === "SIGNED"; }
  _isRealDomain() { return this.stateDom === "REAL"; }
  _isPowerOfTwo(n) { return Number.isInteger(n) && n > 0 && Math.log2(n) % 1 === 0; }

  // ===========================================================================
  // Internal: param normalization
  // ===========================================================================

  _normalizeScale(scale, _mode) {
    // Scale policy: scale is locked
    // project-wide; decision logic in fieldParamNormalize.js, loud warning
    // here (the side-effect half).
    const { value, coerced } = resolveScaleParam(scale);

    if (coerced) {
      this._emitDiagnosticOnce({
        kind: "utomata-config",
        severity: "warning",
        phase: "normalizeScale",
        message:
          `Field "${this.name}" requested scale ${scale}, but scale is ` +
          `currently locked to ${value} (fixed-point Q). Using ${value}.`,
      }, { consoleMirror: true });
    }
    return value;
  }

  /**
   * LEXICON BOUNDARY NOTE: Field's config is an INTERNAL API. The compiler
   * resolves authored DSL spellings to internal enum values exactly once
   * (normalizeEnum at the _readField* readers) and hands Field internal
   * values; UTO_DEFAULTS and system fields are internal-valued too. So the
   * enum normalizers below accept INTERNAL values first-class, plus authored
   * DSL spellings as a convenience for direct JS-API callers. Without the
   * internal acceptance, any enum whose dsl spelling differs from its
   * internal name (e.g. mode: F32 -> FLOAT) breaks every compiler-built
   * field — the two coincided historically, which masked this.
   */
  _normalizeEnumParam(kind, raw) {
    // Pure logic lives in fieldParamNormalize.js (headlessly unit-tested);
    // this wrapper exists so callers keep one seam on the Field.
    return resolveEnumParam(kind, raw);
  }

  _normalizeMode(mode) {
    // Field.mode is the internal ARITHMETIC value (FLOAT/INT) — the compiler
    // fans the authored `mode` knob (F32/I32/F16/U8) into it. JS-API callers
    // pass the internal value (or its F32/I32 spelling) directly.
    const resolved = this._normalizeEnumParam("arith", mode);
    if (resolved) return resolved;
    throw new Error(`[Field:${this.name}] Invalid arithmetic mode "${mode}". Use "FLOAT" or "INT".`);
  }

  _normalizeStore(store) {
    const resolved = this._normalizeEnumParam("store", store);
    if (resolved) return resolved;
    throw new Error(`[Field:${this.name}] Invalid store "${store}". Use "F32", "F16", or "U8".`);
  }

  /**
   * Per-channel comparison tolerance (vec3) for eql/lrg/sml. Accepts a vec3
   * array, or a scalar (splat). Non-finite/negative channels fall back to the
   * default and clamp to >= 0. Baked into the kernel as CMP_EPS.
   */
  _normalizeEps(eps) {
    const d = UTO_DEFAULTS.field.eps;
    if (eps == null) return [...d];
    const clamp = (n, i) => (Number.isFinite(n) && n >= 0 ? n : d[i]);
    if (Array.isArray(eps)) {
      return [clamp(eps[0], 0), clamp(eps[1], 1), clamp(eps[2], 2)];
    }
    const n = Number(eps);
    const v = Number.isFinite(n) && n >= 0 ? n : d[0];
    return [v, v, v];
  }

  /**
   * Store containment. Combinations that
   * cannot represent the field's values fall back to F32 — loudly, never
   * silently. NON-STICKY like the INT guard: effective store re-derives
   * from the requested store every update. Decision logic is pure
   * (fieldParamNormalize.storeContainmentReason, headlessly tested).
   */
  _applyStoreContainment() {
    const reason = storeContainmentReason({
      requestedStore: this._requestedStore,
      mode: this.mode,
      stateDom: this.stateDom,
    });

    const effective = reason ? "F32" : this._requestedStore;
    const demotedNow = effective !== this._requestedStore;
    const wasDemoted = this.store !== this._requestedStore;
    this.store = effective;

    if (demotedNow && !wasDemoted) {
      this._emitDiagnosticOnce({
        kind: "utomata-config",
        severity: "warning",
        phase: "storeContainment",
        message:
          `Field "${this.name}" requested store ${this._requestedStore} but reverted to F32: ${reason}.`,
      }, { consoleMirror: true });
    }
  }

  /**
   * INT-mode containment. Constructs INT cannot lower safely demote the field to FLOAT
   * instead of failing deep in the WGSL emitter, with a loud warning.
   *
   * NON-STICKY: the effective mode is RE-DERIVED from the
   * requested mode on every update, so removing the offending construct
   * restores INT — including via sparse JS-API patches that omit `mode`.
   * Decision logic is pure (fieldParamNormalize.intContainmentReasons,
   * headlessly tested); this method is the side-effect half.
   */
  _applyIntModeContainment() {
    const reasons = intContainmentReasons({
      requestedMode: this._requestedMode,
      stateDom: this.stateDom,
      hasLattices: Boolean(this.program?.lattices?.length),
      is3D: this._is3D(),
    });

    const effective = (this._requestedMode === "INT" && reasons.length === 0)
      ? "INT"
      : (this._requestedMode === "INT" ? "FLOAT" : this._requestedMode);

    const demotedNow = this._requestedMode === "INT" && effective === "FLOAT";
    const wasDemoted = this.mode !== this._requestedMode;
    this.mode = effective;

    if (demotedNow && !wasDemoted) {
      this._emitDiagnosticOnce({
        kind: "utomata-config",
        severity: "warning",
        phase: "intModeContainment",
        message:
          `Field "${this.name}" requested mode INT but reverted to FLOAT: ` +
          `${reasons.join("; ")}.`,
      }, { consoleMirror: true });
    }
  }

  _normalizeDomain(domain, kind = "stateDom") {
    // Spellings AND default sourced from the lexicon (null -> the canonical
    // default). Field does not get to pick its own domain default.
    // `kind` matters: coordDom is a DIFFERENT enum than stateDom (it has no
    // REAL — the lexicon enforces that). Validating coordDom against the
    // stateDom value set would let coordDom:REAL through here and fail deep
    // in the WGSL backend instead of loudly at this boundary.
    const resolved = this._normalizeEnumParam(kind, domain);
    if (resolved) return resolved;
    const allowed = Object.keys(enumConstants(kind)).join('", "');
    throw new Error(
      `[Field:${this.name}] Invalid ${kind} "${domain}". Use "${allowed}".`
    );
  }

  _normalizeSample(sample) {
    const resolved = this._normalizeEnumParam("sample", sample);
    if (resolved) return resolved;
    throw new Error(
      `[Field:${this.name}] Invalid sample "${sample}". Use "SOURCE" or "DEST".`
    );
  }

  _normalizeBound(bound) {
    const resolved = this._normalizeEnumParam("bound", bound);
    if (resolved) return resolved;
    throw new Error(
      `[Field:${this.name}] Invalid bounds "${bound}". Use "WRAP" or "CLAMP".`
    );
  }

  _normalizeRate(rate) {
    if (rate === undefined || rate === null) return UTO_DEFAULTS.field.every;
    if (!Number.isInteger(rate) || rate < 1) {
      throw new Error(
        `Field "${this.name}" has invalid rate: ${rate}. ` +
        `In the two-clock scheduler, rate must be a positive integer divider. ` +
        `Use rate: 1 to step every tick, rate: 2 to step every second tick, etc.`
      );
    }
    return rate;
  }

  // ===========================================================================
  // Internal: diagnostics emission
  // ===========================================================================
  // Used by FieldKernel during build. Kept on the facade so all field-level
  // events flow through one identity-aware path.

  /** Emit a wgsl.diagnostic event with field identity context. */
  _emitDiagnostic(diag) {
    const full = {
      field: this.name,
      source: {
        blockType: "field",
        field: this.name,
        mode: this.mode,
        stateDom: this.stateDom,
        scale: this.scale,
        ...(diag.source || {}),
      },
      ...diag,
    };
    this.utomata?._emitSystemEvent?.("wgsl.diagnostic", full, { source: `Field:${this.name}` });
    return full;
  }

  /** Same as _emitDiagnostic but suppresses repeats within throttleMs (default 1s). */
  _emitDiagnosticOnce(diag, { consoleMirror = false, eventMirror = true, throttleMs = 1000 } = {}) {
    const full = {
      field: this.name,
      source: {
        blockType: "field",
        field: this.name,
        mode: this.mode,
        stateDom: this.stateDom,
        scale: this.scale,
        ...(diag.source || {}),
      },
      ...diag,
    };

    const key = this._makeDiagnosticKey(full);
    const now = performance.now();
    const isDuplicate =
      this._lastDiagnosticKey === key &&
      now - this._lastDiagnosticTime < throttleMs;

    if (!isDuplicate) {
      this._lastDiagnosticKey = key;
      this._lastDiagnosticTime = now;

      if (consoleMirror) {
        if (full.severity === "error") {
          console.error(this._formatDiagnosticConsoleMessage(full), full);
        } else if (full.severity === "warning") {
          console.warn(this._formatDiagnosticConsoleMessage(full), full);
        } else {
          console.info(this._formatDiagnosticConsoleMessage(full), full);
        }
      }
    }

    if (eventMirror && !isDuplicate) {
      this.utomata?._emitSystemEvent?.("wgsl.diagnostic", full, { source: `Field:${this.name}` });
    }

    return full;
  }

  /** Emit a field.compile.result + compile.result event pair. Dedups identical payloads. */
  _emitCompileResult(status, payload = {}) {
    const full = {
      field: this.name,
      status,
      mode: this.mode,
      stateDom: this.stateDom,
      scale: this.scale,
      ...payload,
    };

    const key = this._makeCompileResultKey(status, payload);
    if (this._lastCompileResultKey === key) return;
    this._lastCompileResultKey = key;

    this.utomata?._emitSystemEvent?.("field.compile.result", full, { source: `Field:${this.name}` });
    this.utomata?._emitSystemEvent?.("compile.result", {
      kind: "field",
      target: this.name,
      ...full,
    }, { source: `Field:${this.name}` });
  }

  _makeDiagnosticKey(diag) {
    return [
      diag.kind || "",
      diag.severity || "",
      diag.phase || "",
      diag.message || "",
      diag.lineNum ?? "",
      diag.linePos ?? "",
      diag.offset ?? "",
      diag.length ?? "",
    ].join("|");
  }

  _makeCompileResultKey(status, payload = {}) {
    const firstDiagnostic = payload.diagnostics?.[0];
    return JSON.stringify({
      field: this.name,
      status,
      message: firstDiagnostic?.message || "",
      phase: firstDiagnostic?.phase || "",
      codeHash: payload.code ? this._hashString(payload.code) : "",
    });
  }

  _formatDiagnosticConsoleMessage(full) {
    const msg = full.message || "";
    const compact = msg.length > 500 ? msg.slice(0, 500) + "…" : msg;
    return `[Field:${this.name}] ${full.phase}: ${compact}`;
  }

  /** FNV-1a 32-bit. Used only for dedup keys, not for cache identity. */
  _hashString(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(16);
  }
}
