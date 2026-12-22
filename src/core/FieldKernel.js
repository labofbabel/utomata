/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FieldKernel.js
// ============================================================================
// One of three classes that make up a Field. Owns the compile pipeline:
// WGSL emission, shader module + diagnostics, compute pipeline creation,
// candidate supersession, and (in INT mode) the mirror publish pipeline.
//
// Reads field params (mode/scale/domain/size/program/etc.) via `this.field`.
// Writes compile outputs (pipeline, shaderModule, kernel, bindingLayout,
// dependencies, viewportSampleNames, workgroup sizes) onto itself. The
// runtime reads those outputs via `field._kernel.<thing>`.
//
// Does not own or touch GPU textures, bind groups, or dispatch. Those live
// on FieldRuntime. Does not emit field-level events directly — uses the
// facade's _emitDiagnosticOnce / _emitCompileResult so identity stays in
// one place.
// ============================================================================

import { WGSLFieldBackend } from '../wgsl/WGSLFieldBackend.js';
import { UTO_DEFAULTS } from '../lang/UtoDefaults.js';
// [PROFILER]
import { djb2Hex } from './UtoProfiler.js';

export class FieldKernel {

  /**
   * @param {import('./Field.js').Field} field - parent facade.
   */
  constructor(field) {
    this.field = field;

    // ---- compiled outputs (read by runtime) ---------------------------------
    this.kernel = null;             // { code, bindingLayout, dependencies, workgroupSizeX/Y, ... }
    this.shaderCode = null;
    this.shaderModule = null;
    this.pipeline = null;
    this.bindingLayout = null;
    this.dependencies = [];
    this.viewportSampleNames = [];
    this.workgroupSizeX = 8;
    this.workgroupSizeY = 8;
    this.workgroupSizeZ = 1;

    // ---- INT-mode mirror publish (compiled outputs) -------------------------
    this.mirrorPublishShaderModule = null;
    this.mirrorPublishPipeline = null;

    // ---- candidate / supersession state -------------------------------------
    this._kernelDirty = true;
    this._compilePromise = null;
    this._inFlightKernelKey = null;
    this._pendingRecompile = false;
    this._lastAcceptedKernelKey = null;
    this._lastRejectedKernelKey = null;
    this._kernelInvalidationReason = null;
  }

  // ---------------------------------------------------------------------------
  // Compile entrypoint
  // ---------------------------------------------------------------------------

  /**
   * Rebuild the compute pipeline if dirty. Returns a Promise<boolean> indicating
   * whether a usable pipeline is present after the call.
   *
   * Coalesces concurrent calls: a second call while one is in flight either
   * returns the in-flight promise (same candidate) or sets a trailing-edge
   * flag so a fresh build runs after the in-flight one resolves (different
   * candidate). Stale builds whose kernelKey no longer matches current state
   * are refused at commit time inside _buildKernelSafely (see Supersession).
   */
  async compileAsync({ force = false } = {}) {
    const field = this.field;
    if (!field._isAlive) return false;

    if (!this._kernelDirty && this.pipeline) {
      // [PROFILER] short-circuit: kernelKey matched, no recompile needed
      field.utomata?.profiler?.mark("field.compileCycle", {
        field: field.name,
        status: "cache-hit",
      });
      return true;
    }

    const kernelKey = this._makeKernelKey();

    // [PROFILER] full per-field compile cycle (WGSL emit + shader module + pipeline)
    const __profCycle = field.utomata?.profiler?.start("field.compileCycle", {
      field: field.name,
    });

    // This exact candidate already failed. Do not retry every frame.
    if (!force && this._lastRejectedKernelKey === kernelKey) {
      __profCycle?.end({ status: "rejected-cached" });
      return Boolean(this.pipeline);
    }

    if (this._compilePromise) {
      // In-flight build exists. Trailing-edge re-compile if the new candidate
      // differs from the one currently building.
      if (kernelKey !== this._inFlightKernelKey) {
        this._pendingRecompile = true;
      }
      __profCycle?.end({ status: "coalesced" });
      return this._compilePromise;
    }

    this._inFlightKernelKey = kernelKey;
    this._compilePromise = this._buildKernelSafely({ kernelKey })
      .then((ok) => {
        const diagnostics = field.lastDiagnostics || [];

        if (ok) {
          this._markKernelCandidateAccepted(kernelKey, diagnostics);
          return true;
        }

        // Superseded (newer candidate present) — do not blacklist; leave
        // _kernelDirty true so trailing-edge re-compile runs the latest.
        if (this._makeKernelKey() !== kernelKey) {
          this._kernelDirty = true;
          return Boolean(this.pipeline);
        }

        this._markKernelCandidateRejected(kernelKey, diagnostics);
        return Boolean(this.pipeline);
      })
      .catch((err) => {
        const diag = field._emitDiagnosticOnce({
          kind: "javascript-exception",
          severity: "error",
          phase: "compileAsync",
          message: err?.message || String(err),
          stack: err?.stack,
        });
        this._markKernelCandidateRejected(kernelKey, [diag]);
        return Boolean(this.pipeline);
      })
      .finally(() => {
        this._compilePromise = null;
        this._inFlightKernelKey = null;

        // [PROFILER] close full cycle. Status reflects what _markKernel* set.
        const status =
          this._lastAcceptedKernelKey === kernelKey ? "accepted" :
          this._lastRejectedKernelKey === kernelKey ? "rejected" :
          this._kernelDirty ? "superseded" : "unknown";
        __profCycle?.end({ status });

        const wantsRecompile = this._pendingRecompile;
        this._pendingRecompile = false;

        if (wantsRecompile && field._isAlive && this._kernelDirty) {
          // [PROFILER] mark trailing-edge recompile
          field.utomata?.profiler?.mark("field.recompile.trailing", {
            field: field.name,
          });
          this.compileAsync();
        }
      });

    return this._compilePromise;
  }

  // ---------------------------------------------------------------------------
  // Candidate / kernelKey state
  // ---------------------------------------------------------------------------

  /** Build a stable identity for the current program + params. */
  _makeKernelKey(program = this.field.program) {
    const field = this.field;
    try {
      return JSON.stringify({
        name: field.name,
        mode: field.mode,
        store: field.store,
        sample: field.sample,
        coordDom: field.coordDom,
        stateDom: field.stateDom,
        bound: field.bound,
        scale: field.scale,
        eps: field.eps,
        size: field.size,
        program,
      });
    } catch (_) {
      // NOTE: JSON.stringify can throw on circular IR. The fallback key changes
      // every call (Date.now) so it forces a recompile rather than caching wrong.
      return `${field.name}:${field.mode}:${field.stateDom}:${field.scale}:${Date.now()}`;
    }
  }

  /**
   * MODE-CHANGE SEAM: drop compiled outputs
   * that are incompatible with the field's current params. A mode change
   * reallocates textures synchronously (rgba32float <-> rgba32sint) while
   * the recompile is async; the usual "keep dispatching last-good while
   * recompiling" behavior would bind the old mode's pipeline against the
   * new mode's textures — a WebGPU validation error every frame until the
   * new candidate commits. Instead: no pipeline, no dispatch, until the
   * matching candidate lands. (In-flight builds of the old mode are refused
   * at commit by the supersession check — mode is part of the kernelKey.)
   */
  dropIncompatiblePipeline(reason = "mode changed") {
    this.pipeline = null;
    this.shaderModule = null;
    this.kernel = null;
    this.bindingLayout = null;
    this.mirrorPublishPipeline = null;
    this.mirrorPublishShaderModule = null;
    this.field._runtime?._dispatchBindGroups?.clear();
    this._invalidateKernelCandidate(reason);
  }

  /** Mark the current candidate as invalid so the next compile actually runs. */
  _invalidateKernelCandidate(reason = "unknown") {
    this._kernelDirty = true;
    this._lastRejectedKernelKey = null;
    // Reset diagnostic dedup so the new candidate's diagnostics aren't suppressed.
    this.field._lastDiagnosticKey = null;
    this.field._lastDiagnosticTime = 0;
    this.field._lastCompileResultKey = null;
    this._kernelInvalidationReason = reason;
  }

  _markKernelCandidateAccepted(kernelKey, diagnostics = []) {
    this._kernelDirty = false;
    this._lastAcceptedKernelKey = kernelKey;
    this._lastRejectedKernelKey = null;
    this.field.lastDiagnostics = diagnostics;
  }

  _markKernelCandidateRejected(kernelKey, diagnostics = []) {
    this._kernelDirty = false;
    this._lastRejectedKernelKey = kernelKey;
    this.field.lastDiagnostics = diagnostics;
  }

  // ---------------------------------------------------------------------------
  // Build pipeline (the long one)
  // ---------------------------------------------------------------------------

  /**
   * Build a complete pipeline candidate from the current program. Returns true
   * if committed, false on rejection or supersession. Emits diagnostics and a
   * field.compile.result event in all outcomes.
   */
  async _buildKernelSafely({ kernelKey = null } = {}) {
    const field = this.field;
    if (!field._isAlive) return false;

    if (!field.program) {
      const diag = field._emitDiagnosticOnce({
        kind: "utomata-lowering",
        severity: "warning",
        phase: "_buildKernelSafely",
        message: `_buildKernelSafely called with no program.`,
      });
      field.lastDiagnostics = [diag];
      return false;
    }

    const device = field.device;
    const diagnostics = [];
    const report = (diag) => {
      const full = field._emitDiagnosticOnce(diag);
      diagnostics.push(full);
      return full;
    };

    let program;
    let kernel;
    let shaderModule;
    let pipeline;
    let mirrorPublishShaderModule = null;
    let mirrorPublishPipeline = null;

    // ---- 1. Normalize/copy program IR -------------------------------------
    try {
      program = { ...field.program };

      const sz = Array.isArray(program.size) ? program.size : field.size;
      program.size = sz;
      if (program.width == null) program.width = sz[0] ?? field.size[0];
      if (program.height == null) program.height = sz[1] ?? field.size[1];

      if (!Array.isArray(program.functions)) program.functions = Array.from(program.functions || []);
      if (!Array.isArray(program.uniforms)) program.uniforms = Array.from(program.uniforms || []);
      if (!program.aliases) program.aliases = {};
      if (!Array.isArray(program.dependencies)) program.dependencies = Array.from(program.dependencies || []);

      program.viewportNames = program.viewportDependencies || [];

      // Look up each referenced field's public policy so the WGSL emitter can
      // sample/query the source field in that field's own convention.
      const policyDepNames = new Set([
        ...program.dependencies,
        ...(program.fieldParamDependencies || []),
      ]);
      const dependencyModes = {};
      const dependencyScales = {};
      const dependencyDims = {};
      const dependencyCoordDoms = {};
      const dependencyStateDoms = {};
      const dependencyBounds = {};
      for (const depName of policyDepNames) {
        const depField =
          typeof field.utomata.getFieldForLookup === "function"
            ? field.utomata.getFieldForLookup(depName)
            : field.utomata.getField?.(depName);
        dependencyModes[depName] = depField?.getMode?.() ?? UTO_DEFAULTS.field.mode;
        dependencyScales[depName] = depField?.getScale?.() ?? UTO_DEFAULTS.field.scale;
        const depDim = Array.isArray(depField?.dim)
          ? depField.dim
          : depField?.size;
        dependencyDims[depName] = Array.isArray(depDim)
          ? [...depDim]
          : [...UTO_DEFAULTS.field.dim];
        dependencyCoordDoms[depName] = depField?.coordDom ?? UTO_DEFAULTS.field.coordDom;
        dependencyStateDoms[depName] = depField?.stateDom ?? UTO_DEFAULTS.field.stateDom;
        dependencyBounds[depName] = depField?.bound ?? UTO_DEFAULTS.field.bound;
      }
      program.dependencyModes = dependencyModes;
      program.dependencyScales = dependencyScales;
      program.dependencyDims = dependencyDims;
      program.dependencyCoordDoms = dependencyCoordDoms;
      program.dependencyStateDoms = dependencyStateDoms;
      program.dependencyBounds = dependencyBounds;
    } catch (err) {
      report({
        kind: "utomata-program-normalization",
        severity: "error",
        phase: "normalizeProgram",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      field._emitCompileResult("rejected", { diagnostics });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    // ---- 2. Emit WGSL source ----------------------------------------------
    // [PROFILER] sync WGSL emit
    const __profEmit = field.utomata?.profiler?.start("field.wgslEmit", { field: field.name });
    try {
      kernel = WGSLFieldBackend.compile({
        program,
        uniforms: field.utomata.listUniforms?.() ?? [],
        uniformBindings: field.utomata.getUniformBindings?.(program.uniforms) ?? [],
        mode: field.mode,
        store: field.store,
        scale: field.scale,
        eps: field.eps,
        stateDom: field.stateDom,
        coordDom: field.coordDom,
        bound: field.bound,
        sample: field.sample,
        depth: field.size?.[2] ?? 1,
      });
      __profEmit?.end({ wgslChars: kernel?.code?.length ?? 0 });
    } catch (err) {
      __profEmit?.end({ error: true });
      report({
        kind: "utomata-lowering",
        severity: "error",
        phase: "WGSLFieldBackend.compile",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      field._emitCompileResult("rejected", { diagnostics, program });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    const shaderCode = kernel.code;

    // ---- 3. Create shader module under validation scope -------------------
    // [PROFILER] shader module create + getCompilationInfo (phases 3+4)
    const __profShader = field.utomata?.profiler?.start("field.shaderModule", { field: field.name });
    try {
      device.pushErrorScope("validation");
      shaderModule = device.createShaderModule({
        label: `Field:${field.name}/main-module`,
        code: shaderCode,
      });
      const shaderScopeError = await device.popErrorScope();
      if (shaderScopeError) {
        report({
          kind: "webgpu-validation",
          severity: "error",
          phase: "createShaderModule",
          message: shaderScopeError.message,
        });
        field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
        field.lastDiagnostics = diagnostics;
        return false;
      }
    } catch (err) {
      report({
        kind: "javascript-exception",
        severity: "error",
        phase: "createShaderModule",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    // ---- 4. Read WGSL compiler diagnostics --------------------------------
    try {
      if (typeof shaderModule.getCompilationInfo === "function") {
        const info = await shaderModule.getCompilationInfo();
        for (const msg of info.messages || []) {
          report({
            kind: "wgsl-compilation",
            severity:
              msg.type === "error" ? "error" :
                msg.type === "warning" ? "warning" :
                  "info",
            phase: "getCompilationInfo",
            message: msg.message,
            lineNum: msg.lineNum,
            linePos: msg.linePos,
            offset: msg.offset,
            length: msg.length,
          });
        }
      }
    } catch (err) {
      report({
        kind: "javascript-exception",
        severity: "warning",
        phase: "getCompilationInfo",
        message: err?.message || String(err),
        stack: err?.stack,
      });
    }

    // [PROFILER] close shaderModule phase
    __profShader?.end({ wgslChars: shaderCode?.length ?? 0 });

    if (diagnostics.some(d => d.severity === "error")) {
      field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    // ---- 5. Create compute pipeline under validation scope ----------------
    // [PROFILER] THE critical probe: createComputePipelineAsync wall-clock.
    const wgslHash = djb2Hex(shaderCode || "");
    const __profPipeline = field.utomata?.profiler?.start("field.pipeline", {
      field: field.name,
      wgslHash,
      wgslChars: shaderCode?.length ?? 0,
      phase: "main",
    });
    try {
      // push → issue → pop with no await in between (see the note on error
      // scopes in docs/API.md): another library on a shared device must not be
      // able to interleave its own scopes with ours.
      device.pushErrorScope("validation");
      const pending = device.createComputePipelineAsync({
        label: `Field:${field.name}/main-pipeline`,
        layout: "auto",
        compute: { module: shaderModule, entryPoint: "main" },
      });
      const pendingScope = device.popErrorScope();
      pipeline = await pending;
      __profPipeline?.end({});

      const pipelineScopeError = await pendingScope;
      if (pipelineScopeError) {
        report({
          kind: "webgpu-validation",
          severity: "error",
          phase: "createComputePipelineAsync",
          message: pipelineScopeError.message,
        });
        field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
        field.lastDiagnostics = diagnostics;
        return false;
      }
    } catch (err) {
      __profPipeline?.end({ error: true });
      report({
        kind: "javascript-exception",
        severity: "error",
        phase: "createComputePipelineAsync",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    // ---- 6. INT mode: build mirror publish pipeline as candidate ----------
    if (field.mode === "INT") {
      const mirrorResult = await this._buildIntMirrorPublishPipelineSafely();
      if (!mirrorResult.ok) {
        for (const d of mirrorResult.diagnostics || []) diagnostics.push(d);
        field._emitCompileResult("rejected", { diagnostics, code: shaderCode });
        field.lastDiagnostics = diagnostics;
        return false;
      }
      mirrorPublishShaderModule = mirrorResult.shaderModule;
      mirrorPublishPipeline = mirrorResult.pipeline;
    }

    // ---- 7. Commit candidate ----------------------------------------------
    // Supersession check: if a newer candidate arrived while this build was
    // in flight, refuse to commit. The trailing-edge re-compile in compileAsync()
    // will run the new one.
    if (kernelKey !== null && this._makeKernelKey() !== kernelKey) {
      // [PROFILER] mark superseded build (work done but not committed)
      field.utomata?.profiler?.mark("field.superseded", {
        field: field.name,
        wgslChars: shaderCode?.length ?? 0,
      });
      field._emitCompileResult("superseded", { diagnostics, code: shaderCode });
      field.lastDiagnostics = diagnostics;
      return false;
    }

    // Commit. Field is mutated only here (program may have moved during build,
    // but supersession check above guarantees current program == built program).
    field.program = program;

    this.kernel = kernel;
    this.shaderCode = shaderCode;
    this.bindingLayout = kernel.bindingLayout;
    this.dependencies = kernel.dependencies || [];
    this.workgroupSizeX = kernel.workgroupSizeX ?? 8;
    this.workgroupSizeY = kernel.workgroupSizeY ?? 8;
    this.workgroupSizeZ = kernel.workgroupSizeZ ?? 1;
    this.shaderModule = shaderModule;
    this.pipeline = pipeline;
    this.viewportSampleNames = program.viewportNames;

    if (field.mode === "INT") {
      this.mirrorPublishShaderModule = mirrorPublishShaderModule;
      this.mirrorPublishPipeline = mirrorPublishPipeline;
      // NOTE: mirror bind group is owned by FieldRuntime; it rebuilds lazily.
      field._runtime.mirrorPublishBindGroup = null;
    } else {
      this.mirrorPublishShaderModule = null;
      this.mirrorPublishPipeline = null;
      field._runtime.mirrorPublishBindGroup = null;
    }

    // Bind group is invalidated on every commit since pipeline changed.
    field._runtime.bindGroup = null;
    field._runtime.runBindGroup = null;
    field._runtime.setBindGroup = null;
    field._runtime.uniformBindGroup = null;
    field._runtime._dispatchBindGroups?.clear();

    field.lastDiagnostics = diagnostics;

    field._emitCompileResult(
      diagnostics.some(d => d.severity === "warning") ? "accepted-with-warnings" : "accepted",
      { diagnostics, code: shaderCode }
    );

    return true;
  }

  // ---------------------------------------------------------------------------
  // INT mode: mirror publish pipeline (the one that copies int state to float)
  // ---------------------------------------------------------------------------

  /** Build the mirror-publish compute pipeline. Same shape as the main build. */
  async _buildIntMirrorPublishPipelineSafely() {
    const field = this.field;
    const device = field.device;
    const diagnostics = [];

    const report = (diag) => {
      const full = field._emitDiagnosticOnce({
        ...diag,
        source: {
          blockType: "field",
          field: field.name,
          mode: field.mode,
          stateDom: field.stateDom,
          pipeline: "int-mirror-publish",
        },
      });
      diagnostics.push(full);
      return full;
    };

    const code = this._buildUintMirrorPublishCode();

    let shaderModule;
    let pipeline;

    try {
      device.pushErrorScope("validation");
      shaderModule = device.createShaderModule({
        label: `Field:${field.name}/int/mirror-publish-module`,
        code,
      });
      const shaderScopeError = await device.popErrorScope();
      if (shaderScopeError) {
        report({
          kind: "webgpu-validation",
          severity: "error",
          phase: "mirror.createShaderModule",
          message: shaderScopeError.message,
        });
        return { ok: false, diagnostics, shaderModule: null, pipeline: null };
      }
    } catch (err) {
      report({
        kind: "javascript-exception",
        severity: "error",
        phase: "mirror.createShaderModule",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      return { ok: false, diagnostics, shaderModule: null, pipeline: null };
    }

    try {
      if (typeof shaderModule.getCompilationInfo === "function") {
        const info = await shaderModule.getCompilationInfo();
        for (const msg of info.messages || []) {
          report({
            kind: "wgsl-compilation",
            severity:
              msg.type === "error" ? "error" :
                msg.type === "warning" ? "warning" :
                  "info",
            phase: "mirror.getCompilationInfo",
            message: msg.message,
            lineNum: msg.lineNum,
            linePos: msg.linePos,
            offset: msg.offset,
            length: msg.length,
          });
        }
      }
    } catch (err) {
      report({
        kind: "javascript-exception",
        severity: "warning",
        phase: "mirror.getCompilationInfo",
        message: err?.message || String(err),
        stack: err?.stack,
      });
    }

    if (diagnostics.some(d => d.severity === "error")) {
      return { ok: false, diagnostics, shaderModule: null, pipeline: null };
    }

    try {
      device.pushErrorScope("validation");
      const pending = device.createComputePipelineAsync({
        label: `Field:${field.name}/int/mirror-publish-pipeline`,
        layout: "auto",
        compute: { module: shaderModule, entryPoint: "main" },
      });
      const pendingScope = device.popErrorScope();
      pipeline = await pending;
      const pipelineScopeError = await pendingScope;
      if (pipelineScopeError) {
        report({
          kind: "webgpu-validation",
          severity: "error",
          phase: "mirror.createComputePipelineAsync",
          message: pipelineScopeError.message,
        });
        return { ok: false, diagnostics, shaderModule: null, pipeline: null };
      }
    } catch (err) {
      report({
        kind: "javascript-exception",
        severity: "error",
        phase: "mirror.createComputePipelineAsync",
        message: err?.message || String(err),
        stack: err?.stack,
      });
      return { ok: false, diagnostics, shaderModule: null, pipeline: null };
    }

    return { ok: true, diagnostics, shaderModule, pipeline };
  }

  /**
   * WGSL for the int-state → float-mirror publish kernel.
   * Q is injected from Field.scale. Scale is currently locked project-wide
   * to 65536 (see Field._normalizeScale), so
   * this is the default in practice — but the injection keeps the mirror
   * correct if/when the lock is lifted.
   */
  _buildUintMirrorPublishCode() {
    return /* wgsl */`
const Q : i32 = ${Math.trunc(this.field.scale)};

@group(0) @binding(0)
var stateTex : texture_2d<i32>;

@group(0) @binding(1)
var mirrorTex : texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(mirrorTex);

  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }

  let p = vec2<i32>(i32(gid.x), i32(gid.y));

  // Native int state is now rgba32sint, so textureLoad returns vec4<i32>.
  let s = textureLoad(stateTex, p, 0);

  textureStore(
    mirrorTex,
    p,
    vec4<f32>(
      f32(s.r) / f32(Q),
      f32(s.g) / f32(Q),
      f32(s.b) / f32(Q),
      1.0
    )
  );
}
`;
  }
}
