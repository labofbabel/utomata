/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FormationPipelineStager.js
// =============================================================================
// Shared "candidate staging" engine for formation render pipelines.
//
// Build a NEW pipeline candidate, validate it (WGSL + pipeline) under WebGPU
// error scopes, and hand it back only if every stage passes. A malformed shader
// becomes a diagnostic, never a thrown/uncaught error — so the last-good
// pipeline keeps rendering instead of the host crashing.
//
// Extracted from SurfaceFormation (the reference implementation) so both
// SurfaceFormation and InstanceFormation share one engine. Per-formation
// specifics are provided as hooks; everything generic lives here:
//   - candidate orchestration (in-flight promise dedup, retry suppression)
//   - error-scope wrapping of createShaderModule + createRenderPipelineAsync
//   - getCompilationInfo scan
//   - diagnostic + compile.result emission (with dedup)
//
// Hooks (all per-build):
//   lower({ report, fail }) -> kernel { code, bindingLayout, ... }   (step 1)
//   makeLayouts(kernel, { report, fail }) -> layouts                 (step 2)
//   makePipeline({ device, shaderModule, layouts, kernel, outputs }) -> Promise<pipeline> (step 5)
//   outputs() -> the sets of outputs to build a pipeline for (viewportOutputs.js)
//   built() / addPipeline(outputs, pipeline)    one more, for the committed shader
//   currentKey() -> the key of what the formation wants now          (step 6)
//   commit({ kernel, layouts, shaderModule, pipelines })             (step 6, on accept)
//   onReject()                                                       (on any rejection)
//
// `fail(diag)` reports a diagnostic and aborts the current build (the hook
// should call it instead of throwing for an expected failure).
//
// DIAGNOSTICS POLICY
// -----------------------------------------------------------------------------
// ALL user-facing problems leave the engine as `wgsl.diagnostic` /
// `compile.result` system events (via emitDiagnosticOnce / emitCompileResult);
// the host decides how to show them. `consoleMirror` (see emitDiagnosticOnce)
// is a TESTING flag, default false: flip it true while bug-hunting to also echo
// to the console. This matches Field/_emitDiagnosticOnce, which is the reference for the pattern.
// =============================================================================

const STOP = Symbol("formation-pipeline-stop");

export class FormationPipelineStager {
   constructor({ name, formationType, utomata }) {
      this.name = name;
      this.formationType = formationType; // "SURFACE" | "INSTANCE"
      this.utomata = utomata;

      // candidate lifecycle
      this._pipelinePromise = null;
      this.building = null;      // the lowered shader of the build under way
      this._lastRejectedPipelineKey = null;
      this._lastAcceptedPipelineKey = null;
      this.lastDiagnostics = [];

      // diagnostic / compile-result dedup
      this._lastDiagnosticKey = null;
      this._lastDiagnosticTime = 0;
      this._lastCompileResultKey = null;
   }

   // ==========================================================================
   // Candidate gating
   // ==========================================================================

   /**
    * Launch a candidate build if one isn't already in flight and this exact key
    * hasn't already been rejected. Idempotent per frame.
    */
   request(device, pipelineKey, hooks) {
      if (this._lastRejectedPipelineKey === pipelineKey) return;
      if (this._pipelinePromise) return;

      this._pipelinePromise = this._run(device, pipelineKey, hooks).finally(() => {
         this._pipelinePromise = null;
         this.building = null;
         this.utomata?.programState?.buildEnded();
      });
   }

   /**
    * Build the committed shader's pipeline for another set of outputs: a field
    * started to read a viewport's depth or normals.
    */
   add(device, outputs, hooks) {
      if (this._pipelinePromise) return;
      const { kernel, layouts, shaderModule } = hooks.built();
      this._pipelinePromise = hooks.makePipeline({ device, shaderModule, layouts, kernel, outputs })
         .catch((err) => {
            this.emitDiagnosticOnce({
               kind: "javascript-exception",
               severity: "error",
               phase: "formation.createRenderPipelineAsync",
               message: err?.message || String(err),
            });
            return null;   // not tried again until the shader changes
         })
         .then((pipeline) => hooks.addPipeline(outputs, pipeline))
         .finally(() => { this._pipelinePromise = null; });
   }

   /** Reset so the next request() actually rebuilds (program/size changed). */
   invalidate(reason = "unknown") {
      this._lastRejectedPipelineKey = null;
      this._lastDiagnosticKey = null;
      this._lastDiagnosticTime = 0;
      this._lastCompileResultKey = null;
      this._invalidationReason = reason;
   }

   destroy() {
      this._pipelinePromise = null;
      this._lastRejectedPipelineKey = null;
      this._lastAcceptedPipelineKey = null;
   }

   // ==========================================================================
   // Orchestration (6 stages)
   // ==========================================================================

   async _run(device, pipelineKey, hooks) {
      const diagnostics = [];

      const report = (diag) => {
         const full = this.emitDiagnosticOnce(diag);
         diagnostics.push(full);
         return full;
      };

      const fail = (diag) => {
         report(diag);
         throw STOP;
      };

      const reject = (extra = {}) => {
         this.lastDiagnostics = diagnostics;
         this._markRejected(pipelineKey, diagnostics);
         this.emitCompileResult("rejected", { diagnostics, ...extra });
         hooks.onReject?.();
         return false;
      };

      if (!device) {
         report({
            kind: "formation-runtime",
            severity: "error",
            phase: `${this.formationType} pipeline`,
            message: "no device.",
         });
         return reject();
      }

      // ----- 1. WGSL lowering -----
      let kernel;
      try {
         kernel = hooks.lower({ report, fail });
      } catch (err) {
         if (err !== STOP) {
            report({
               kind: "javascript-exception",
               severity: "error",
               phase: "formation.lower",
               message: err?.message || String(err),
               stack: err?.stack,
            });
         }
         return reject();
      }
      if (!kernel) return reject();
      this.building = kernel;
      // Taken after lowering, which may complete the program (fieldDeps).
      const builtKey = hooks.currentKey();

      // ----- 2. Bind group / pipeline layouts -----
      let layouts;
      try {
         layouts = hooks.makeLayouts(kernel, { report, fail });
      } catch (err) {
         if (err !== STOP) {
            report({
               kind: "javascript-exception",
               severity: "error",
               phase: "formation.makeLayouts",
               message: err?.message || String(err),
               stack: err?.stack,
            });
         }
         return reject();
      }
      if (!layouts) return reject();

      const code = kernel.code;

      // ----- 3. Shader module under validation scope -----
      let shaderModule;
      try {
         device.pushErrorScope("validation");
         shaderModule = device.createShaderModule({
            label: `Formation:${this.name}/module`,
            code,
         });
         const scopeError = await device.popErrorScope();
         if (scopeError) {
            report({
               kind: "webgpu-validation",
               severity: "error",
               phase: "formation.createShaderModule",
               message: scopeError.message,
            });
            return reject({ code });
         }
      } catch (err) {
         report({
            kind: "javascript-exception",
            severity: "error",
            phase: "formation.createShaderModule",
            message: err?.message || String(err),
            stack: err?.stack,
         });
         return reject({ code });
      }

      // ----- 4. WGSL compiler diagnostics -----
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
                  phase: "formation.getCompilationInfo",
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
            phase: "formation.getCompilationInfo",
            message: err?.message || String(err),
            stack: err?.stack,
         });
      }

      if (diagnostics.some((d) => d.severity === "error")) {
         return reject({ code });
      }

      // ----- 5. Render pipeline under validation scope -----
      let pipelines;
      try {
         // push → issue → pop with no await in between (shared-device safety).
         device.pushErrorScope("validation");
         const pending = Promise.all([...hooks.outputs()].map(async (outputs) =>
            [outputs, await hooks.makePipeline({ device, shaderModule, layouts, kernel, outputs })]));
         const pendingScope = device.popErrorScope();
         pipelines = new Map(await pending);
         const scopeError = await pendingScope;
         if (scopeError) {
            report({
               kind: "webgpu-validation",
               severity: "error",
               phase: "formation.createRenderPipelineAsync",
               message: scopeError.message,
            });
            return reject({ code });
         }
      } catch (err) {
         report({
            kind: "javascript-exception",
            severity: "error",
            phase: "formation.createRenderPipelineAsync",
            message: err?.message || String(err),
            stack: err?.stack,
         });
         return reject({ code });
      }

      // ----- 6. Commit -----
      // Edited, or a sampled field changed, while this was building: drop it.
      // The formation is still dirty, so the next frame requests a new build.
      if (hooks.currentKey() !== builtKey) {
         this.lastDiagnostics = diagnostics;
         this.emitCompileResult("superseded", { diagnostics, code });
         return false;
      }
      hooks.commit({ kernel, layouts, shaderModule, pipelines });

      this.lastDiagnostics = diagnostics;
      this._markAccepted(pipelineKey, diagnostics);
      this.emitCompileResult(
         diagnostics.some((d) => d.severity === "warning")
            ? "accepted-with-warnings"
            : "accepted",
         { diagnostics, code }
      );

      return true;
   }

   _markAccepted(pipelineKey, diagnostics = []) {
      this._lastAcceptedPipelineKey = pipelineKey;
      this._lastRejectedPipelineKey = null;
      this.lastDiagnostics = diagnostics;
   }

   _markRejected(pipelineKey, diagnostics = []) {
      this._lastRejectedPipelineKey = pipelineKey;
      this.lastDiagnostics = diagnostics;
   }

   // ==========================================================================
   // Diagnostics (moved verbatim from SurfaceFormation)
   // ==========================================================================

   _diagSource(diag) {
      return {
         blockType: "formation",
         formation: this.name,
         formationType: this.formationType,
         ...(diag.source || {}),
      };
   }

   emitDiagnostic(diag) {
      const full = {
         formation: this.name,
         source: this._diagSource(diag),
         ...diag,
      };
      this.utomata?._emitSystemEvent?.("wgsl.diagnostic", full, {
         source: `Formation:${this.name}`,
      });
      return full;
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

   emitDiagnosticOnce(diag, {
      consoleMirror = false,
      eventMirror = true,
      throttleMs = 1000,
   } = {}) {
      const full = {
         formation: this.name,
         source: this._diagSource(diag),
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
         this.utomata?._emitSystemEvent?.("wgsl.diagnostic", full, {
            source: `Formation:${this.name}`,
         });
      }

      return full;
   }

   _formatDiagnosticConsoleMessage(full) {
      const msg = full.message || "";
      const compact = msg.length > 500 ? msg.slice(0, 500) + "…" : msg;
      return `[Formation:${this.name}] ${full.phase}: ${compact}`;
   }

   emitCompileResult(status, payload = {}) {
      const full = {
         formation: this.name,
         status,
         type: this.formationType,
         ...payload,
      };

      const key = this._makeCompileResultKey(status, payload);
      if (this._lastCompileResultKey === key) return;
      this._lastCompileResultKey = key;

      this.utomata?._emitSystemEvent?.("formation.compile.result", full, {
         source: `Formation:${this.name}`,
      });

      this.utomata?._emitSystemEvent?.("compile.result", {
         kind: "formation",
         target: this.name,
         ...full,
      }, {
         source: `Formation:${this.name}`,
      });
   }

   _makeCompileResultKey(status, payload = {}) {
      const firstDiagnostic = payload.diagnostics?.[0];
      return JSON.stringify({
         formation: this.name,
         status,
         message: firstDiagnostic?.message || "",
         phase: firstDiagnostic?.phase || "",
         codeHash: payload.code ? this._hashString(payload.code) : "",
      });
   }

   _hashString(str) {
      let h = 2166136261;
      for (let i = 0; i < str.length; i++) {
         h ^= str.charCodeAt(i);
         h = Math.imul(h, 16777619);
      }
      return (h >>> 0).toString(16);
   }
}
