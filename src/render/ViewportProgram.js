/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ViewportProgram.js
//
// Computes a viewport's expressions on the GPU, in the encoder that draws it:
// the picture shows them as they are at that moment, with no delay. The values
// also come back to the CPU a little later, for camera controls and readouts.

import { CAMERA_VEC4S, FAR_AT } from "../wgsl/cameraWGSL.js";
import { outputTargets } from "./viewportOutputs.js";
import { WGSLViewportBackend, OUTPUT_VEC4S, INPUT_VEC4S } from "../wgsl/WGSLViewportBackend.js";
import { VIEWPORT_VALUES } from "./viewportValues.js";
import { constantView, resolveSources, viewOfKind } from "../core/depTextures.js";

/** Where the values start in the buffer encode() returns, one vec4 each. */
export const VALUES_OFFSET = CAMERA_VEC4S * 16;
const VALUES_BYTES = VIEWPORT_VALUES.length * 16;

export class ViewportProgram {
   /**
    * @param {object} vuport
    * @param {(values: Map<string, number[]>) => void} onValues property → its latest value
    */
   constructor(vuport, onValues) {
      this.vuport = vuport;
      this.utomata = vuport.utomata;
      this.device = vuport.device;
      this.onValues = onValues;

      this.program = null;       // what the source asks for
      this.built = null;         // { program, key, pipeline, layout, sources }, the last that compiled
      this.promise = null;       // the build under way
      this.building = null;      // { uniformNames } of that build
      this._tried = null;        // key of the last build, so that a failed one is not repeated
      this._error = null;        // why it failed
      this._free = [];           // { input, output } buffers, one pair per drawing under way
      this._all = [];
      this._reading = false;
      this._backgrounds = new Map();   // color format and outputs → pipeline
      this._destroyed = false;
   }

   /** The expressions of a ViewportProgramBuilder spec, or null for none. */
   setProgram(program) {
      this.program = program;
      this._tried = null;
      if (!program) this.built = null;
      else this.ensure();
   }

   /** Compile if the expressions, or the fields they read, changed kind. */
   ensure() {
      if (!this.program || this.promise || this._destroyed || !this.device) return;
      const sources = resolveSources(this.utomata, this.program);
      const bindings = this.utomata.getUniformBindings?.(this.program.uniforms) ?? [];
      const key = JSON.stringify([this.program.asts, sources, bindings.map((b) => [b.name, b.index])]);
      if (key === this._tried) return;
      this._tried = key;
      this.building = { uniformNames: bindings.map((b) => b.name) };

      this.promise = this._build(this.program, key, sources, bindings)
         .catch((err) => this._report(err?.message || String(err)))
         .finally(() => {
            this.promise = null;
            this.building = null;
            this.ensure();   // something changed meanwhile
            this.utomata.programState?.buildEnded();
         });
   }

   /** For ProgramState: which expressions are in use. */
   state() {
      if (!this.program) return { state: "current" };
      if (this.promise || !this._tried) return { state: "compiling" };
      if (this.built?.program === this.program && this.built.key === this._tried) return { state: "current" };
      return { state: this.built ? "previous" : "none", builds: this._error ? [this._error] : [] };
   }

   async _build(program, key, sources, uniformBindings) {
      const { code, bindingLayout } = WGSLViewportBackend.compile({
         program: { ...program, ...sources },
         uniforms: this.utomata.listUniforms?.() ?? [],
         uniformBindings,
      });
      const label = `Viewport ${this.vuport.name} expressions`;
      this.device.pushErrorScope("validation");
      const module = this.device.createShaderModule({ label, code });
      const pending = this.device.createComputePipelineAsync({
         label, layout: "auto", compute: { module, entryPoint: "main" },
      });
      const scope = this.device.popErrorScope();
      let pipeline = null, failure = null;
      try { pipeline = await pending; } catch (err) { failure = err; }
      const error = await scope;
      if (error || failure) throw new Error(error?.message || failure.message);
      if (this.program === program && !this._destroyed) {
         this.built = { program, key, pipeline, layout: bindingLayout, uniformNames: uniformBindings.map((b) => b.name) };
      }
   }

   _report(message) {
      if (this._destroyed) return;
      this._error = {
         kind: /shader|program_source|Metal|error:/i.test(message) ? "webgpu-validation" : "utomata-lowering",
         severity: "error",
         phase: "viewport expressions",
         viewport: this.vuport.name,
         source: { blockType: "viewport", viewport: this.vuport.name },
         message,
      };
      this.utomata?._emitSystemEvent?.("wgsl.diagnostic", this._error, { source: `VUport:${this.vuport.name}` });
   }

   /**
    * Compute the values for one drawing into `encoder`.
    * @param {(prop: string) => boolean} isLive whether to use the expression of a property
    * @returns {GPUBuffer | null} the camera uniform; null if the expressions cannot run yet
    */
   encode(encoder, { spec, aspect, isLive }) {
      this.ensure();
      const { built, device, utomata } = this;
      if (!built) return null;

      const { layout, program, pipeline } = built;
      const live = VIEWPORT_VALUES.map(([prop]) => prop).filter((p) => program.asts[p] && isLive(p));
      if (!live.length) return null;

      const views = [];
      for (const [name, binding] of Object.entries(layout.deps)) {
         const policy = layout.depPolicies[name];
         const kind = { is3D: policy.dimensionality === "3d", isInt: policy.valueMode === "INT" };
         const source = utomata.getFieldForLookup?.(name);
         const view = source ? viewOfKind(source, kind) : constantView(device, kind, 0, 1);
         if (!view) return null;   // the field changed kind; the new shader is on its way
         views.push({ binding, resource: view });
      }

      const pair = this._lease(encoder, program);
      this._writeInput(pair.input, { spec, aspect, program, live });

      const pass = encoder.beginComputePass({ label: `Viewport ${this.vuport.name} expressions` });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({
         layout: pipeline.getBindGroupLayout(0),
         entries: [
            { binding: layout.selfOutput, resource: { buffer: pair.output } },
            { binding: layout.sim, resource: { buffer: pair.input } },
            ...views,
         ],
      }));
      if (layout.uniforms) {
         pass.setBindGroup(1, device.createBindGroup({
            layout: pipeline.getBindGroupLayout(1),
            entries: [{ binding: 0, resource: { buffer: utomata.syncUniformBuffer() } }],
         }));
      }
      pass.dispatchWorkgroups(1);
      pass.end();

      this._readBack(encoder, pair.output, program, live);
      return pair.output;
   }

   _writeInput(buffer, { spec, aspect, program, live }) {
      const data = new ArrayBuffer(buffer.size);
      const f32 = new Float32Array(data);
      const u32 = new Uint32Array(data);
      const seed = [this.utomata._seed ?? 0].flat()[0] >>> 0;

      f32.set([aspect, spec.camera.baseFovY, spec.shading.doubleSided ? 1 : 0]);
      u32[3] = (this.utomata.scheduler?.tick ?? 0) >>> 0;
      u32.set([seed, seed, seed], 4);
      VIEWPORT_VALUES.forEach(([prop, group, key], i) => {
         f32.set([...spec[group][key], live.includes(prop) ? 1 : 0], 12 + i * 4);
      });
      program.fieldParamDependencies.forEach((name, i) => {
         f32[INPUT_VEC4S * 4 + i] = Number(this.utomata.getFieldForLookup?.(name)?.step ?? 0);
      });
      this.device.queue.writeBuffer(buffer, 0, data);
   }

   /** Buffers for one drawing, free again once `encoder` has been submitted. */
   _lease(encoder, program) {
      const inputSize = (INPUT_VEC4S + Math.max(1, Math.ceil(program.fieldParamDependencies.length / 4))) * 16;
      let at = this._free.findIndex((p) => p.input.size >= inputSize);
      const pair = at >= 0 ? this._free.splice(at, 1)[0] : {
         input: this.device.createBuffer({
            label: `Viewport ${this.vuport.name} input`,
            size: inputSize,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
         }),
         output: this.device.createBuffer({
            label: `Viewport ${this.vuport.name} camera`,
            size: OUTPUT_VEC4S * 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_SRC,
         }),
      };
      if (at < 0) this._all.push(pair);
      this.utomata._leaseUntilSubmitted(encoder, () => { if (!this._destroyed) this._free.push(pair); });
      return pair;
   }

   /** Fetch the values, one read at a time: a reader wants the latest, not all. */
   _readBack(encoder, output, program, live) {
      if (this._reading) return;
      this._reading = true;
      const staging = this.device.createBuffer({
         label: `Viewport ${this.vuport.name} values`,
         size: VALUES_BYTES,
         usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      encoder.copyBufferToBuffer(output, VALUES_OFFSET, staging, 0, VALUES_BYTES);
      this.utomata._leaseUntilSubmitted(encoder, async () => {
         try {
            await staging.mapAsync(GPUMapMode.READ);
            const f32 = new Float32Array(staging.getMappedRange());
            if (this.program !== program || this._destroyed) return;
            const values = new Map();
            VIEWPORT_VALUES.forEach(([prop], i) => {
               const value = [...f32.subarray(i * 4, i * 4 + 3)];
               if (live.includes(prop) && value.every(Number.isFinite)) values.set(prop, value);
            });
            this.onValues(values);
         } catch {
            // The device or the viewport is gone.
         } finally {
            this._reading = false;
            staging.destroy();
         }
      });
   }

   /** Fill the targets with the computed background and far plane: a clear can only take a number. */
   drawBackground(pass, camera, { colorFormat, depthFormat, outputs }) {
      const key = `${colorFormat}|${outputs}`;
      let pipeline = this._backgrounds.get(key);
      if (!pipeline) {
         const label = `Viewport ${this.vuport.name} background`;
         const module = this.device.createShaderModule({ label, code: /* wgsl */`
@group(0) @binding(0) var<uniform> camera : array<vec4<f32>, ${OUTPUT_VEC4S}>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 1.0, 1.0);
}
struct Outputs {
  @location(0) color  : vec4<f32>,
  @location(1) depth  : f32,
  @location(2) normal : vec4<f32>,
};
@fragment fn fs() -> Outputs {
  return Outputs(vec4<f32>(camera[${CAMERA_VEC4S + VIEWPORT_VALUES.findIndex(([p]) => p === "background")}].rgb, 1.0), camera[${FAR_AT[0]}][${FAR_AT[1]}], vec4<f32>());
}` });
         pipeline = this.device.createRenderPipeline({
            label,
            layout: "auto",
            vertex: { module, entryPoint: "vs" },
            fragment: { module, entryPoint: "fs", targets: outputTargets(outputs, colorFormat) },
            depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: "always" },
         });
         this._backgrounds.set(key, pipeline);
      }
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({
         layout: pipeline.getBindGroupLayout(0),
         entries: [{ binding: 0, resource: { buffer: camera } }],
      }));
      pass.draw(3);
   }

   destroy() {
      this._destroyed = true;
      for (const { input, output } of this._all) { input.destroy(); output.destroy(); }
      this._all = [];
      this._free = [];
   }
}
