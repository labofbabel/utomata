/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// InstanceFormation.js
import { WGSLFormationBackend } from "../wgsl/WGSLFormationBackend.js";

import { PlaytohGeometry } from "./PlaytohGeometry.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";
import { FormationPipelineStager } from "./FormationPipelineStager.js";
import { viewKeyFor } from "../core/viewKey.js";

// Winding of playtoh-generated geometry (face-forward n-gons). Used as the
// pipeline `frontFace` so back-face culling discards the correct triangles.
// If closed solids ever render hollow / inside-out once culling is on, this is
// the single knob to flip to "cw".
const INSTANCE_FRONT_FACE = "ccw";

export class InstanceFormation {
   constructor(utomata, name, spec = {}) {
      this.utomata = utomata;
      this.device = utomata.device;
      this.name = name;
      this.spec = spec;

      // Type & primitive
      this.type = (spec.type || "INSTANCE").toUpperCase();
      this.primitive = (spec.program.slots.primitive.source || UTO_DEFAULTS.formation.primitive).toUpperCase();

      // Custom geometry: when authored, drives playtoh from (form, resolution)
      // vectors instead of the `shape` preset.
      this.customGeometry = !!spec.customGeometry;
      this.iGeo = spec.iGeo || [...UTO_DEFAULTS.formation.iGeo];
      this.iRes = spec.iRes || [...UTO_DEFAULTS.formation.iRes];

      // Surface shading: drives the baked geometry normals (SMOOTH -> "smooth",
      // FACE -> "faceted"). Mirrors the surface `shade` prop; rendering-only.
      this.shade = spec.shade || spec.program?.shade || UTO_DEFAULTS.formation.shade;

      // Backface culling. AUTO (default) is resolved per-primitive in
      // _resolveCullMode(). This is the seam a future DSL `cull` prop plugs
      // into: spec.cull -> this.cull -> pipeline cullMode.
      this.cull = spec.cull || UTO_DEFAULTS.formation.cull;

      // Structural defaults
      this.size = spec.size || [...UTO_DEFAULTS.formation.dim]; // [sx, sy, sz] ⇒ instance lattice
      this.instanceCount =
         (this.size[0] | 0) * (this.size[1] | 0) * (this.size[2] | 0) || 1;

      this.program = spec.program || null;
      this.version = 0;

      // GPU resources
      this.pipeline = null;
      this.vertexBuffer = null;
      this.indexBuffer = null;
      this.indexCount = 0;

      this.paramsBuffer = null;
      this.paramsBindGroup = null;

      this.cameraBindGroupLayout = null;
      this.paramsBindGroupLayout = null;
      this.textureBindGroupLayout = null;
      this.fieldUniformBindGroupLayout = null;

      this.cameraBindGroup = null;
      this.textureBindGroup = null;
      this.fieldUniformBindGroup = null;
      this.fieldUniformBuffers = new Map();
      this._cachedCameraBuffer = null;

      this._fallbackTexture = null;
      this._fallbackTextureView = null;

      this._geometryDirty = true;
      this._pipelineDirty = true;
      this._paramsDirty = true;
      this._textureDirty = true;

      this.shaderCode = "";
      this.bindingLayout = null;
      this.depthFormat = "depth24plus";

      // Candidate staging + diagnostics live in the shared stager.
      this._stager = new FormationPipelineStager({
         name: this.name,
         formationType: "INSTANCE",
         utomata: this.utomata,
      });

      this.update(spec);
   }

   // ------------------------------------------------------------------
   // Spec updates
   // ------------------------------------------------------------------
   update(spec = {}) {
      this.version++;

      // Type & primitive (if builder updates them later)
      if (spec.type) {
         const t = spec.type.toUpperCase();
         if (t !== this.type) {
            this.type = t;
            this._geometryDirty = true;
            this._pipelineDirty = true;
         }
      }

      // Resolve against the default so deleting `shape` reverts to it (an empty
      // source must not leave the last value in place).
      {
         const p = (spec.program.slots.primitive.source || UTO_DEFAULTS.formation.primitive).toUpperCase();
         if (p !== this.primitive) {
            this.primitive = p;
            this._geometryDirty = true;
            this._pipelineDirty = true;
         }
      }

      // Custom geometry vectors (form / resolution).
      {
         const nextCustom = !!spec.customGeometry;
         const nextGeo = spec.iGeo || this.iGeo;
         const nextRes = spec.iRes || this.iRes;
         const changed =
            nextCustom !== this.customGeometry ||
            nextGeo[0] !== this.iGeo[0] || nextGeo[1] !== this.iGeo[1] || nextGeo[2] !== this.iGeo[2] ||
            nextRes[0] !== this.iRes[0] || nextRes[1] !== this.iRes[1] || nextRes[2] !== this.iRes[2];
         if (changed) {
            this.customGeometry = nextCustom;
            this.iGeo = [...nextGeo];
            this.iRes = [...nextRes];
            this._geometryDirty = true;
         }
      }

      // Shade drives the baked normals, so a change must rebuild the geometry.
      {
         const nextShade = spec.shade || spec.program?.shade || this.shade || UTO_DEFAULTS.formation.shade;
         if (nextShade !== this.shade) {
            this.shade = nextShade;
            this._geometryDirty = true;
         }
      }

      // Cull mode (rendering-only; AUTO derives from the primitive). A change
      // just rebuilds the pipeline — no geometry/program impact. Goes through
      // _invalidatePipelineCandidate so the stager actually drops its cached
      // pipeline (a cull-only edit must force a real rebuild).
      {
         const nextCull = spec.cull || this.cull || UTO_DEFAULTS.formation.cull;
         if (nextCull !== this.cull) {
            this.cull = nextCull;
            this._invalidatePipelineCandidate("cull changed");
         }
      }

      // Lattice size = instance count
      if (spec.size) {
         const [sx, sy, sz] = spec.size;
         if (
            sx !== this.size[0] ||
            sy !== this.size[1] ||
            sz !== this.size[2]
         ) {
            this.size = [sx, sy, sz];
            this.instanceCount =
               (sx | 0) * (sy | 0) * (sz | 0) || 1;
            this._geometryDirty = true; // may not strictly be needed, but cheap
         }
      }

      // Program IR from FormationProgramBuilder (compiler output)
      if (spec.program) {
         this.program = spec.program;

         // If IR encodes type/primitive, prefer it
         if (this.program.type) {
            const t = this.program.type.toUpperCase();
            if (t !== this.type) {
               this.type = t;
               this._geometryDirty = true;
               this._pipelineDirty = true;
            }
         }
         if (this.program.primitive) {
            const p = this.program.primitive.toUpperCase();
            if (p !== this.primitive) {
               this.primitive = p;
               this._geometryDirty = true;
               this._pipelineDirty = true;
            }
         }

         this._invalidatePipelineCandidate("program updated");
         this._textureDirty = true; // fieldDeps may have changed
      }
   }

   
   _ensureGeometry() {
      if (!this._geometryDirty) return;
      const device = this.device;
      if (!device) throw new Error("InstanceFormation: device not set yet.");

      this.vertexBuffer?.destroy?.();
      this.indexBuffer?.destroy?.();

      // Geometry via the playtoh bridge (normals baked in — no withNormals step).
      // Custom (form, resolution) vectors take precedence over the `shape` preset.
      // The formation `shade` drives the baked normal mode.
      const normals = this.shade === "SMOOTH" ? "smooth" : "faceted";
      const withN = this.customGeometry
         ? PlaytohGeometry.fromVectors(this.iGeo, this.iRes, { normals })
         : PlaytohGeometry.get(this.primitive, { normals });

      const vertexData = withN.vertexData;
      const indexData = withN.indexData;

      this.vertexBuffer = device.createBuffer({
         size: vertexData.byteLength,
         usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.indexBuffer = device.createBuffer({
         size: indexData.byteLength,
         usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });

      device.queue.writeBuffer(this.vertexBuffer, 0, vertexData);
      device.queue.writeBuffer(this.indexBuffer, 0, indexData);

      this.indexCount = indexData.length;
      this._geometryDirty = false;

      // Optional: keep these for pipeline layout creation
      this._vertexLayout = withN.layout;
   }

   // Resolve the effective WebGPU cullMode. `cull` is AUTO by default (derived
   // from the primitive); an explicit NONE/BACK/FRONT overrides. This single
   // method is where a future DSL `cull` prop takes effect (via this.cull).
   _resolveCullMode() {
      switch (String(this.cull || "AUTO").toUpperCase()) {
         case "NONE":  return "none";
         case "BACK":  return "back";
         case "FRONT": return "front";
         default: // AUTO
            // Flat quads and custom (unknown-winding) geometry stay double-sided;
            // closed solids (CUBE / CONE / ICO / SPHERE) cull their back faces.
            if (this.customGeometry) return "none";
            return this.primitive === "QUAD" ? "none" : "back";
      }
   }

   // ------------------------------------------------------------------
   // Pipeline + bind groups
   // ------------------------------------------------------------------
   ensurePipeline(device, presentationFormat) {
      if (!device) throw new Error("InstanceFormation.ensurePipeline: no device.");
      this.device = device;

      this._ensureGeometry();

      if (!this.pipeline || this._pipelineDirty) {
         const pipelineKey = this._makePipelineKey(presentationFormat);

         // The stager builds + validates a candidate off-thread and only commits
         // it (via the commit hook) once it passes. A malformed instance shader
         // becomes a diagnostic instead of crashing / blanking live GPU state.
         this._stager.request(
            device,
            pipelineKey,
            this._pipelineHooks(presentationFormat)
         );

         return false;
      }

      if (!this.paramsBuffer || this._paramsDirty) {
         this._updateParamsBuffer();
         this._paramsDirty = false;
      }

      if (this.textureBindGroupLayout) {
         if (this._textureDirty) {
            // Deps changed or a sampled field reallocated: evict the whole
            // parity cache; stale view identities can never recur.
            this._textureBindGroups?.clear();
            this._textureDirty = false;
         }
         // Runs every frame: selects the bind group for the CURRENT view
         // identities (ping-pong parity). Steady state is a Map hit.
         this._updateTextureBindGroup();
      }

      if (this.fieldUniformBindGroupLayout) {
         this._updateFieldUniformBindGroup();
      }

      return Boolean(
         this.pipeline &&
         this.vertexBuffer &&
         this.indexBuffer &&
         this.paramsBindGroup &&
         (!this.textureBindGroupLayout || this.textureBindGroup) &&
         (!this.fieldUniformBindGroupLayout || this.fieldUniformBindGroup)
      );
   }

   // Per-build hooks for the shared FormationPipelineStager (INSTANCE variant).
   _pipelineHooks(presentationFormat) {
      return {
         // 1. Formation WGSL lowering.
         lower: ({ report, fail }) => {
            if (!this.program) {
               fail({
                  kind: "formation-lowering",
                  severity: "warning",
                  phase: "InstanceFormation.lower",
                  message: `Formation '${this.name}' has no program.`,
               });
            }

            let kernel;
            try {
               kernel = WGSLFormationBackend.compileInstance({
                  program: this.program,
                  uniforms: this.utomata.listUniforms?.() ?? [],
                  uniformBindings: this.utomata.getUniformBindings?.(this.program?.uniforms) ?? [],
                  primitive: this.primitive,
                  size: this.size,
                  depDims: this._resolveDepDims(),
               });
            } catch (err) {
               fail({
                  kind: "formation-lowering",
                  severity: "error",
                  phase: "WGSLFormationBackend.compileInstance",
                  message: err?.message || String(err),
                  stack: err?.stack,
               });
            }

            // Lowering warnings (unknown uniform / fieldParam, …) become diagnostics.
            for (const w of kernel.warnings || []) {
               report({
                  kind: "formation-lowering",
                  severity: "warning",
                  phase: `WGSLFormationBackend.${w.phase}`,
                  message: w.message,
               });
            }

            return kernel;
         },

         // 2. Create bind group layouts / pipeline layout.
         makeLayouts: (kernel, { fail }) => {
            const device = this.device;
            const {
               cameraLayout,
               paramsLayout,
               texturesLayout,
               fieldUniformLayout,
               vertexBufferLayout,
            } = kernel.bindingLayout;

            try {
               const cameraBindGroupLayout = device.createBindGroupLayout(cameraLayout);
               const paramsBindGroupLayout = device.createBindGroupLayout(paramsLayout);

               const emptyBindGroupLayout = () => device.createBindGroupLayout({ entries: [] });
               const groupLayouts = [cameraBindGroupLayout, paramsBindGroupLayout];
               const setGroupLayout = (index, layout) => {
                  while (groupLayouts.length < index) groupLayouts.push(emptyBindGroupLayout());
                  groupLayouts[index] = layout;
               };

               let textureBindGroupLayout = null;
               if (texturesLayout) {
                  textureBindGroupLayout = device.createBindGroupLayout(texturesLayout);
                  setGroupLayout(2, textureBindGroupLayout);
               }

               // @group(3): field-param uniforms (#A.step / #A.dim). Must be
               // present whenever the shader references group 3.
               let fieldUniformBindGroupLayout = null;
               if (fieldUniformLayout) {
                  fieldUniformBindGroupLayout = device.createBindGroupLayout(fieldUniformLayout);
                  setGroupLayout(3, fieldUniformBindGroupLayout);
               }

               const pipelineLayout = device.createPipelineLayout({
                  bindGroupLayouts: groupLayouts,
               });

               return {
                  cameraBindGroupLayout,
                  paramsBindGroupLayout,
                  textureBindGroupLayout,
                  fieldUniformBindGroupLayout,
                  pipelineLayout,
                  vertexBufferLayout,
               };
            } catch (err) {
               fail({
                  kind: "webgpu-validation",
                  severity: "error",
                  phase: "formation.createPipelineLayout",
                  message: err?.message || String(err),
                  stack: err?.stack,
               });
            }
         },

         // 5. Build the instance render pipeline (validated by the stager's scope).
         makePipeline: ({ device, shaderModule, layouts, kernel }) =>
            device.createRenderPipelineAsync({
               label: `Formation:${this.name}/instance-pipeline`,
               layout: layouts.pipelineLayout,
               vertex: {
                  module: shaderModule,
                  entryPoint: "vs",
                  buffers: [layouts.vertexBufferLayout],
               },
               fragment: {
                  module: shaderModule,
                  entryPoint: "fs",
                  targets: [{ format: presentationFormat }],
               },
               // Backend hands us a {topology, cullMode:"none"} descriptor; we
               // override cullMode with the resolved per-primitive value and
               // set frontFace so culling discards the correct winding.
               primitive: {
                  topology: kernel.primitive?.topology || "triangle-list",
                  cullMode: this._resolveCullMode(),
                  frontFace: INSTANCE_FRONT_FACE,
               },
               depthStencil: {
                  format: kernel.depthFormat || "depth24plus",
                  depthWriteEnabled: true,
                  depthCompare: "less",
               },
            }),

         // 6. Commit the validated candidate.
         commit: ({ kernel, layouts, pipeline }) => {
            this.shaderCode = kernel.code;
            this.bindingLayout = kernel.bindingLayout;

            this.cameraBindGroupLayout = layouts.cameraBindGroupLayout;
            this.paramsBindGroupLayout = layouts.paramsBindGroupLayout;
            this.textureBindGroupLayout = layouts.textureBindGroupLayout;
            this.fieldUniformBindGroupLayout = layouts.fieldUniformBindGroupLayout;

            this.depthFormat = kernel.depthFormat || "depth24plus";
            this.pipeline = pipeline;

            this._pipelineDirty = false;
            this._paramsDirty = true;
            this._textureDirty = true;

            this.cameraBindGroup = null;
            this.paramsBindGroup = null;
            this.textureBindGroup = null;
            this.fieldUniformBindGroup = null;
            this._cachedCameraBuffer = null;

            for (const buffer of this.fieldUniformBuffers.values()) {
               buffer?.destroy?.();
            }
            this.fieldUniformBuffers.clear();
         },

         // Any rejection: stop re-entering the build block every frame.
         onReject: () => {
            this._pipelineDirty = false;
         },
      };
   }

   _makePipelineKey(presentationFormat) {
      try {
         return JSON.stringify({
            kind: "instance-formation",
            name: this.name,
            type: this.type,
            primitive: this.primitive,
            cull: this._resolveCullMode(),
            customGeometry: this.customGeometry,
            iGeo: this.iGeo,
            iRes: this.iRes,
            size: this.size,
            presentationFormat,
            program: this.program,
         });
      } catch (_) {
         return `${this.name}:${this.type}:${presentationFormat}:${Date.now()}`;
      }
   }

   _invalidatePipelineCandidate(reason = "unknown") {
      this._pipelineDirty = true;
      this._stager.invalidate(reason);
   }

   get lastDiagnostics() {
      return this._stager?.lastDiagnostics ?? [];
   }

   // ------------------------------------------------------------------
   // Params buffer (TRS uniforms for whole formation)
   // ------------------------------------------------------------------
   _updateParamsBuffer() {
      const device = this.device;
      const pos = [0, 0, 0];
      const rot = [0, 0, 0];
      const scl = [1, 1, 1];

      const data = new Float32Array(12);
      data[0] = Number(pos[0] ?? 0);
      data[1] = Number(pos[1] ?? 0);
      data[2] = Number(pos[2] ?? 0);
      data[3] = 0.0;

      data[4] = Number(rot[0] ?? 0);
      data[5] = Number(rot[1] ?? 0);
      data[6] = Number(rot[2] ?? 0);
      data[7] = 0.0;

      data[8] = Number(scl[0] ?? 1);
      data[9] = Number(scl[1] ?? 1);
      data[10] = Number(scl[2] ?? 1);
      data[11] = 0.0;

      if (!this.paramsBuffer) {
         this.paramsBuffer = device.createBuffer({
            size: data.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
         });
      }

      device.queue.writeBuffer(
         this.paramsBuffer,
         0,
         data.buffer,
         0,
         data.byteLength
      );

      this.paramsBindGroup = device.createBindGroup({
         layout: this.paramsBindGroupLayout,
         entries: [
            {
               binding: 0,
               resource: { buffer: this.paramsBuffer },
            },
         ],
      });
   }

   // ------------------------------------------------------------------
   // Texture bind group: one texture binding per field dep (textureLoad only)
   // ------------------------------------------------------------------
   _getFallbackTextureView() {
      const device = this.device;
      if (this._fallbackTextureView) return this._fallbackTextureView;

      this._fallbackTexture = device.createTexture({
         size: [1, 1, 1],
         format: "rgba32float",
         usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });

      // rgba32float is 16 B/px: a 4-byte write with bytesPerRow 4 was a
      // long-standing bug (only surfaced once a 3D dep forced this path).
      device.queue.writeTexture(
         { texture: this._fallbackTexture },
         new Float32Array([1, 1, 1, 1]), // white
         { bytesPerRow: 16, rowsPerImage: 1 },
         { width: 1, height: 1, depthOrArrayLayers: 1 }
      );

      this._fallbackTextureView = this._fallbackTexture.createView();
      return this._fallbackTextureView;
   }

   /** 1×1×1 white volume fallback for a 3D field dep. */
   _getFallback3DTextureView() {
      if (this._fallback3DView) return this._fallback3DView;
      const device = this.device;

      this._fallback3DTexture = device.createTexture({
         size: { width: 1, height: 1, depthOrArrayLayers: 1 },
         dimension: "3d",
         format: "rgba32float",
         usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      device.queue.writeTexture(
         { texture: this._fallback3DTexture },
         new Float32Array([1, 1, 1, 1]),
         { bytesPerRow: 16, rowsPerImage: 1 },
         { width: 1, height: 1, depthOrArrayLayers: 1 }
      );

      this._fallback3DView = this._fallback3DTexture.createView();
      return this._fallback3DView;
   }

   /**
    * Parity-sampling bind-group cache: one bind
    * group per combination of current field view identities, selected per
    * frame. Steady state is a Map hit — see SurfaceFormation for the full
    * rationale.
    */
   _updateTextureBindGroup() {
      const device = this.device;
      if (!this.textureBindGroupLayout) {
         this.textureBindGroup = null;
         return;
      }

      // COMMITTED dep list — matches textureBindGroupLayout. Never the live
      // this.program (which may be a newer, rejected program).
      const deps = this.bindingLayout?.textureDeps ?? this.program?.fieldDeps ?? [];
      if (deps.length === 0) {
         this.textureBindGroup = null;
         return;
      }

      // 1. Gather current views (parity-aware reads). View dimension is
      // fixed at compile time (textureDeps3D); bind a matching view or a
      // dimension-matched fallback so the bind group always validates.
      const want3D = this.bindingLayout?.textureDeps3D || {};
      const views = deps.map((fieldName) => {
         const need3D = !!want3D[fieldName];
         const fallback = need3D ? this._getFallback3DTextureView() : this._getFallbackTextureView();

         const field = typeof this.utomata.getFieldForLookup === "function"
            ? this.utomata.getFieldForLookup(fieldName)
            : this.utomata.getField(fieldName);

         const fieldIs3D = field && typeof field._is3D === "function" && field._is3D();
         if (!field || fieldIs3D !== need3D) return fallback;

         let view = null;
         if (typeof field.getPresentableRead === "function") {
            view = field.getPresentableRead().view;
         } else if (typeof field.getTextureView === "function") {
            view = field.getTextureView();
         }

         return view || fallback;
      });

      // 2. Cache lookup by view-identity combination.
      if (!this._textureBindGroups) this._textureBindGroups = new Map();
      const key = viewKeyFor(views);
      const cached = this._textureBindGroups.get(key);
      if (cached) {
         this.textureBindGroup = cached;
         return;
      }

      // 3. Build and cache (defensive cap; combinations are bounded in
      // practice at 2 identities per ping-pong field).
      // Texture-only bindings: formations use textureLoad; the
      // per-dep filtering sampler was never referenced by any WGSL.
      const entries = views.map((view, i) => ({ binding: i, resource: view }));

      const bindGroup = device.createBindGroup({
         layout: this.textureBindGroupLayout,
         entries,
      });

      if (this._textureBindGroups.size >= 32) this._textureBindGroups.clear();
      this._textureBindGroups.set(key, bindGroup);
      this.textureBindGroup = bindGroup;
   }

   // ------------------------------------------------------------------
   // Field-param uniforms (@group(3)): #A.step / #A.dim, refreshed per frame.
   // ------------------------------------------------------------------
   _updateFieldUniformBindGroup() {
      const device = this.device;

      if (!device || !this.fieldUniformBindGroupLayout) {
         this.fieldUniformBindGroup = null;
         return;
      }

      const uniforms = this.bindingLayout?.fieldUniforms || [];
      const userUniform = this.bindingLayout?.userUniform || null;

      const entries = [];

      for (const u of uniforms) {
         const fieldName = u.fieldName;
         const prop = u.prop;
         const binding = u.binding;

         const field = typeof this.utomata.getFieldForLookup === "function"
            ? this.utomata.getFieldForLookup(fieldName)
            : this.utomata.getField(fieldName);

         // Reused scratch: runs per frame; no per-frame allocs.
         const data = this._fieldUniformScratch ??= new Float32Array(4);

         if (prop === "dim") {
            const size =
               field?.size ||
               field?.dim ||
               field?.dimensions ||
               [field?.width ?? 1, field?.height ?? 1, field?.depth ?? 1];

            data[0] = Number(size?.[0] ?? 1);
            data[1] = Number(size?.[1] ?? 1);
            data[2] = Number(size?.[2] ?? 1);
            data[3] = 0.0;
         } else if (prop === "step") {
            // Per-field step: #A.step is field A's own scheduled step count.
            const step = Number(field?.step ?? 0);
            data[0] = step;
            data[1] = step;
            data[2] = step;
            data[3] = step;
         } else if (prop === "globalStep") {
            // Bare `step`: the global scheduler tick (not tied to any field).
            const step = Number(this.utomata?.scheduler?.tick ?? 0);
            data[0] = step;
            data[1] = step;
            data[2] = step;
            data[3] = step;
         } else {
            data[0] = 0.0;
            data[1] = 0.0;
            data[2] = 0.0;
            data[3] = 0.0;
         }

         let buffer = this.fieldUniformBuffers.get(u.name);
         if (!buffer) {
            buffer = device.createBuffer({
               size: data.byteLength,
               usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            this.fieldUniformBuffers.set(u.name, buffer);
         }

         device.queue.writeBuffer(buffer, 0, data.buffer, 0, data.byteLength);

         entries.push({ binding, resource: { buffer } });
      }

      if (userUniform) {
         const buffer = this.utomata.syncUniformBuffer?.();
         if (!buffer) {
            this.fieldUniformBindGroup = null;
            return;
         }

         entries.push({
            binding: userUniform.binding,
            resource: { buffer },
         });
      }

      if (entries.length === 0) {
         this.fieldUniformBindGroup = null;
         return;
      }

      // Bind group cached: all bound buffers are identity-stable
      // — only buffer CONTENTS change per frame (writeBuffer above). Nulled
      // on pipeline commit / layout change, which rebuilds it here.
      if (!this.fieldUniformBindGroup) {
         this.fieldUniformBindGroup = device.createBindGroup({
            layout: this.fieldUniformBindGroupLayout,
            entries,
         });
      }
   }



   /**
    * Called by Utomata when a field changes its texture (e.g. resize).
    * If this formation samples that field, mark textures as dirty so the
    * bind group will be rebuilt with fresh views on the next ensurePipeline().
    */
   _resolveDepDims() {
      const out = {};
      for (const dep of this.program?.fieldDeps ?? []) {
         const f = typeof this.utomata.getFieldForLookup === "function"
            ? this.utomata.getFieldForLookup(dep)
            : this.utomata.getField?.(dep);
         const d = Array.isArray(f?.size) ? f.size : (Array.isArray(f?.dim) ? f.dim : null);
         if (d) out[dep] = [...d];
      }
      return out;
   }

   markFieldTexturesDirty(fieldName) {
      const deps = this.program?.fieldDeps || [];
      if (deps.includes(fieldName)) {
         this._textureDirty = true;
         this.textureBindGroup = null;
         // Dep dimensionality (2D<->3D) is baked into the layout + WGSL;
         // recompile to pick up new depDims (resizes are infrequent).
         this._invalidatePipelineCandidate("dependency field textures changed");
      }
   }

   // ------------------------------------------------------------------
   // Camera bind group
   // ------------------------------------------------------------------
   getCameraBindGroup(cameraBuffer) {
      if (!this.cameraBindGroupLayout) return null;
      if (this._cachedCameraBuffer === cameraBuffer && this.cameraBindGroup) {
         return this.cameraBindGroup;
      }

      this._cachedCameraBuffer = cameraBuffer;
      this.cameraBindGroup = this.device.createBindGroup({
         layout: this.cameraBindGroupLayout,
         entries: [
            {
               binding: 0,
               resource: { buffer: cameraBuffer },
            },
         ],
      });

      return this.cameraBindGroup;
   }

   // ------------------------------------------------------------------
   // Draw
   // ------------------------------------------------------------------
   encodeDraw(passEncoder, cameraBindGroup, timeSeconds) {
      if (!this.pipeline || !this.vertexBuffer || !this.indexBuffer) return;

      if (this.textureBindGroupLayout && !this.textureBindGroup) return;

      passEncoder.setPipeline(this.pipeline);
      passEncoder.setVertexBuffer(0, this.vertexBuffer);
      passEncoder.setIndexBuffer(this.indexBuffer, "uint32");

      if (cameraBindGroup) {
         passEncoder.setBindGroup(0, cameraBindGroup);
      }
      passEncoder.setBindGroup(1, this.paramsBindGroup);

      if (this.textureBindGroupLayout) {
         passEncoder.setBindGroup(2, this.textureBindGroup);
      }

      if (this.fieldUniformBindGroupLayout) {
         if (!this.fieldUniformBindGroup) return;
         passEncoder.setBindGroup(3, this.fieldUniformBindGroup);
      }

      const instances = Math.max(1, this.instanceCount | 0);

      passEncoder.drawIndexed(this.indexCount, instances, 0, 0, 0);
   }

   destroy() {
      this.vertexBuffer?.destroy?.();
      this.indexBuffer?.destroy?.();
      this.paramsBuffer?.destroy?.();

      this._fallbackTexture?.destroy?.();
      this._fallbackTexture = null;
      this._fallbackTextureView = null;

      for (const buffer of this.fieldUniformBuffers.values()) {
         buffer?.destroy?.();
      }
      this.fieldUniformBuffers.clear();

      this.pipeline = null;
      this.textureBindGroup = null;
      this.cameraBindGroup = null;
      this.paramsBindGroup = null;
      this.fieldUniformBindGroup = null;

      this._stager?.destroy();
   }
}
