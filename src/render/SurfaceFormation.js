/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// SurfaceFormation.js
import { COLOR, fragmentEntry, outputTargets } from "./viewportOutputs.js";
import { WGSLFormationBackend } from "../wgsl/WGSLFormationBackend.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";
import { FormationPipelineStager } from "./FormationPipelineStager.js";
import { resolveFieldDeps, updateFieldTextureBindGroup, canDrawCommitted } from "./fieldTextures.js";

export class SurfaceFormation {
  constructor(utomata, name, spec = {}) {

    this.utomata = utomata;
    this.device = utomata.device;
    this.name = name;
    this.spec = spec;
    this.type = (spec.type || "SURFACE").toUpperCase(); // usually "SURFACE"

    // Structural defaults
    this.size = spec.size || [...UTO_DEFAULTS.formation.dim];
    // Strata: dim.z sheets, drawn instanced over the same grid geometry. The
    // shader derives each sheet's z lane (C.z) from its instance index.
    this.layers = Math.max(1, this.size[2] | 0);
    this.program = spec.program || null;
    this.version = 0;

    // GPU resources
    this.pipeline = null;      // colour alone
    this.pipelines = new Map();   // by outputs, see viewportOutputs.js
    this.vertexBuffer = null;
    this.indexBuffer = null;
    this.indexCount = 0;

    this.paramsBuffer = null;
    this.paramsBindGroup = null;

    this.cameraBindGroupLayout = null;
    this.paramsBindGroupLayout = null;
    this.textureBindGroupLayout = null;

    this.cameraBindGroup = null;
    this.textureBindGroup = null;
    this._cachedCameraBuffer = null;

    this._geometryDirty = true;
    this._pipelineDirty = true;
    this._paramsDirty = true;
    this._textureDirty = true;

    // Candidate staging + diagnostics live in the shared stager.
    this._stager = new FormationPipelineStager({
      name: this.name,
      formationType: "SURFACE",
      utomata: this.utomata,
    });

    this.shaderCode = "";
    this.bindingLayout = null;
    this.depthFormat = "depth24plus";

    this.fieldUniformBindGroupLayout = null;
    this.fieldUniformBindGroup = null;
    this.fieldUniformBuffers = new Map();

    // Single entry point for initial spec
    this.update(spec);
  }

  // ------------------------------------------------------------------
  // Spec updates
  // ------------------------------------------------------------------
  update(spec = {}) {
    this.version++;

    // Geometry / tessellation
    if (
      spec.size &&
      (
        spec.size[0] !== this.size[0] ||
        spec.size[1] !== this.size[1] ||
        spec.size[2] !== this.size[2]
      )
    ) {
      this.size = spec.size;
      this.layers = Math.max(1, this.size[2] | 0);
      this._geometryDirty = true;
      this._invalidatePipelineCandidate("size changed");
    }

    // Program IR from FormationProgramBuilder (compiler output)
    if (spec.program) {
      if (this.program !== spec.program) {
        this.program = spec.program;
        this.type = (spec.type || this.type || "SURFACE").toUpperCase();

        this._invalidatePipelineCandidate("program changed");
        this._textureDirty = true; // fieldDeps may have changed
      }
    }
  }

  // ------------------------------------------------------------------
  // Geometry (SURFACE grid)
  // ------------------------------------------------------------------
  _ensureGeometry() {
    if (!this._geometryDirty) return;
    const device = this.device;
    if (!device) throw new Error("SurfaceFormation: device not set yet.");

    // dim is (x, y): x columns, y rows.
    const cols = Math.max(1, this.size[0] | 0);
    const rows = Math.max(1, this.size[1] | 0);

    const vertexCount = (rows + 1) * (cols + 1);
    const vertexStride = 5;
    const vertexData = new Float32Array(vertexCount * vertexStride);

    let vIndex = 0;
    for (let j = 0; j <= rows; j++) {
      const v = j / rows;
      const y = v - 0.5;

      for (let i = 0; i <= cols; i++) {
        const u = i / cols;
        const x = u - 0.5;

        vertexData[vIndex * vertexStride + 0] = x;
        vertexData[vIndex * vertexStride + 1] = y;
        vertexData[vIndex * vertexStride + 2] = 0.0;
        vertexData[vIndex * vertexStride + 3] = u;
        vertexData[vIndex * vertexStride + 4] = v;
        vIndex++;
      }
    }

    const indexCount = rows * cols * 6;
    const indexData = new Uint32Array(indexCount);

    let iIndex = 0;
    const stride = cols + 1;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const v00 = j * stride + i;
        const v10 = v00 + 1;
        const v01 = (j + 1) * stride + i;
        const v11 = v01 + 1;

        indexData[iIndex++] = v00;
        indexData[iIndex++] = v10;
        indexData[iIndex++] = v01;

        indexData[iIndex++] = v10;
        indexData[iIndex++] = v11;
        indexData[iIndex++] = v01;
      }
    }

    this.vertexBuffer?.destroy?.();
    this.indexBuffer?.destroy?.();

    // A surface tessellates one vertex per field cell, so at high field
    // resolutions the mesh buffers can outgrow the device's maxBufferSize.
    // Warn first — past the limit createBuffer returns an invalid buffer that
    // only surfaces later as a SetVertexBuffer uncaptured error.
    this.utomata?.checkBufferSize?.(vertexData.byteLength, `Surface:${this.name}/vertex`);
    this.utomata?.checkBufferSize?.(indexData.byteLength, `Surface:${this.name}/index`);

    this.vertexBuffer = device.createBuffer({
      size: vertexData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.indexBuffer = device.createBuffer({
      size: indexData.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });

    device.queue.writeBuffer(
      this.vertexBuffer,
      0,
      vertexData.buffer,
      0,
      vertexData.byteLength
    );
    device.queue.writeBuffer(
      this.indexBuffer,
      0,
      indexData.buffer,
      0,
      indexData.byteLength
    );

    this.indexCount = indexCount;
    this._geometryDirty = false;
  }

  // ------------------------------------------------------------------
  // Pipeline + bind groups
  // ------------------------------------------------------------------
  ensurePipeline(device, presentationFormat, outputs = COLOR) {
    if (!device) throw new Error("SurfaceFormation.ensurePipeline: no device.");
    this.device = device;

    this._ensureGeometry();

    if (!this.pipeline || this._pipelineDirty) {
      const pipelineKey = this._makePipelineKey(presentationFormat);

      // The stager builds + validates a candidate off-thread and only commits
      // it (via the commit hook) once it passes. Retry suppression for an
      // already-rejected key and in-flight dedup are handled inside request().
      this._stager.request(
        device,
        pipelineKey,
        this._pipelineHooks(presentationFormat)
      );

      // The last good pipeline keeps drawing until the commit hook swaps it.
      if (!canDrawCommitted(this)) return false;
    }

    if (!this.pipelines.has(outputs)) {
      this._stager.add(device, outputs, this._pipelineHooks(presentationFormat));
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
      updateFieldTextureBindGroup(this);
    }

    if (this.fieldUniformBindGroupLayout) {
      this._updateFieldUniformBindGroup();
    }

    return true;
  }

  // Per-build hooks for the shared FormationPipelineStager. The stager runs the
  // 6-stage candidate flow (validate under error scopes, commit only on
  // success); these supply the SURFACE-specific lowering, layouts, pipeline
  // descriptor, and commit.
  _pipelineHooks(presentationFormat) {
    return {
      // 1. Formation WGSL lowering.
      lower: ({ report, fail }) => {
        if (!this.program) {
          fail({
            kind: "formation-lowering",
            severity: "warning",
            phase: "SurfaceFormation.lower",
            message: `Formation '${this.name}' has no program.`,
          });
        }

        let kernel;
        try {
          const uniformBindings = this.utomata.getUniformBindings?.(this.program?.uniforms) ?? [];
          kernel = WGSLFormationBackend.compileSurface({
            program: this.program,
            uniforms: this.utomata.listUniforms?.() ?? [],
            uniformBindings,
            ...resolveFieldDeps(this),
            size: this.size,
          });
          kernel.uniformNames = uniformBindings.map((b) => b.name);
        } catch (err) {
          fail({
            kind: "formation-lowering",
            severity: "error",
            phase: "WGSLFormationBackend.compileSurface",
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

      // 5. Build the surface render pipeline (validated by the stager's scope).
      makePipeline: ({ device, shaderModule, layouts, kernel, outputs }) =>
        device.createRenderPipelineAsync({
          label: `Formation:${this.name}/surface-pipeline`,
          layout: layouts.pipelineLayout,
          vertex: {
            module: shaderModule,
            entryPoint: "vs",
            buffers: [layouts.vertexBufferLayout],
          },
          fragment: {
            module: shaderModule,
            entryPoint: fragmentEntry(outputs),
            targets: outputTargets(outputs, presentationFormat),
          },
          primitive: kernel.primitive || {
            topology: "triangle-list",
            cullMode: "none",
          },
          depthStencil: {
            format: kernel.depthFormat || "depth24plus",
            depthWriteEnabled: true,
            depthCompare: "less",
          },
        }),

      // The pipelines to build: colour, and what fields read besides.
      outputs: () => new Set([COLOR, ...this.utomata.viewportOutputs()]),
      built: () => this._built,
      addPipeline: (outputs, pipeline) => this.pipelines.set(outputs, pipeline),

      // 6. Commit the validated candidate.
      currentKey: () => this._makePipelineKey(presentationFormat),

      commit: ({ kernel, layouts, shaderModule, pipelines }) => {
        this.shaderCode = kernel.code;
        this.bindingLayout = kernel.bindingLayout;

        this.cameraBindGroupLayout = layouts.cameraBindGroupLayout;
        this.paramsBindGroupLayout = layouts.paramsBindGroupLayout;
        this.textureBindGroupLayout = layouts.textureBindGroupLayout;
        this.fieldUniformBindGroupLayout = layouts.fieldUniformBindGroupLayout;

        this.depthFormat = kernel.depthFormat || "depth24plus";
        this.pipelines = pipelines;
        this.pipeline = pipelines.get(COLOR);
        this._built = { kernel, layouts, shaderModule };

        this._pipelineDirty = false;
        this._paramsDirty = true;
        this._textureDirty = true;

        this.cameraBindGroup = null;
        this.paramsBindGroup = null;
        this.textureBindGroup = null;
        this.fieldUniformBindGroup = null;

        for (const buffer of this.fieldUniformBuffers.values()) {
          buffer?.destroy?.();
        }
        this.fieldUniformBuffers.clear();

        this._cachedCameraBuffer = null;
      },

      // Any rejection: stop re-entering the build block every frame.
      onReject: () => {
        this._pipelineDirty = false;
      },
    };
  }

  get lastDiagnostics() {
    return this._stager?.lastDiagnostics ?? [];
  }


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

      // Reused scratch: this runs per frame; no per-frame allocs.
      const data = this._fieldUniformScratch ??= new Float32Array(4);

      if (prop === "dim") {
        const size =
          field?.size ||
          field?.dim ||
          field?.dimensions ||
          [
            field?.width ?? 1,
            field?.height ?? 1,
            field?.depth ?? 1,
          ];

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

      device.queue.writeBuffer(
        buffer,
        0,
        data.buffer,
        0,
        data.byteLength
      );

      entries.push({
        binding,
        resource: { buffer },
      });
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
    // (per-uniform buffers created once; the global user-uniform buffer is
    // created once) — only buffer CONTENTS change per frame, via the
    // writeBuffer calls above. The bind group is nulled on pipeline commit
    // / layout change, which rebuilds it here.
    if (!this.fieldUniformBindGroup) {
      this.fieldUniformBindGroup = device.createBindGroup({
        layout: this.fieldUniformBindGroupLayout,
        entries,
      });
    }
  }
  // ------------------------------------------------------------------
  // Params buffer (TRS uniforms)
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

  markFieldTexturesDirty(fieldName) {
    const deps = this.program?.fieldDeps || [];
    if (deps.includes(fieldName)) {
      this._textureDirty = true;
      this.textureBindGroup = null;
      // A dep's texture kind (2D/3D, float/integer) is baked into the layout
      // and WGSL, so recompile. Resizes are infrequent, so the
      // extra rebuild is cheap insurance against a stale viewDimension.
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
  encodeDraw(passEncoder, cameraBindGroup, timeSeconds, outputs = COLOR) {
    const pipeline = this.pipelines.get(outputs);
    if (!pipeline || !this.vertexBuffer || !this.indexBuffer) return false;

    if (this.textureBindGroupLayout && !this.textureBindGroup) return false;

    passEncoder.setPipeline(pipeline);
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
      if (!this.fieldUniformBindGroup) return false;
      passEncoder.setBindGroup(3, this.fieldUniformBindGroup);
    }

    // One instance per stratum (dim.z); the vertex shader maps instance_index
    // to the sheet's z lane. layers == 1 is the historical single-sheet draw.
    passEncoder.drawIndexed(this.indexCount, Math.max(1, this.layers | 0), 0, 0, 0);

    return true;
  }



  _makePipelineKey(presentationFormat) {
    try {
      return JSON.stringify({
        kind: "surface-formation",
        name: this.name,
        type: this.type,
        size: this.size,
        presentationFormat,
        program: this.program,
        sources: resolveFieldDeps(this),
      });
    } catch (_) {
      return `${this.name}:${this.type}:${presentationFormat}:${Date.now()}`;
    }
  }

  // A new candidate is allowed to compile; reset retry + diagnostic dedup so
  // the new candidate's diagnostics/result emit once. (Marks, emission, and
  // the rejected/accepted keys all live in the shared stager now.)
  _invalidatePipelineCandidate(reason = "unknown") {
    this._pipelineDirty = true;
    this._stager.invalidate(reason);
  }

  destroy() {
    this.vertexBuffer?.destroy?.();
    this.indexBuffer?.destroy?.();
    this.paramsBuffer?.destroy?.();

    this.pipelines.clear();
    this.pipeline = null;
    this.vertexBuffer = null;
    this.indexBuffer = null;
    this.paramsBuffer = null;

    this.textureBindGroup = null;
    this.cameraBindGroup = null;
    this.paramsBindGroup = null;
    this.fieldUniformBindGroup = null;

    this.cameraBindGroupLayout = null;
    this.paramsBindGroupLayout = null;
    this.textureBindGroupLayout = null;
    this.fieldUniformBindGroupLayout = null;

    this._stager?.destroy();
  }
}
