/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FormationLabelQuad.js
// Formation name labels: one camera-facing quad of bitmap glyphs per
// formation, drawn when a viewport's labels are enabled.

import { WGSLFormationBackend } from "../wgsl/WGSLFormationBackend.js";
import { seedHalves } from "../wgsl/cameraWGSL.js";

const LABEL_CHAR_WIDTH = 0.03;
const LABEL_CHAR_HEIGHT = 0.0525;
const LABEL_DISTANCE_REF = 4.0;
const LABEL_DISTANCE_MIN_SCALE = 0.2;
const LABEL_DISTANCE_MAX_SCALE = 2.5;
const LABEL_ANCHOR_PAD = 0.005;
const LABEL_ATLAS_CELL_PX = 9;
const LABEL_ATLAS_ROWS = [
   "abcdefghijklmnopqrstuvwxyz(){}<>",
   "ABCDEFGHIJKLMNOPQRSTUVWXYZ#~^&@$",
   "0123456789.,;=-+*/^!?‘“`        ",
];
const LABEL_CHAR_MAP = new Map(
   LABEL_ATLAS_ROWS.flatMap((row, y) =>
      Array.from(row).map((ch, x) => [ch, { x, y }])
   )
);
// src/assets/dogica.png, inlined: glyphs from the Dogica font, (c) 2020 Roberto
// Mocci, under the SIL Open Font License 1.1 (src/assets/Dogica-OFL.txt), not MPL.
const LABEL_ATLAS_DATA_URL = "data:image/png;base64,"
   + "iVBORw0KGgoAAAANSUhEUgAAASAAAAAbCAYAAADcSVJaAAAACXBIWXMAAAsTAAALEwEAmpwYAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAOdEVYdFNvZnR3YXJlAEZpZ21hnrGWYwAABLJJREFUeAHtnItR5DAMhrMMBVACJVACJVEKHQGdUAIdcGNuzAhjSb8s2QlZfTM7t4kVyQ9ZluPlLtu2fW5JkiQ7cGMR/vycE6u8esvz9TP6fKRcMpdrHwet/Zb+idQ1wk1rzDOR99BTyi6Xy/dH0+OpE6e/Z0eSka65e5K99rskJ5Vrz1v0SO3y1gdhpJ9HFyKrLU8/V3+XKOVIW6ouzZZnHDR+BCA6kZFO4spX6tFo9Wiyo5O4UPVrdtq6jUDb1X5v6yz1IdrPmgzaz1ROK9f0eIMUAg2aHLRPPGOK+mk0nD2tHo+Pj9vLy8t2f3/PypTyp6cnttycAVmDQq8RUU6GrqgI2kSNdgqPo1pY7cwa6Opt8cMjQBcCLyt8w2KDmxMlAL29vW0fHx/ss6X87u7u69PjlqvQ7JUFAXXWiMFa6chH6Nsj0/rhrLGh/jN70tNJjGSIf4Hn5+ft4eFBDECvr6/b+/s7K1Na+tUrvQDUdsSITI8oPRZ7lJF2SfctMrQ8yg7yndOLylCk7ZMkt9I32n7o1YfKaWOhjRsayKTyCP/aS9co3xkQjdBaZegzLT09rRxiC9GDEpHZRezxWziHRVfLyDrQa04O0VUZ7WekPlYZyd+0oNFmSfUehT7P6UPHE23XaJCzyM8MPJXvDOjMIBMsys7sAduDkXadtS/ORnQws3IVAShJkmNySy+0TGHkXQCipycXJdOT094pSCk0ZwOxY7E1sn/XdEuptlZnStS4z/afqPdf2jhG2tLatRpk64iOaw/xFIzbg0oyiJ7ePpaT0xiZqCMge2/OIWfXzWNj5bhH6bH2818BCUj1fkQfaMEFsYMGbW5RMf0pxghncpBIIiYPHVTtJetf5Uj+g/RxVFCUJnz9l34f1R/lH7Q+nK1Ca+92GzBUWbF6a7Ys9ZEi/spJGmXLetLjIWrc0VMeSeaIaBkyLbdmpZIdLVBxctz3ni1JpierQXWx74CQh2enwBFbsFZWmqSV2cEocguBPu8NQqgdyzZVk0H0ebAEBQ1Ejzf4WOtSv1fbXj1S/aUMUMoQ2b8Fi2JlZpHsDzqZuYB4VH+hE5ArK3gCPdJvyBaszW4i5jMSXKktrk7Tt2CWFFqTkzoWxbvyt3WRBsG62iArikXfCJbxQvV4MooZ9anXkhxa7mkbgubz6BYsgl4f9rZyvfmFZrHlbqYoSZJMhVsMMgAlSbIbph8iUrmVWytkm4Lam6kHlUkwPNsL9Nkcr30x/RAReZeC6OnpRSZ0D2vw4my1MiN6UFtnBn2RGnHSU4g4ueKuuXucHs2PM8D95tcPEbXjUeR0Iwp08OsHQQs+1wbtP2tfjtiSrtsybTJzL0BRVo67t65nxXwKZgHNbLjtjjXYRZwoSRmS9QRwNhGratQkpO3mshOaJXjq3p7CeJGyKaSuUe26RqYFIGTQNNnWqSMcdjRNjtrKRRI5+STdyDs75Fi4naTSuK+axCMLnSSD+nzyn18BKMqpI1fmFY4a7fRefavepVgml5deRjQLVHcGhX1h/0dEJCPpydX7ki5kRUUY2RbNtFWQ0vlafman9wa0qP6x6Mlt037k74AOSFT2g2yvjkYGg+viHwidCM+A+EXmAAAAAElFTkSuQmCC";

export class FormationLabelQuad {
   constructor({ device }) {
      if (!device) throw new Error("FormationLabelQuad: device is required");

      this.device = device;

      /** The project seed: a formation may be placed at random. */
      this.seed = 0;

      this._pipeline = null;
      this._pipelineKey = "";
      this._bgl = null;
      this._uniformSlots = new Map();
      this._gpuStates = new WeakMap();
      this._gpuStateSet = new Set();
      this._vertexBuffer = null;
      this._indexBuffer = null;
      this._indexCount = 6;
      this._atlasTexture = null;
      this._atlasView = null;
      this._atlasSampler = null;
      this._atlasSize = [1, 1];
      this._atlasReady = false;
      this._atlasLoadStarted = false;
      this._atlasLoadFailed = false;

      this._uniformData = new Float32Array(52);

      this._shader = device.createShaderModule({
         label: "FormationLabelQuad.hardcoded.wgsl",
         code: /* wgsl */`
struct LabelParams {
  viewProj : mat4x4<f32>,
  pos      : vec4<f32>,
	  rot      : vec4<f32>,
	  scl      : vec4<f32>,
	  anchor   : vec4<f32>,
	  size     : vec4<f32>,
	  glyph    : vec4<f32>,
	  offset   : vec4<f32>,
	  bg       : vec4<f32>,
	  fg       : vec4<f32>,
	};

@group(0) @binding(0)
var<uniform> params : LabelParams;
@group(0) @binding(1)
var glyphSampler : sampler;
@group(0) @binding(2)
var glyphAtlas : texture_2d<f32>;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

fn mat3_from_euler(rot: vec3<f32>) -> mat3x3<f32> {
  let cx = cos(rot.x);
  let sx = sin(rot.x);
  let cy = cos(rot.y);
  let sy = sin(rot.y);
  let cz = cos(rot.z);
  let sz = sin(rot.z);

  let r00 = cz * cy;
  let r01 = cz * sy * sx - sz * cx;
  let r02 = cz * sy * cx + sz * sx;

  let r10 = sz * cy;
  let r11 = sz * sy * sx + cz * cx;
  let r12 = sz * sy * cx - cz * sx;

  let r20 = -sy;
  let r21 = cy * sx;
  let r22 = cy * cx;

  return mat3x3<f32>(
    vec3<f32>(r00, r10, r20),
    vec3<f32>(r01, r11, r21),
    vec3<f32>(r02, r12, r22),
  );
}

@vertex
fn vs_main(@location(0) localPos : vec2<f32>) -> VSOut {
  let rot = mat3_from_euler(params.rot.xyz);
  let anchor = params.anchor.xyz * params.scl.xyz;
  let local = anchor + params.offset.xyz + vec3<f32>(localPos * params.size.xy, 0.0);
  let world = params.pos.xyz + rot * local;

  var out : VSOut;
  out.pos = params.viewProj * vec4<f32>(world, 1.0);
  out.uv = params.glyph.xy + vec2<f32>(localPos.x, 1.0 - localPos.y) * params.glyph.zw;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  if (params.glyph.z > 0.0 && params.glyph.w > 0.0) {
    let mask = step(0.5, textureSample(glyphAtlas, glyphSampler, in.uv).r);
    return vec4<f32>(mix(params.bg.rgb, params.fg.rgb, mask), 1.0);
  }
  return vec4<f32>(params.bg.rgb, 1.0);
}
`,
      });

      this._createStaticBuffers();
      this._createFallbackAtlas();
      this._createBindGroupLayout();
   }

   _createStaticBuffers() {
      const device = this.device;

      const vertices = new Float32Array([
          0.0,  0.0,
          1.0,  0.0,
          1.0,  1.0,
          0.0,  1.0,
      ]);

      const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);

      this._vertexBuffer = device.createBuffer({
         label: "FormationLabelQuad.vertexBuffer",
         size: vertices.byteLength,
         usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });

      this._indexBuffer = device.createBuffer({
         label: "FormationLabelQuad.indexBuffer",
         size: indices.byteLength,
         usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });

      device.queue.writeBuffer(this._vertexBuffer, 0, vertices);
      device.queue.writeBuffer(this._indexBuffer, 0, indices);
   }

   _createFallbackAtlas() {
      const device = this.device;

      this._atlasTexture = device.createTexture({
         label: "FormationLabelQuad.fallbackAtlas",
         size: [1, 1, 1],
         format: "rgba8unorm",
         usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });

      device.queue.writeTexture(
         { texture: this._atlasTexture },
         new Uint8Array([255, 255, 255, 255]),
         { bytesPerRow: 4, rowsPerImage: 1 },
         [1, 1, 1]
      );

      this._atlasView = this._atlasTexture.createView();
      this._atlasSampler = device.createSampler({
         label: "FormationLabelQuad.atlasSampler",
         magFilter: "nearest",
         minFilter: "nearest",
      });
   }

   _ensureAtlasLoadStarted() {
      if (this._atlasLoadStarted || this._atlasLoadFailed) return;
      this._atlasLoadStarted = true;

      if (typeof fetch !== "function" || typeof createImageBitmap !== "function") {
         this._atlasLoadFailed = true;
         console.warn?.("FormationLabelQuad: fetch/createImageBitmap unavailable; using fallback glyph atlas.");
         return;
      }

      fetch(LABEL_ATLAS_DATA_URL)
         .then((res) => {
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            return res.blob();
         })
         .then((blob) => createImageBitmap(blob))
         .then((bitmap) => this._uploadAtlasBitmap(bitmap))
         .catch((err) => {
            this._atlasLoadFailed = true;
            console.warn?.("FormationLabelQuad: failed to load the glyph atlas; using the fallback.", err);
         });
   }

   _uploadAtlasBitmap(bitmap) {
      if (!this.device || !bitmap) return;

      const width = Number(bitmap.width);
      const height = Number(bitmap.height);
      if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
         throw new Error("glyph atlas has invalid dimensions");
      }

      const texture = this.device.createTexture({
         label: "FormationLabelQuad.glyphAtlas",
         size: [width, height, 1],
         format: "rgba8unorm",
         usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });

      this.device.queue.copyExternalImageToTexture(
         { source: bitmap },
         { texture },
         [width, height, 1]
      );

      const oldTexture = this._atlasTexture;
      this._atlasTexture = texture;
      this._atlasView = texture.createView();
      this._atlasSize = [width, height];
      this._atlasReady = true;
      this._invalidateUniformSlots();

      try { bitmap.close?.(); } catch { }
      try { oldTexture?.destroy?.(); } catch { }
   }

   _createBindGroupLayout() {
      this._bgl = this.device.createBindGroupLayout({
         label: "FormationLabelQuad.bgl",
         entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
         ],
      });
   }

   ensurePipeline({ colorFormat, depthFormat }) {
      const key = `${colorFormat}|${depthFormat}`;
      if (this._pipeline && this._pipelineKey === key) return;

      this._colorFormat = colorFormat;
      this._depthFormat = depthFormat;

      const layout = this.device.createPipelineLayout({
         label: "FormationLabelQuad.pipelineLayout",
         bindGroupLayouts: [this._bgl],
      });

      this._pipeline = this.device.createRenderPipeline({
         label: "FormationLabelQuad.pipeline",
         layout,
         vertex: {
            module: this._shader,
            entryPoint: "vs_main",
            buffers: [
               {
                  arrayStride: 2 * 4,
                  attributes: [
                     { shaderLocation: 0, offset: 0, format: "float32x2" },
                  ],
               },
            ],
         },
         fragment: {
            module: this._shader,
            entryPoint: "fs_main",
            targets: [{ format: colorFormat }],
         },
         primitive: {
            topology: "triangle-list",
            cullMode: "none",
         },
         depthStencil: {
            format: depthFormat,
            depthWriteEnabled: false,
            depthCompare: "always",
         },
      });

      this._pipelineKey = key;
   }

   encode(pass, { viewProj, eye, background, formation, index = 0 } = {}) {
      if (!this._pipeline || !viewProj) return false;
      this._ensureAtlasLoadStarted();

      const gpuState = this._getGpuTransformState(formation);
      const labelState = this._makeLabelState({ eye, background, formation, index });
      if (!labelState) return false;

      pass.setPipeline(gpuState?.pipeline || this._pipeline);
      pass.setVertexBuffer(0, this._vertexBuffer);
      pass.setIndexBuffer(this._indexBuffer, "uint16");

      const backgroundSlot = this._getUniformSlot(index, 0);
      this._writeUniforms({
         viewProj,
         slot: backgroundSlot,
         transform: labelState.transform,
         anchor: labelState.anchor,
         offset: [0, 0, 0],
         size: labelState.size,
         glyph: [0, 0, 0, 0],
         bg: labelState.bg,
         fg: labelState.fg,
      });
      pass.setBindGroup(0, backgroundSlot.bindGroup);
      pass.drawIndexed(this._indexCount, 1, 0, 0, 0);

      if (!this._atlasReady) return true;

      for (let i = 0; i < labelState.text.length; i++) {
         const glyph = this._glyphRect(labelState.text[i]);
         if (!glyph) continue;

         const glyphSlot = this._getUniformSlot(index, i + 1);
         this._writeUniforms({
            viewProj,
            slot: glyphSlot,
            transform: labelState.transform,
            anchor: [
               labelState.anchor[0],
               labelState.anchor[1],
               labelState.anchor[2],
            ],
            offset: [i * labelState.charSize[0], 0, 0],
            size: labelState.charSize,
            glyph,
            bg: labelState.bg,
            fg: labelState.fg,
         });
         pass.setBindGroup(0, glyphSlot.bindGroup);
         pass.drawIndexed(this._indexCount, 1, 0, 0, 0);
      }

      return true;
   }

   _getGpuTransformState(formation) {
      if (!formation?.program || !this._colorFormat || !this._depthFormat) return null;
      if (this._canUseCpuTransform(formation)) return null;

      const existing = this._gpuStates.get(formation);
      const key = this._makeGpuTransformKey(formation);
      if (existing?.key === key) return existing.state;

      if (existing?.state) {
         existing.state.destroy?.();
      }

      let state = null;
      try {
         const kernel = WGSLFormationBackend.compileDependencyFreeLabelTransform({
            program: formation.program,
         });

         const shader = this.device.createShaderModule({
            label: `FormationLabelQuad.gpuTransform.${formation.name || "unnamed"}`,
            code: kernel.code,
         });

         const layout = this.device.createPipelineLayout({
            label: `FormationLabelQuad.gpuTransformLayout.${formation.name || "unnamed"}`,
            bindGroupLayouts: [this._bgl],
         });

         const pipeline = this.device.createRenderPipeline({
            label: `FormationLabelQuad.gpuTransformPipeline.${formation.name || "unnamed"}`,
            layout,
            vertex: {
               module: shader,
               entryPoint: "vs_main",
               buffers: [kernel.vertexBufferLayout],
            },
            fragment: {
               module: shader,
               entryPoint: "fs_main",
               targets: [{ format: this._colorFormat }],
            },
            primitive: {
               topology: "triangle-list",
               cullMode: "none",
            },
            depthStencil: {
               format: this._depthFormat,
               depthWriteEnabled: false,
               depthCompare: "always",
            },
         });

         state = {
            pipeline,
            destroy: () => {
               this._gpuStateSet.delete(state);
            },
         };
         this._gpuStateSet.add(state);
      } catch {
         state = null;
      }

      this._gpuStates.set(formation, { key, state });
      return state;
   }

   _getUniformSlot(index, subIndex = 0) {
      const safeIndex = Math.max(0, index | 0);
      const safeSubIndex = Math.max(0, subIndex | 0);
      const key = `${safeIndex}:${safeSubIndex}`;
      let slot = this._uniformSlots.get(key);
      if (slot) return slot;

      const buffer = this.device.createBuffer({
         label: `FormationLabelQuad.uniformBuffer.${key}`,
         size: this._uniformData.byteLength,
         usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const bindGroup = this.device.createBindGroup({
         label: `FormationLabelQuad.bg.${key}`,
         layout: this._bgl,
         entries: [
            { binding: 0, resource: { buffer } },
            { binding: 1, resource: this._atlasSampler },
            { binding: 2, resource: this._atlasView },
         ],
      });

      slot = { buffer, bindGroup };
      this._uniformSlots.set(key, slot);
      return slot;
   }

   _invalidateUniformSlots() {
      for (const slot of this._uniformSlots.values()) {
         try { slot?.buffer?.destroy?.(); } catch { }
      }
      this._uniformSlots = new Map();
   }

   _makeLabelState({ eye, background, formation, index }) {
      const cpuTransform = this._formationTransform(formation, index);
      const anchor = this._labelAnchor(formation);
      const distanceScale = this._distanceScale(eye, cpuTransform, anchor);
      const text = this._labelText(formation);
      const bg = this._color3(background, [0, 0, 0]);
      const charSize = [
         LABEL_CHAR_WIDTH * distanceScale,
         LABEL_CHAR_HEIGHT * distanceScale,
      ];

      return {
         text,
         transform: cpuTransform,
         anchor,
         bg,
         fg: [1 - bg[0], 1 - bg[1], 1 - bg[2]],
         charSize,
         size: [
            Math.max(LABEL_CHAR_WIDTH, text.length * LABEL_CHAR_WIDTH) * distanceScale,
            LABEL_CHAR_HEIGHT * distanceScale,
         ],
      };
   }

   _labelAnchor(formation) {
      const coordDom = String(
         formation?.program?.coordDom
         ?? formation?.coordDom
         ?? "SIGNED"
      ).toUpperCase();
      const signed = coordDom === "SIGNED";
      const min = signed ? -1 : 0;
      const max = 1;
      const size = Array.isArray(formation?.size)
         ? formation.size
         : Array.isArray(formation?.dim)
            ? formation.dim
            : [1, 1, 1];
      const hasDepth = Number(size[2] ?? 1) > 1;

      return [
         min,
         max + LABEL_ANCHOR_PAD,
         hasDepth ? max : 0,
      ];
   }

   _writeUniforms({ viewProj, slot, transform, anchor, offset, size, glyph, bg, fg }) {
      this._uniformData.set(viewProj, 0);

      const pos = transform.pos;
      const rot = transform.rot;
      const scl = transform.scl;

      this._uniformData[16] = pos[0];
      this._uniformData[17] = pos[1];
      this._uniformData[18] = pos[2];
      this._uniformData[19] = 0.0;

      this._uniformData[20] = rot[0];
      this._uniformData[21] = rot[1];
      this._uniformData[22] = rot[2];
      this._uniformData[23] = 0.0;

      this._uniformData[24] = scl[0];
      this._uniformData[25] = scl[1];
      this._uniformData[26] = scl[2];
      this._uniformData[27] = 0.0;

      this._uniformData[28] = anchor[0];
      this._uniformData[29] = anchor[1];
      this._uniformData[30] = anchor[2];
      this._uniformData[31] = 0.0;

      this._uniformData[32] = size[0];
      this._uniformData[33] = size[1];
      this._uniformData.set(seedHalves(this.seed), 34);

      this._uniformData[36] = glyph[0];
      this._uniformData[37] = glyph[1];
      this._uniformData[38] = glyph[2];
      this._uniformData[39] = glyph[3];

      this._uniformData[40] = offset[0];
      this._uniformData[41] = offset[1];
      this._uniformData[42] = offset[2];
      this._uniformData[43] = 0.0;

      this._uniformData[44] = bg[0];
      this._uniformData[45] = bg[1];
      this._uniformData[46] = bg[2];
      this._uniformData[47] = 1.0;

      this._uniformData[48] = fg[0];
      this._uniformData[49] = fg[1];
      this._uniformData[50] = fg[2];
      this._uniformData[51] = 1.0;

      this.device.queue.writeBuffer(slot.buffer, 0, this._uniformData);
   }

   _color3(value, fallback) {
      if (!Array.isArray(value)) return [...fallback];
      return [
         this._clamp01(Number(value[0])),
         this._clamp01(Number(value[1])),
         this._clamp01(Number(value[2])),
      ];
   }

   _clamp01(value) {
      if (!Number.isFinite(value)) return 0;
      return Math.min(1, Math.max(0, value));
   }

   _distanceScale(eye, transform, anchor) {
      if (!Array.isArray(eye) || eye.length < 3) return 1;

      const pos = transform?.pos || [0, 0, 0];
      const scl = transform?.scl || [1, 1, 1];
      const worldAnchor = [
         pos[0] + anchor[0] * scl[0],
         pos[1] + anchor[1] * scl[1],
         pos[2] + anchor[2] * scl[2],
      ];

      const distance = Math.hypot(
         Number(eye[0]) - worldAnchor[0],
         Number(eye[1]) - worldAnchor[1],
         Number(eye[2]) - worldAnchor[2]
      );
      if (!Number.isFinite(distance)) return 1;

      const scale = distance / LABEL_DISTANCE_REF;
      return Math.min(
         LABEL_DISTANCE_MAX_SCALE,
         Math.max(LABEL_DISTANCE_MIN_SCALE, scale)
      );
   }

   _labelText(formation) {
      const name = String(formation?.name || "");
      return name.startsWith("~") ? name : `~${name}`;
   }

   _glyphRect(ch) {
      if (ch === " ") return null;

      const glyph = LABEL_CHAR_MAP.get(ch);
      if (!glyph) return null;

      const [atlasW, atlasH] = this._atlasSize;
      const cellW = LABEL_ATLAS_CELL_PX / atlasW;
      const cellH = LABEL_ATLAS_CELL_PX / atlasH;
      return [
         glyph.x * cellW,
         glyph.y * cellH,
         cellW,
         cellH,
      ];
   }

   _formationTransform(formation, index) {
      const slots = formation?.program?.slots || {};
      const pos = this._evalVec3Literal(slots.position?.ast, [0, 0, 0], true)
         || this._fallbackPosition(formation, index);
      const rotRaw = this._evalVec3Literal(slots.rotation?.ast, [0, 0, 0], true) || [0, 0, 0];
      const scl = this._evalVec3Literal(slots.scale?.ast, [1, 1, 1], true) || [1, 1, 1];

      return {
         pos,
         rot: this._rotationToRadians(rotRaw, formation?.program?.rotationUnit),
         scl,
      };
   }

   _canUseCpuTransform(formation) {
      const slots = formation?.program?.slots || {};
      return !!(
         this._evalVec3Literal(slots.position?.ast, [0, 0, 0], false) &&
         this._evalVec3Literal(slots.rotation?.ast, [0, 0, 0], false) &&
         this._evalVec3Literal(slots.scale?.ast, [1, 1, 1], false)
      );
   }

   _evalVec3Literal(ast, fallback, useFallbackForMissing = true) {
      if (!ast || typeof ast !== "object") {
         return useFallbackForMissing ? [...fallback] : null;
      }
      if (ast.type === "scalar") {
         const n = this._evalScalarLiteral(ast);
         return n == null ? null : [n, n, n];
      }
      if (ast.type !== "vector" || !Array.isArray(ast.elements)) return null;

      const out = [];
      let last = fallback[0] ?? 0;
      const length = ast.elements.length;
      for (let i = 0; i < 3; i++) {
         const el = ast.elements[i];
         if (!el) {
            out.push(length === 1 ? last : (fallback[i] ?? 0));
            continue;
         }

         const n = this._evalScalarLiteral(el);
         if (n == null) return null;
         last = n;
         out.push(n);
      }

      return out;
   }

   _evalScalarLiteral(ast) {
      if (!ast || ast.type !== "scalar") return null;
      const n = Number(ast.value);
      return Number.isFinite(n) ? n : null;
   }

   _rotationToRadians(rot, rotationUnit) {
      const unit = String(rotationUnit || "TWO_PI").toUpperCase();
      const factor = unit === "UNIT"
         ? Math.PI * 2
         : unit === "SIGNED"
            ? Math.PI
            : 1;
      return [rot[0] * factor, rot[1] * factor, rot[2] * factor];
   }

   _fallbackPosition(formation, index) {
      const columns = 6;
      const col = index % columns;
      const row = Math.floor(index / columns);
      const size = Array.isArray(formation?.size) ? formation.size : [1, 1, 1];
      const lift = 0.18 + Math.min(0.35, Number(size[1] ?? 1) * 0.02);

      return [-0.75 + col * 0.3, 0.75 - row * 0.22 + lift, 0.08];
   }

   _makeGpuTransformKey(formation) {
      return `${formation?.version ?? 0}|${this._colorFormat}|${this._depthFormat}`;
   }

   destroy() {
      for (const state of Array.from(this._gpuStateSet)) {
         try { state?.destroy?.(); } catch { }
      }
      for (const slot of this._uniformSlots.values()) {
         try { slot?.buffer?.destroy?.(); } catch { }
      }
      try { this._vertexBuffer?.destroy?.(); } catch { }
      try { this._indexBuffer?.destroy?.(); } catch { }

      this._pipeline = null;
      this._bgl = null;
      this._uniformSlots = new Map();
      this._gpuStates = new WeakMap();
      this._gpuStateSet.clear();
      this._vertexBuffer = null;
      this._indexBuffer = null;
      this._shader = null;
      this._atlasReady = false;
      this.device = null;
   }
}
