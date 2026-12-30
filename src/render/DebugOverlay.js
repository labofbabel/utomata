/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// DebugOverlay.js
// World-space debug overlay: grid + axes.
// VUport-owned: persistent GPU resources; encode() draws inside an existing render pass.
//
// Key correctness points:
// - Storage buffer uses vec4 alignment (WGSL requires 16-byte alignment in storage structs).
// - Pipeline declares depthStencil if render pass has depth attachment.
// - Pipeline is cached per (colorFormat, depthFormat).

// What a line lies in: a grid line in one plane, an axis in two.
const LINE = { xy: 0, xz: 1, yz: 2, x: 3, y: 4, z: 5 };
const VP_FLOATS = 24; // mat4x4<f32> + array<vec4<f32>, 2>

/** Is this a grid setGridType takes: "none", or planes in any order and separator? */
export const isGridType = (type) => /^(none|(xy|xz|yz)([^a-z0-9]*(xy|xz|yz)){0,2})$/.test(type);

/**
 * Depth offsets that put each kind of line just behind its plane, so a surface
 * lying in the plane covers it cleanly. A line and a surface are sampled up to
 * a pixel apart, so the offset is the plane's depth change over one pixel.
 */
function depthOffsets(viewProj, origin, width, height) {
   const column = (i) => viewProj.subarray(i * 4, i * 4 + 4);
   const [X, Y, Z] = [column(0), column(1), column(2)];
   const O = column(3).map((w, r) => w + X[r] * origin[0] + Y[r] * origin[1] + Z[r] * origin[2]);

   const slope = (U, V) => {
      // The plane through O, U and V in clip space: a·x + b·y + c·z + d·w = 0.
      const det = (i, j, k) =>
         O[i] * (U[j] * V[k] - U[k] * V[j]) -
         O[j] * (U[i] * V[k] - U[k] * V[i]) +
         O[k] * (U[i] * V[j] - U[j] * V[i]);
      const a = det(1, 2, 3), b = -det(0, 2, 3), c = det(0, 1, 3);
      const perPixel = (Math.abs(a) * 2 / width + Math.abs(b) * 2 / height) / Math.abs(c);
      return 1e-5 + Math.min(perPixel || 0, 2e-3); // capped: a plane seen edge-on
   };

   const xy = slope(X, Y), xz = slope(X, Z), yz = slope(Y, Z);
   return [xy, xz, yz, Math.max(xy, xz), Math.max(xy, yz), Math.max(xz, yz)];
}

export class DebugOverlay {
   constructor({ device }) {
      if (!device) throw new Error("DebugOverlay: device is required");
      this.device = device;

      this.enabled = true;

      this.settings = {
         grid: {
            enabled: true,
            plane: "none",     // "xz" | "xy" | "yz"
            size: 50,
            step: 1,
            offset: [0, 0, 0], // optional grid offset (world)
            majorEvery: 10,
            // light grey palette
            minor: [0.25, 0.25, 0.25],
            major: [0.35, 0.35, 0.35],
            origin: [0.45, 0.45, 0.45],
         },
         axes: {
            enabled: true,
            length: 0.5,
            colors: {
               x: [1.0, 0.2, 0.2],
               y: [0.2, 1.0, 0.2],
               z: [0.2, 0.4, 1.0],
            },
         },
      };

      // GPU state
      this._pipeline = null;
      this._pipelineKey = ""; // `${colorFormat}|${depthFormat}`
      this._bgl = null;
      this._bg = null;

      // Uniform: viewProj
      this._vpBuf = device.createBuffer({
         label: "DebugOverlay.vpBuf",
         size: VP_FLOATS * 4,
         usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      // Storage: segments (vec4 aligned)
      this._segBuf = null;
      this._segCap = 0;   // segment capacity
      this._segCount = 0; // current count
      this._segments = new Float32Array(0);
      this._dirty = true;

      // WGSL shader (vec4 layout for storage)
      this._shader = device.createShaderModule({
         label: "DebugOverlay.wgsl",
         code: /* wgsl */ `
struct VP {
  viewProj : mat4x4<f32>,
  behind   : array<vec4<f32>, 2>,   // depth offset per line kind (LINE)
};

struct Segment {
  a_pos : vec4<f32>,
  a_col : vec4<f32>,
  b_pos : vec4<f32>,
  b_col : vec4<f32>,
};

@group(0) @binding(0) var<uniform> vp : VP;
@group(0) @binding(1) var<storage, read> segs : array<Segment>;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) col : vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32,
           @builtin(instance_index) iid : u32) -> VSOut {
  let s = segs[iid];

  var p : vec3<f32>;
  var c : vec3<f32>;
  if (vid == 0u) {
    p = s.a_pos.xyz;
    c = s.a_col.xyz;
  } else {
    p = s.b_pos.xyz;
    c = s.b_col.xyz;
  }

  var out : VSOut;
  out.pos = vp.viewProj * vec4<f32>(p, 1.0);
  let kind = u32(s.a_pos.w);
  out.pos.z += vp.behind[kind / 4u][kind % 4u] * out.pos.w;
  out.col = c;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  return vec4<f32>(in.col, 1.0);
}
`,
      });

      // Bind group layout: VP uniform + segments storage
      this._bgl = device.createBindGroupLayout({
         label: "DebugOverlay.bgl",
         entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
         ],
      });

      // Initial build
      this.rebuild();
   }

   // ---------------------------------------------------------------------------
   // Public API
   // ---------------------------------------------------------------------------

   set(partial = {}) {
      if (typeof partial.enabled === "boolean") this.enabled = partial.enabled;

      if (partial.grid) {
         this.settings.grid = { ...this.settings.grid, ...partial.grid };

         const mode = partial.grid.planes ?? partial.grid.plane;

         if (mode === "none") {
            this.settings.grid.enabled = false;
            this.settings.axes.enabled = false;
         } else if (mode !== undefined) {
            this.settings.grid.enabled = true;
            this.settings.axes.enabled = true;
         }
      }

      if (partial.axes) {
         this.settings.axes = { ...this.settings.axes, ...partial.axes };

         if (partial.axes.colors) {
            this.settings.axes.colors = {
               ...this.settings.axes.colors,
               ...partial.axes.colors,
            };
         }
      }

      this.rebuild();
   }

   /**
    * Rebuild CPU segment list for current settings (grid/axes).
    * Upload happens lazily on next encode().
    */
   rebuild() {

      const segs = [];

      if (this.settings.grid?.enabled) this._buildGrid(segs, this.settings.grid);
      if (this.settings.axes?.enabled) this._buildAxes(segs, this.settings.axes);

      // vec4-aligned: 16 floats per segment
      const floatsPerSeg = 16;
      this._segments = new Float32Array(segs.length * floatsPerSeg);

      let o = 0;
      for (const s of segs) {
         // a_pos (vec4), its w the line kind
         this._segments[o++] = s.ax; this._segments[o++] = s.ay; this._segments[o++] = s.az; this._segments[o++] = s.kind;
         // a_col (vec4)
         this._segments[o++] = s.ar; this._segments[o++] = s.ag; this._segments[o++] = s.ab; this._segments[o++] = 1.0;
         // b_pos (vec4)
         this._segments[o++] = s.bx; this._segments[o++] = s.by; this._segments[o++] = s.bz; this._segments[o++] = 1.0;
         // b_col (vec4)
         this._segments[o++] = s.br; this._segments[o++] = s.bg; this._segments[o++] = s.bb; this._segments[o++] = 1.0;
      }

      this._segCount = segs.length;
      this._ensureSegBuffer(this._segCount);
      this._dirty = true;
   }

   /**
    * Must be called with the exact formats used in the active render pass.
    * This caches the pipeline for that attachment signature.
    */
   ensurePipeline({ colorFormat, depthFormat }) {
      const key = `${colorFormat}|${depthFormat}`;
      if (this._pipeline && this._pipelineKey === key) return;

      const pl = this.device.createPipelineLayout({
         label: "DebugOverlay.pl",
         bindGroupLayouts: [this._bgl],
      });

      this._pipeline = this.device.createRenderPipeline({
         label: "DebugOverlay.pipeline",
         layout: pl,
         vertex: { module: this._shader, entryPoint: "vs_main" },
         fragment: {
            module: this._shader,
            entryPoint: "fs_main",
            targets: [{ format: colorFormat }],
         },
         primitive: { topology: "line-list" },
         depthStencil: {
            format: depthFormat,       // must match pass depth format
            depthWriteEnabled: false,
            depthCompare: "less-equal",
         },
      });

      this._pipelineKey = key;
      this._ensureBindGroup();
   }

   /**
    * Encode draw calls into an existing render pass.
    * @param {GPURenderPassEncoder} pass
    * @param {Float32Array} viewProj - 16 floats
    * @param {number} width - target size in pixels
    * @param {number} height
    */
   encode(pass, viewProj, width, height) {
      if (!this.enabled) return;
      if (!this._pipeline || !this._bg) return;
      if (!this._segCount) return;

      const vp = new Float32Array(VP_FLOATS);
      vp.set(viewProj);
      vp.set(depthOffsets(vp, this.settings.grid.offset ?? [0, 0, 0], width, height), 16);
      this.device.queue.writeBuffer(this._vpBuf, 0, vp);

      if (this._dirty) {
         this.device.queue.writeBuffer(this._segBuf, 0, this._segments);
         this._dirty = false;
      }

      pass.setPipeline(this._pipeline);
      pass.setBindGroup(0, this._bg);
      pass.draw(2, this._segCount, 0, 0);
   }

   destroy() {
      try { this._vpBuf?.destroy?.(); } catch { }
      try { this._segBuf?.destroy?.(); } catch { }
      this._vpBuf = null;
      this._segBuf = null;
      this._bg = null;
      this._pipeline = null;
      this.device = null;
   }

   // ---------------------------------------------------------------------------
   // Internal GPU helpers
   // ---------------------------------------------------------------------------

   _ensureSegBuffer(minSegments) {
      const need = Math.max(0, minSegments | 0);
      if (need === 0) return;

      // 16 floats per segment * 4 bytes = 64 bytes
      const bytesPerSeg = 64;

      if (!this._segBuf || this._segCap < need) {
         let cap = Math.max(1, this._segCap);
         while (cap < need) cap = Math.floor(cap * 1.5) + 32;
         this._segCap = cap;

         this._segBuf?.destroy();
         this._segBuf = this.device.createBuffer({
            label: "DebugOverlay.segBuf",
            size: this._segCap * bytesPerSeg,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
         });

         this._ensureBindGroup();
         this._dirty = true;
      }
   }

   _ensureBindGroup() {
      if (!this._segBuf) return;

      this._bg = this.device.createBindGroup({
         label: "DebugOverlay.bg",
         layout: this._bgl,
         entries: [
            { binding: 0, resource: { buffer: this._vpBuf } },
            { binding: 1, resource: { buffer: this._segBuf } },
         ],
      });
   }

   // ---------------------------------------------------------------------------
   // Segment generation
   // ---------------------------------------------------------------------------

   _push(segs, kind, ax, ay, az, ar, ag, ab, bx, by, bz, br, bg, bb) {
      segs.push({ kind, ax, ay, az, ar, ag, ab, bx, by, bz, br, bg, bb });
   }

   _buildAxes(segs, axes) {
      const L = Math.max(0.001, axes.length ?? 0.5);
      const c = axes.colors || {};
      const cx = c.x || [1, 0, 0];
      const cy = c.y || [0, 1, 0];
      const cz = c.z || [0, 0, 1];

      // X
      this._push(segs, LINE.x, 0, 0, 0, cx[0], cx[1], cx[2], L, 0, 0, cx[0], cx[1], cx[2]);
      // Y
      this._push(segs, LINE.y, 0, 0, 0, cy[0], cy[1], cy[2], 0, L, 0, cy[0], cy[1], cy[2]);
      // Z
      this._push(segs, LINE.z, 0, 0, 0, cz[0], cz[1], cz[2], 0, 0, L, cz[0], cz[1], cz[2]);
   }


   _buildGrid(segs, grid = {}) {
      const size = Math.max(0.1, grid.size ?? 50);
      const step = Math.max(0.01, grid.step ?? 1);
      const majorEvery = Math.max(1, grid.majorEvery ?? 10);
      const off = grid.offset || [0, 0, 0];

      const minor = grid.minor || [0.15, 0.15, 0.15];
      const major = grid.major || [0.35, 0.35, 0.35];
      const origin = grid.origin || major;

      const planes = this._normalizeGridPlanes(grid.planes ?? grid.plane ?? "xy");

      if (!planes.size) return;

      const n = Math.floor(size / step);

      const pushLine = (plane, a, b, col) => {
         this._push(
            segs, LINE[plane],
            a[0], a[1], a[2], col[0], col[1], col[2],
            b[0], b[1], b[2], col[0], col[1], col[2]
         );
      };

      const lineColor = (i) => {
         if (i === 0) return origin;
         return (i % majorEvery) === 0 ? major : minor;
      };

      for (let i = -n; i <= n; i++) {
         const t = i * step;
         const col = lineColor(i);

         if (planes.has("xy")) {
            // XY plane: z fixed.

            // Lines parallel to X at varying Y.
            pushLine("xy",
               [off[0] - size, off[1] + t, off[2]],
               [off[0] + size, off[1] + t, off[2]],
               col
            );

            // Lines parallel to Y at varying X.
            pushLine("xy",
               [off[0] + t, off[1] - size, off[2]],
               [off[0] + t, off[1] + size, off[2]],
               col
            );
         }

         if (planes.has("xz")) {
            // XZ plane: y fixed.

            // Lines parallel to X at varying Z.
            pushLine("xz",
               [off[0] - size, off[1], off[2] + t],
               [off[0] + size, off[1], off[2] + t],
               col
            );

            // Lines parallel to Z at varying X.
            pushLine("xz",
               [off[0] + t, off[1], off[2] - size],
               [off[0] + t, off[1], off[2] + size],
               col
            );
         }

         if (planes.has("yz")) {
            // YZ plane: x fixed.

            // Lines parallel to Y at varying Z.
            pushLine("yz",
               [off[0], off[1] - size, off[2] + t],
               [off[0], off[1] + size, off[2] + t],
               col
            );

            // Lines parallel to Z at varying Y.
            pushLine("yz",
               [off[0], off[1] + t, off[2] - size],
               [off[0], off[1] + t, off[2] + size],
               col
            );
         }
      }
   }


   _normalizeGridPlanes(mode) {
      if (mode instanceof Set) return mode;

      if (Array.isArray(mode)) {
         return new Set(mode.filter(p => p === "xy" || p === "xz" || p === "yz"));
      }

      const s = String(mode ?? "xy").toLowerCase().replace(/[^xyz]/g, "");

      if (!s || s === "none") return new Set();

      // Accept explicit/legacy aliases.
      const aliases = {
         none: [],
         xy: ["xy"],
         xz: ["xz"],
         yz: ["yz"],

         xyxz: ["xy", "xz"],
         xzyx: ["xy", "xz"],

         xyyz: ["xy", "yz"],
         xyzy: ["xy", "yz"],
         yzxy: ["xy", "yz"],
         zyxy: ["xy", "yz"],

         xzyz: ["xz", "yz"],
         zyxz: ["xz", "yz"],
         yzxz: ["xz", "yz"],

         xyxzyz: ["xy", "xz", "yz"],
         xyzxyz: ["xy", "xz", "yz"],
      };

      if (aliases[s]) return new Set(aliases[s]);

      // Fallback: parse any concatenated pair occurrence.
      const out = new Set();

      if (s.includes("xy") || s.includes("yx")) out.add("xy");
      if (s.includes("xz") || s.includes("zx")) out.add("xz");
      if (s.includes("yz") || s.includes("zy")) out.add("yz");

      return out;
   }


}


