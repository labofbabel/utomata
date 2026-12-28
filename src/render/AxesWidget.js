/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// AxesWidget.js
// Screen-space axes gizmo rendered into a small corner viewport.
// Drawn in a second render pass (loadOp: "load") so it doesn't touch VUport internals.

export class AxesWidget {
  constructor({ device, colorFormat = "bgra8unorm" }) {
    if (!device) throw new Error("AxesWidget: device is required");
    this.device = device;
    this.colorFormat = colorFormat;

    this.enabled = true;

    this.settings = {
      sizePx: 90,
      marginPx: 12,
      length: 1.0,        // in widget local units
      thickness: 1.0,     // currently unused (line-list)
      colors: {
        x: [1.0, 0.2, 0.2],
        y: [0.2, 1.0, 0.2],
        z: [0.2, 0.4, 1.0],
      },
      // if you want “camera-relative” feel, this is correct:
      // axes are transformed by view rotation (world→view)
    };

    // uniform: 4x4 matrix used as a packed 3x3 view-rotation (upper-left)
    this._rotBuf = device.createBuffer({
      label: "AxesWidget.rotBuf",
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._bgl = device.createBindGroupLayout({
      label: "AxesWidget.bgl",
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });

    this._bg = device.createBindGroup({
      label: "AxesWidget.bg",
      layout: this._bgl,
      entries: [{ binding: 0, resource: { buffer: this._rotBuf } }],
    });

    this._shader = device.createShaderModule({
      label: "AxesWidget.wgsl",
      code: /* wgsl */ `
struct Rot { m : mat4x4<f32> };
@group(0) @binding(0) var<uniform> rot : Rot;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) col : vec3<f32>,
};

fn axisColor(axis: u32) -> vec3<f32> {
  // 0=x, 1=y, 2=z
  if (axis == 0u) { return vec3<f32>(1.0, 0.2, 0.2); }
  if (axis == 1u) { return vec3<f32>(0.2, 1.0, 0.2); }
  return vec3<f32>(0.2, 0.4, 1.0);
}

fn axisVector(axis: u32, isTip: bool) -> vec3<f32> {
  // local axis in world space, length 1.0
  if (!isTip) { return vec3<f32>(0.0, 0.0, 0.0); }
  if (axis == 0u) { return vec3<f32>(1.0, 0.0, 0.0); }
  if (axis == 1u) { return vec3<f32>(0.0, 1.0, 0.0); }
  return vec3<f32>(0.0, 0.0, 1.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VSOut {
  // 3 lines * 2 vertices = 6 vertices total
  let axis = vid / 2u;           // 0..2
  let isTip = (vid & 1u) == 1u;  // 0=origin, 1=tip

  // rotate world axis into view space using the 3x3 in rot.m
  let v = (rot.m * vec4<f32>(axisVector(axis, isTip), 0.0)).xyz;

  // project into 2D widget space (view x/y), keep it inside [-0.8..0.8]
  // scale factor is applied on CPU by writing a scaled matrix if desired.
  let p2 = vec2<f32>(v.x, v.y) * 0.8;

  var out : VSOut;
  out.pos = vec4<f32>(p2, 0.0, 1.0);
  out.col = axisColor(axis);
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  return vec4<f32>(in.col, 1.0);
}
`,
    });

    this._pipeline = device.createRenderPipeline({
      label: "AxesWidget.pipeline",
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this._bgl],
      }),
      vertex: { module: this._shader, entryPoint: "vs_main" },
      fragment: {
        module: this._shader,
        entryPoint: "fs_main",
        targets: [{ format: this.colorFormat }],
      },
      primitive: { topology: "line-list" },
      // No depthStencil here because this pass will not attach depth.
    });
  }

  set(partial = {}) {
    if (typeof partial.enabled === "boolean") this.enabled = partial.enabled;
    this.settings = { ...this.settings, ...partial };
    if (partial.colors) {
      this.settings.colors = { ...this.settings.colors, ...partial.colors };
    }
  }

  /**
   * Render into top-right corner using viewport+scissor on a second render pass.
   * @param {GPUCommandEncoder} encoder
   * @param {GPUTextureView} colorView
   * @param {number} canvasW
   * @param {number} canvasH
   * @param {Float32Array} viewRot4x4 - 16 floats: upper-left 3x3 = world->view rotation
   * @param {string} [label] - render pass label
   */
  render(encoder, { colorView, canvasW, canvasH, viewRot4x4, label = "AxesWidget" }) {
    if (!this.enabled) return;
    if (!encoder || !colorView || !canvasW || !canvasH || !viewRot4x4) return;

    this.device.queue.writeBuffer(this._rotBuf, 0, viewRot4x4);

    const size = Math.max(16, this.settings.sizePx | 0);
    const margin = Math.max(0, this.settings.marginPx | 0);

    const x = Math.max(0, canvasW - margin - size);
    const y = Math.max(0, margin);

    const pass = encoder.beginRenderPass({
      label,
      colorAttachments: [{
        view: colorView,
        loadOp: "load",
        storeOp: "store",
      }],
    });

    // IMPORTANT: safeSetViewportAndScissor already sets both viewport + scissor.
    const ok = this.safeSetViewportAndScissor(pass, canvasW, canvasH, x, y, size, size);

    if (ok) {
      pass.setPipeline(this._pipeline);
      pass.setBindGroup(0, this._bg);
      pass.draw(6, 1, 0, 0);
    }

    pass.end();
  }

  safeSetViewportAndScissor(pass, targetW, targetH, x, y, w, h) {
    // Guard against bogus targets
    if (targetW <= 0 || targetH <= 0) return false;

    // Clamp origin
    x = Math.max(0, Math.min(x, targetW));
    y = Math.max(0, Math.min(y, targetH));

    // Clamp size so rect stays inside target
    w = Math.max(0, Math.min(w, targetW - x));
    h = Math.max(0, Math.min(h, targetH - y));

    // If rect degenerates, don’t render
    if (w < 1 || h < 1) return false;

    // Viewport is float; scissor is int. Keep them consistent.
    pass.setViewport(x, y, w, h, 0, 1);
    pass.setScissorRect(x | 0, y | 0, w | 0, h | 0);
    return true;
  }

  destroy() {
    try { this._rotBuf?.destroy?.(); } catch { }
    this._rotBuf = null;
  }
}
