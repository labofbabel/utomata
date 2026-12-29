/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// WGSLViewportBackend.js
//
// The kernel that computes a viewport's expressions and, from them, the
// camera uniform its formations draw with. Expressions are emitted like a
// field's; the maths after them mirrors VUport's (_computeViewProj,
// _normalizeCamera, _packCameraUniform).

import { WGSLFieldBackend } from "./WGSLFieldBackend.js";
import { WGSLFieldExpressionEmitter } from "./WGSLFieldExpressionEmitter.js";
import { CAMERA_VEC4S, LIGHTS_AT } from "./cameraWGSL.js";
import { VIEWPORT_VALUES, LIGHTS } from "../render/viewportValues.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

const N = VIEWPORT_VALUES.length;

/** vec4s in the output: the Camera struct, then the N values. */
export const OUTPUT_VEC4S = CAMERA_VEC4S + N;

/** vec4s in the input: two of settings, N values (w = 1: use the expression), then `#A.step`s. */
export const INPUT_VEC4S = 3 + N;

const at = (prop) => VIEWPORT_VALUES.findIndex(([p]) => p === prop);
const vec3 = (v) => `vec3<f32>(${v.map((n) => Number(n).toFixed(6)).join(", ")})`;

class ViewportExpressionEmitter extends WGSLFieldExpressionEmitter {
   /** `#A.step` comes with the input; a viewport has no step of its own. */
   _emitFieldParam(node, role) {
      if (node.prop !== "step") return super._emitFieldParam(node, role);
      const i = this.program.fieldParamDependencies.indexOf(node.fieldName);
      return this._applyVec3Swizzle(`vec3<f32>(sim.steps[${i >> 2}][${i & 3}])`, node.swizzle);
   }
}

export class WGSLViewportBackend extends WGSLFieldBackend {
   static compile({ program, uniforms, uniformBindings }) {
      const backend = new WGSLViewportBackend(program, uniforms, {
         mode: "FLOAT", stateDom: "REAL", coordDom: "SIGNED", bound: "CLAMP", uniformBindings,
      });
      const props = Object.keys(program.asts);
      const { exprs, ...decls } = backend._emitExpressions(props.map((p) => program.asts[p]));
      return {
         code: backend._wrap(props, exprs, decls),
         bindingLayout: backend.bindingLayout,
      };
   }

   _emitterClass() { return ViewportExpressionEmitter; }

   _wrap(props, exprs, { reducerDecls, latticeDecls }) {
      const b = this.bindingLayout;
      const D = UTO_DEFAULTS.viewport;
      const steps = Math.max(1, Math.ceil(this.program.fieldParamDependencies.length / 4));

      const computed = props.map((prop, i) => {
         const { decls, expr } = this._hoistHelperCalls(exprs[i]);
         return `  if (sim.values[${at(prop)}].w > 0.0) {\n${decls}    v[${at(prop)}] = ${expr};\n  }`;
      }).join("\n");

      return /* wgsl */`
${this.preamble}

${reducerDecls}

${latticeDecls}

struct ViewportInput {
  aspect : f32,
  baseFovY : f32,
  doubleSided : f32,
  globalStep : u32,
  seed : vec3<u32>,
  step : u32,
  _pad : vec4<f32>,
  values : array<vec4<f32>, ${N}>,
  steps : array<vec4<f32>, ${steps}>,
};

@group(0) @binding(${b.selfOutput})
var<storage, read_write> camera : array<vec4<f32>, ${OUTPUT_VEC4S}>;

@group(0) @binding(${b.sim})
var<uniform> sim : ViewportInput;

${this._emitDependencyTextureDecls()}

${this._emitUniformBufferDecls()}

fn unit3(v: vec3<f32>) -> vec3<f32> {
  let len = length(v);
  return v / select(1.0, len, len > 0.0);
}

fn ease(t: f32) -> f32 { return t * t * (3.0 - 2.0 * t); }

@compute @workgroup_size(1)
fn main() {
  // A viewport has no cells: these stand for the one cell a lookup starts from.
  let dims = vec2<u32>(1u, 1u);
  let ix = 0u;
  let iy = 0u;
  let iz = 0u;
  let cell = vec3<f32>(0.0);
  _uto_seed_salt = sim.seed;

${this._emitTexDimsDecls()}
  var v : array<vec3<f32>, ${N}>;
  for (var i = 0u; i < ${N}u; i++) { v[i] = sim.values[i].xyz; }

${computed}

  let eye = v[${at("position")}];
  let look = v[${at("target")}];
  v[${at("up")}] = unit3(v[${at("up")}]);
${LIGHTS.map((l) => `  v[${at(l.direction)}] = unit3(v[${at(l.direction)}]);`).join("\n")}

  // Comparisons are written so that NaN takes the default.
  let p = v[${at("projection")}];
  let near = select(${vec3(D.projection)}.x, p.x, p.x > 0.0);
  let far = select(near + 1.0, p.y, p.y > near);
  let fov = select(0.0, min(p.z, 1.0), p.z > 0.0);
  v[${at("projection")}] = vec3<f32>(near, far, fov);

  let f = unit3(look - eye);
  let r = unit3(cross(f, v[${at("up")}]));
  let u = cross(r, f);
  let view = mat4x4<f32>(
    vec4<f32>(r.x, u.x, -f.x, 0.0),
    vec4<f32>(r.y, u.y, -f.y, 0.0),
    vec4<f32>(r.z, u.z, -f.z, 0.0),
    vec4<f32>(-dot(r, eye), -dot(u, eye), dot(f, eye), 1.0));

  let perspective = fov > 0.000001;
  let nf = 1.0 / (near - far);
  var proj : mat4x4<f32>;
  if (perspective) {
    let angle = select(
      mix(sim.baseFovY, ${(179 * Math.PI / 180).toFixed(8)}, ease((fov - 0.5) / 0.5)),
      mix(${(5 * Math.PI / 180).toFixed(8)}, sim.baseFovY, ease(fov / 0.5)),
      fov <= 0.5);
    let k = 1.0 / tan(angle * 0.5);
    proj = mat4x4<f32>(
      vec4<f32>(k / sim.aspect, 0.0, 0.0, 0.0),
      vec4<f32>(0.0, k, 0.0, 0.0),
      vec4<f32>(0.0, 0.0, far * nf, -1.0),
      vec4<f32>(0.0, 0.0, near * far * nf, 0.0));
  } else {
    let half = max(0.001, tan(sim.baseFovY * 0.5) * max(0.001, distance(eye, look)));
    proj = mat4x4<f32>(
      vec4<f32>(1.0 / (half * sim.aspect), 0.0, 0.0, 0.0),
      vec4<f32>(0.0, 1.0 / half, 0.0, 0.0),
      vec4<f32>(0.0, 0.0, nf, 0.0),
      vec4<f32>(0.0, 0.0, near * nf, 1.0));
  }

  let viewProj = proj * view;
  for (var i = 0u; i < 4u; i++) { camera[i] = viewProj[i]; }
  camera[4] = vec4<f32>(unit3(eye - look), select(0.0, 1.0, perspective));
  camera[5] = vec4<f32>(sim.doubleSided, eye);
  camera[6] = vec4<f32>(v[${at("ambientColor")}], 0.0);
  camera[7] = vec4<f32>(near, far, 0.0, 0.0);
${LIGHTS.map((l, i) => `  camera[${LIGHTS_AT + 2 * i}] = vec4<f32>(v[${at(l.direction)}], 0.0);
  camera[${LIGHTS_AT + 2 * i + 1}] = vec4<f32>(v[${at(l.color)}], 0.0);`).join("\n")}
  for (var i = 0u; i < ${N}u; i++) { camera[${CAMERA_VEC4S}u + i] = vec4<f32>(v[i], 1.0); }
}
`;
   }
}
