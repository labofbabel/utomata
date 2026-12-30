/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// cameraWGSL.js: the uniform every formation draws with, and the light it
// falls under. VUport._packCameraUniform and WGSLViewportBackend fill it.

import { MAX_LIGHTS } from "../render/viewportValues.js";

/** vec4s in Camera. */
export const CAMERA_VEC4S = 8 + 2 * MAX_LIGHTS;

/**
 * The u32 project seed as two floats that hold it exactly: its high and low 16
 * bits. The camera and label uniforms are written as floats.
 */
export const seedHalves = (seed) => [(seed >>> 16) & 0xffff, seed & 0xffff];

/** WGSL statement: hand the seed to the random helpers, first in each stage. */
export const useSeed = (halves) =>
  `_uto_seed_salt = vec3<u32>((u32(${halves}.x) << 16u) | u32(${halves}.y));`;

/** Where `far` is: vec4 and component. */
export const FAR_AT = [7, 1];

/** vec4 index of the lights: direction and colour of each in turn. */
export const LIGHTS_AT = 8;

export const CAMERA_WGSL = /* wgsl */`struct Light {
  direction : vec3<f32>,
  color     : vec3<f32>,
};

struct Camera {
  viewProj     : mat4x4<f32>,

  viewDir      : vec3<f32>,
  perspective  : f32,

  doubleSided  : f32,
  eyeX         : f32,
  eyeY         : f32,
  eyeZ         : f32,

  ambientColor : vec3<f32>,
  _pad0        : f32,

  // From the viewport's projection; uto_distance needs them.
  near         : f32,
  far          : f32,
  seed         : vec2<f32>,   // the project seed, see seedHalves

  lights       : array<Light, ${MAX_LIGHTS}>,
};`;

export const LIGHTING_WGSL = /* wgsl */`@group(0) @binding(0)
var<uniform> camera : Camera;

fn uto_light(light : Light, N : vec3<f32>) -> vec3<f32> {
  if (all(light.color == vec3<f32>(0.0))) { return vec3<f32>(0.0); }
  return light.color * max(dot(N, normalize(-light.direction)), 0.0);
}

// Non-physical, multiplicative model: intensity lives in the colour magnitudes
// (fill = ambientColor, light = the lights' colours). Lights add up. Written
// out, since a loop over the array draws measurably slower.
fn uto_lighting(N : vec3<f32>) -> vec3<f32> {
  return camera.ambientColor${Array.from({ length: MAX_LIGHTS }, (_, i) => `
    + uto_light(camera.lights[${i}], N)`).join("")};
}`;

/** What a formation's fragment is: shade() fills it in, the entry points write it. */
export const FRAGMENT_OUTPUT_WGSL = /* wgsl */`struct Shaded {
  color  : vec3<f32>,
  normal : vec3<f32>,   // unit length, in the world, on the side that is lit
};

// Distance from the camera along its view, in world units. Orthographic depth
// is linear in position.z; in perspective position.w is 1 / distance.
fn uto_distance(position : vec4<f32>) -> f32 {
  if (camera.perspective > 0.5) { return 1.0 / position.w; }
  return mix(camera.near, camera.far, position.z);
}`;

/** The locations are those of render/viewportOutputs.js. */
export const FRAGMENT_ENTRIES_WGSL = /* wgsl */`struct Outputs {
  @location(0) color  : vec4<f32>,
  @location(1) depth  : f32,
  @location(2) normal : vec4<f32>,
};

@fragment
fn fs(in : VSOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  return vec4<f32>(shade(in, isFront).color, 1.0);
}

@fragment
fn fsOutputs(in : VSOut, @builtin(front_facing) isFront : bool) -> Outputs {
  let s = shade(in, isFront);
  return Outputs(vec4<f32>(s.color, 1.0), uto_distance(in.position), vec4<f32>(s.normal, 0.0));
}`;
