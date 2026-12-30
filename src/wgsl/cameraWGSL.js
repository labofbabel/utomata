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

  // From the viewport's projection; uto_depth01 needs them under perspective.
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
