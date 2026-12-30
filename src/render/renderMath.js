/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ---------- Math helpers ----------

export function normalize3(v) {
   const x = v[0], y = v[1], z = v[2];
   const len = Math.hypot(x, y, z) || 1.0;
   return [x / len, y / len, z / len];
}

export function mat4Mul(a, b) {
   const out = new Float32Array(16);
   for (let i = 0; i < 4; i++) {
      const ai0 = a[i], ai1 = a[i + 4], ai2 = a[i + 8], ai3 = a[i + 12];
      out[i]      = ai0 * b[0] + ai1 * b[1] + ai2 * b[2]  + ai3 * b[3];
      out[i + 4]  = ai0 * b[4] + ai1 * b[5] + ai2 * b[6]  + ai3 * b[7];
      out[i + 8]  = ai0 * b[8] + ai1 * b[9] + ai2 * b[10] + ai3 * b[11];
      out[i + 12] = ai0 * b[12]+ ai1 * b[13]+ ai2 * b[14] + ai3 * b[15];
   }
   return out;
}


// Right-handed lookAt, camera looking down -Z.
// Objects in front of the camera have z_eye < 0.
export function mat4LookAt(eye, target, up) {
  const [ex, ey, ez] = eye;
  const [tx, ty, tz] = target;
  const [ux, uy, uz] = up;

  // forward = (target - eye), but we will use -forward as camera +Z
  let fx = tx - ex;
  let fy = ty - ey;
  let fz = tz - ez;
  let len = Math.hypot(fx, fy, fz) || 1.0;
  fx /= len; fy /= len; fz /= len;

  // right = normalize(cross(forward, up))
  let rx = fy * uz - fz * uy;
  let ry = fz * ux - fx * uz;
  let rz = fx * uy - fy * ux;
  len = Math.hypot(rx, ry, rz) || 1.0;
  rx /= len; ry /= len; rz /= len;

  // up' = cross(right, forward)
  let ux2 = ry * fz - rz * fy;
  let uy2 = rz * fx - rx * fz;
  let uz2 = rx * fy - ry * fx;

  const out = new Float32Array(16);

  // Column-major
  out[0] = rx;  out[1] = ux2; out[2]  = -fx; out[3]  = 0;
  out[4] = ry;  out[5] = uy2; out[6]  = -fy; out[7]  = 0;
  out[8] = rz;  out[9] = uz2; out[10] = -fz; out[11] = 0;

  // Translation
  out[12] = -(rx * ex + ry * ey + rz * ez);
  out[13] = -(ux2 * ex + uy2 * ey + uz2 * ez);
  out[14] =  (fx * ex + fy * ey + fz * ez);
  out[15] = 1;

  return out;
}

/**
 * How far from its target a camera can be after a zoom: within what the
 * viewport draws, 2 x near to far, unless a limit is given. A camera that the
 * code put outside of that can come back, but not go further out.
 */
export function zoomTo(vuport, from, to, { min, max } = {}) {
  const { near = 0.1, far = 100 } = vuport?.getProjection?.() ?? {};
  const hi = max ?? far;
  const lo = Math.min(min ?? 2 * near, hi);
  return Math.max(Math.min(lo, from), Math.min(Math.max(hi, from), to));
}

// Perspective matrix for WebGPU / D3D style depth (z in [0,1]).
// Right-handed, camera at origin looking down -Z.
export function mat4Perspective(fovY, aspect, near, far) {
  const f = 1.0 / Math.tan(fovY * 0.5);
  const out = new Float32Array(16);

  const nf = 1.0 / (near - far);

  // Column-major
  out[0] = f / aspect;
  out[1] = 0;
  out[2] = 0;
  out[3] = 0;

  out[4] = 0;
  out[5] = f;
  out[6] = 0;
  out[7] = 0;

  out[8]  = 0;
  out[9]  = 0;
  out[10] = far * nf;
  out[11] = -1.0;

  out[12] = 0;
  out[13] = 0;
  out[14] = near * far * nf;
  out[15] = 0;

  return out;
}

// Orthographic matrix for WebGPU / D3D style depth (z in [0,1]).
// Right-handed, camera at origin looking down -Z.
// Objects with z_eye in [-far, -near] map into depth [0,1].
export function mat4Ortho(left, right, bottom, top, near, far) {
  const out = new Float32Array(16);

  const rl = right - left;
  const tb = top - bottom;
  const nf = 1 / (near - far); // same nf sign as perspective

  out[0] = 2 / rl;
  out[1] = 0;
  out[2] = 0;
  out[3] = 0;

  out[4] = 0;
  out[5] = 2 / tb;
  out[6] = 0;
  out[7] = 0;

  out[8]  = 0;
  out[9]  = 0;
  out[10] = nf;        // <- key change
  out[11] = 0;

  out[12] = -(right + left) / rl;
  out[13] = -(top + bottom) / tb;
  out[14] = near * nf; // <- key change
  out[15] = 1;

  return out;
}