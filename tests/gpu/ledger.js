/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ledger.js — a GPU resource ledger for leak-checking destroy().
//
// Diagnostic tooling, not part of embedding. Import it BEFORE anything creates
// GPU objects: it wraps GPUDevice.createTexture/createBuffer and the matching
// destroy() calls, and keeps a live set per device. It also counts window
// event listeners added and removed (camera controllers attach to window).

const live = new WeakMap();           // GPUDevice -> Set of live textures/buffers
const owner = new WeakMap();          // resource  -> GPUDevice
// The browser ignores a second addEventListener with the same type + function,
// so count registrations the same way: a set keyed on (type, function).
const listeners = new Map();   // type -> Set of functions

// Unlabelled resources get tagged with the src/ file that created them.
function origin() {
  const line = (new Error().stack || "").split("\n").find((l) => l.includes("/src/") && !l.includes("ledger.js"));
  const m = line && line.match(/\/src\/([^?:)]+)/);
  return m ? `@${m[1]}` : "";
}

function track(device, res) {
  if (!res.label) res.__origin = origin();
  let s = live.get(device);
  if (!s) live.set(device, (s = new Set()));
  s.add(res);
  owner.set(res, device);
  return res;
}
function untrack(res) {
  const d = owner.get(res);
  if (d) live.get(d)?.delete(res);
}

const P = GPUDevice.prototype;
const cT = P.createTexture, cB = P.createBuffer;
P.createTexture = function (desc) { return track(this, cT.call(this, desc)); };
P.createBuffer = function (desc) { return track(this, cB.call(this, desc)); };
const dT = GPUTexture.prototype.destroy, dB = GPUBuffer.prototype.destroy;
GPUTexture.prototype.destroy = function () { untrack(this); return dT.call(this); };
GPUBuffer.prototype.destroy = function () { untrack(this); return dB.call(this); };

const add = EventTarget.prototype.addEventListener, rem = EventTarget.prototype.removeEventListener;
window.addEventListener = function (type, fn, ...rest) {
  if (!listeners.has(type)) listeners.set(type, new Set());
  listeners.get(type).add(fn);
  return add.call(this, type, fn, ...rest);
};
window.removeEventListener = function (type, fn, ...rest) {
  listeners.get(type)?.delete(fn);
  return rem.call(this, type, fn, ...rest);
};

/** Live (created, not destroyed) resources on a device, split by kind and labelled. */
export function liveOn(device) {
  const s = live.get(device) ?? new Set();
  const out = { textures: 0, buffers: 0, bytes: 0, labels: {} };
  for (const r of s) {
    const isTex = r instanceof GPUTexture;
    if (isTex) { out.textures++; out.bytes += r.width * r.height * (r.depthOrArrayLayers || 1) * 16; }
    else { out.buffers++; out.bytes += r.size; }
    const key = (r.label || r.__origin || (isTex ? "(texture)" : "(buffer)")).replace(/[:#][^/]*$/, "").slice(0, 48);
    out.labels[key] = (out.labels[key] || 0) + 1;
  }
  return out;
}

/** Window listeners currently registered (deduplicated the way the browser does). */
export function windowListeners() { let n = 0; for (const set of listeners.values()) n += set.size; return n; }
