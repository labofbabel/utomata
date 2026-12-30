/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FlyController.js
//
// WASD + mouse-look fly controller, viewport-centric.
//
// Responsibilities:
// - Reads initial camera pose from VUport when activated.
// - Maintains local fly state: eye, yaw, pitch.
// - Converts input into a new eye/target pose.
// - Reports camera pose back through vuport.setCameraPose(...).
//
// It does NOT:
// - call vuport.update(...)
// - know about the bus
// - switch controller modes
// - own canonical camera state

import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

// How far the default camera is from its target.
const HOME_DISTANCE = Math.hypot(...UTO_DEFAULTS.viewport.position.map((v, i) => v - UTO_DEFAULTS.viewport.target[i]));

export class FlyController {
  constructor(vuport, domElement, opts = {}) {
    this.mode = "FLY";

    this.vuport = vuport;
    this.domElement = domElement;

    // Motion parameters. moveSpeed is in units per second at the default
    // distance to the target, and grows with that distance.
    this.moveSpeed = opts.moveSpeed ?? 1.0;
    this.lookSpeed = opts.lookSpeed ?? 0.002;
    this.boostFactor = opts.boostFactor ?? 2.0;

    // Pitch clamp. This is what prevents true free-flight roll/vertical flip.
    // Keep it for now; later we can replace yaw/pitch with a quaternion.
    this.maxPitch = opts.maxPitch ?? Math.PI / 2 - 0.01;
    this.minPitch = opts.minPitch ?? -this.maxPitch;

    // Current local camera state
    this.eye = [0, 0, 2];
    this.target = [0, 0, 0];
    this.up = [0, 1, 0];

    this.yaw = 0;
    this.pitch = 0;
    this.targetDistance = opts.targetDistance ?? 1.0;

    // Input state
    this.keys = new Set();
    this.lookActive = false;
    this.lastX = 0;
    this.lastY = 0;

    // Bind handlers once
    this._onKeyDown = this._onKeyDown.bind(this);
    this._onKeyUp = this._onKeyUp.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onDblClick = this._onDblClick.bind(this);

    // Initial sync from current viewport pose.
    // This is what makes transition from orbit -> fly seamless.
    this.syncFromViewport();
    this.enable();

    this.enable();
  }

  // ---------------------------------------------------------------------------
  // Lifecycle
  // ---------------------------------------------------------------------------

  enable() {
    window.addEventListener("keydown", this._onKeyDown);
    window.addEventListener("keyup", this._onKeyUp);

    if (this.domElement) {
      this.domElement.addEventListener("pointerdown", this._onPointerDown);
      this.domElement.addEventListener("dblclick", this._onDblClick);
    }

    window.addEventListener("pointerup", this._onPointerUp);
    window.addEventListener("pointermove", this._onPointerMove);
  }

  disable() {
    window.removeEventListener("keydown", this._onKeyDown);
    window.removeEventListener("keyup", this._onKeyUp);

    if (this.domElement) {
      this.domElement.removeEventListener("pointerdown", this._onPointerDown);
      this.domElement.removeEventListener("dblclick", this._onDblClick);
    }

    window.removeEventListener("pointerup", this._onPointerUp);
    window.removeEventListener("pointermove", this._onPointerMove);

    this.keys.clear();
    this.lookActive = false;
  }

  setViewport(vuport) {
    this.vuport = vuport;
    this.syncFromViewport();
  }

  // ---------------------------------------------------------------------------
  // Viewport sync
  // ---------------------------------------------------------------------------

  syncFromViewport() {
    const pose = this.vuport?.getCameraPose?.();

    if (!pose) {
      this.eye = [0, 0, 2];
      this.target = [0, 0, 0];
      this.up = [0, 1, 0];
      this.yaw = 0;
      this.pitch = 0;
      this.targetDistance = 1.0;
      return;
    }

    this.eye = copyVec3(pose.eye, [0, 0, 2]);
    this.target = copyVec3(pose.target, [0, 0, 0]);
    this.up = copyVec3(pose.up, [0, 1, 0]);

    this._deriveAnglesFromPose();
  }

  pushToViewport() {
    this.vuport?.setCameraPose?.({
      eye: this.eye,
      target: this.target,
      up: this.up,
    });
  }


  resetView() {
    this.vuport?.resetCameraHome?.();
    this.syncFromViewport();
  }
  // ---------------------------------------------------------------------------
  // Orientation math
  // ---------------------------------------------------------------------------

  _deriveAnglesFromPose() {
    const dir = [
      this.target[0] - this.eye[0],
      this.target[1] - this.eye[1],
      this.target[2] - this.eye[2],
    ];

    const len = Math.hypot(dir[0], dir[1], dir[2]) || 1.0;

    this.targetDistance = len;

    const fwd = [
      dir[0] / len,
      dir[1] / len,
      dir[2] / len,
    ];

    this.yaw = Math.atan2(fwd[0], fwd[2]);
    this.pitch = Math.asin(clamp(fwd[1], -1, 1));
    this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);
  }

  _forwardFromAngles() {
    const cosPitch = Math.cos(this.pitch);
    const sinPitch = Math.sin(this.pitch);
    const sinYaw = Math.sin(this.yaw);
    const cosYaw = Math.cos(this.yaw);

    return normalize3([
      sinYaw * cosPitch,
      sinPitch,
      cosYaw * cosPitch,
    ]);
  }

  _rebuildTargetFromAngles() {
    const fwd = this._forwardFromAngles();
    const d = this.targetDistance || 1.0;

    this.target = [
      this.eye[0] + fwd[0] * d,
      this.eye[1] + fwd[1] * d,
      this.eye[2] + fwd[2] * d,
    ];
  }

  _basisFromCurrentView() {
    const fwd = this._forwardFromAngles();

    const worldUp = [0, 1, 0];

    // right = normalize(fwd x worldUp)
    // This matches your existing handedness.
    let right = cross(fwd, worldUp);

    // Near vertical, fwd x worldUp degenerates.
    // Use a fallback axis to avoid NaNs.
    if (length3(right) < 1e-6) {
      right = [1, 0, 0];
    } else {
      right = normalize3(right);
    }

    const upCam = normalize3(cross(right, fwd));

    return { fwd, right, upCam };
  }

  // ---------------------------------------------------------------------------
  // Input handlers
  // ---------------------------------------------------------------------------

  _onKeyDown(ev) {
    // Keys typed into a text field or an editor, and shortcuts, aren't flight.
    if (ev.ctrlKey || ev.metaKey || ev.altKey || isTextEntry(ev)) return;
    this.keys.add(ev.code);
  }

  _onKeyUp(ev) {
    this.keys.delete(ev.code);
  }

  _onPointerDown(ev) {
    if (ev.button !== 0) return;

    this.lookActive = true;
    this.lastX = ev.clientX;
    this.lastY = ev.clientY;

    this.domElement?.setPointerCapture?.(ev.pointerId);

    // Resync at gesture start in case UI fields or another controller changed pose.
    this.syncFromViewport();
  }

  _onPointerUp(ev) {
    if (!this.lookActive) return;

    this.lookActive = false;

    try {
      this.domElement?.releasePointerCapture?.(ev.pointerId);
    } catch (_) { }
  }

  _onPointerMove(ev) {
    if (!this.lookActive) return;

    const dx = ev.clientX - this.lastX;
    const dy = ev.clientY - this.lastY;

    this.lastX = ev.clientX;
    this.lastY = ev.clientY;

    this.yaw -= dx * this.lookSpeed;
    this.pitch -= dy * this.lookSpeed;
    this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);

    this._rebuildTargetFromAngles();
    this.pushToViewport();
  }

  _onDblClick(ev) {
    ev.preventDefault();
    this.resetView();
  }

  // ---------------------------------------------------------------------------
  // Per-frame update
  // ---------------------------------------------------------------------------

  update(dt) {
    if (!dt || dt <= 0) return;
    if (this.keys.size === 0) return;
    if (this.vuport?.followsCode?.()) this.syncFromViewport();

    const { fwd, right, upCam } = this._basisFromCurrentView();

    const speed =
      this.keys.has("ShiftLeft") || this.keys.has("ShiftRight")
        ? this.moveSpeed * this.boostFactor
        : this.moveSpeed;

    const step = speed * dt * (this.targetDistance / HOME_DISTANCE);

    const move = [0, 0, 0];

    // Forward / backward
    if (this.keys.has("KeyW")) addScaled(move, fwd, step);
    if (this.keys.has("KeyS")) addScaled(move, fwd, -step);

    // Strafe left / right
    //
    // Preserved from your existing behavior:
    // A moves +right, D moves -right.
    // If this feels reversed in practice, swap the signs.
    if (this.keys.has("KeyA")) addScaled(move, right, -step);
    if (this.keys.has("KeyD")) addScaled(move, right, step);

    // Local up / down
    if (this.keys.has("KeyQ")) addScaled(move, upCam, step);
    if (this.keys.has("KeyE")) addScaled(move, upCam, -step);

    this.eye = [
      this.eye[0] + move[0],
      this.eye[1] + move[1],
      this.eye[2] + move[2],
    ];

    this.target = [
      this.target[0] + move[0],
      this.target[1] + move[1],
      this.target[2] + move[2],
    ];

    this.pushToViewport();
  }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

function isTextEntry(ev) {
  // composedPath sees the real target inside a shadow root.
  const el = ev.composedPath?.()[0] ?? ev.target;
  return Boolean(el?.isContentEditable) || /^(INPUT|TEXTAREA|SELECT)$/.test(el?.tagName ?? "");
}

function copyVec3(v, fallback) {
  return isVec3(v) ? [Number(v[0]), Number(v[1]), Number(v[2])] : [...fallback];
}

function isVec3(v) {
  return (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((n) => Number.isFinite(Number(n)))
  );
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function length3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalize3(v) {
  const len = length3(v) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function addScaled(out, v, s) {
  out[0] += v[0] * s;
  out[1] += v[1] * s;
  out[2] += v[2] * s;
}