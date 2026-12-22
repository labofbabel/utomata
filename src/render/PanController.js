/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// PanController.js
//
// Orthographic pan controller.
//
// Responsibilities:
// - Reads current camera pose from VUport when activated.
// - Forces orthographic projection through vuport.setProjection(0).
// - Maintains local pan state: eye, target, up.
// - Left drag translates eye and target together.
// - Wheel zooms by moving eye toward/away from target, preserving direction.
// - Reports pose through vuport.setCameraPose(...).
//
// It does NOT:
// - call vuport.update(...)
// - know about the bus
// - switch controller modes
// - own canonical camera state

export class PanController {
  constructor(vuport, domElement, opts = {}) {
    this.mode = "PAN";

    this.vuport = vuport;
    this.domElement = domElement;

    this.panSpeed = opts.panSpeed ?? 0.0012;
    this.zoomSpeed = opts.zoomSpeed ?? 0.001;

    this.minDistance = opts.minDistance ?? 0.05;
    this.maxDistance = opts.maxDistance ?? 100.0;

    this.eye = [0, 0, 2];
    this.target = [0, 0, 0];
    this.up = [0, 1, 0];

    this.isPanning = false;
    this.lastX = 0;
    this.lastY = 0;

    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onWheel = this._onWheel.bind(this);
    this._onDblClick = this._onDblClick.bind(this);

    this.syncFromViewport();

    // PAN means orthographic view.
    this.vuport?.setProjection?.(0);

    this.enable();
  }

  enable() {
    const el = this.domElement;
    if (!el) return;

    el.addEventListener("pointerdown", this._onPointerDown);
    el.addEventListener("wheel", this._onWheel, { passive: false });
    el.addEventListener("dblclick", this._onDblClick);

    window.addEventListener("pointermove", this._onPointerMove);
    window.addEventListener("pointerup", this._onPointerUp);
  }

  disable() {
    const el = this.domElement;
    if (!el) return;

    el.removeEventListener("pointerdown", this._onPointerDown);
    el.removeEventListener("wheel", this._onWheel);
    el.removeEventListener("dblclick", this._onDblClick);

    window.removeEventListener("pointermove", this._onPointerMove);
    window.removeEventListener("pointerup", this._onPointerUp);

    this.isPanning = false;
  }

  setViewport(vuport) {
    this.vuport = vuport;
    this.syncFromViewport();
    this.vuport?.setProjection?.(0);
  }

  syncFromViewport() {
    const pose = this.vuport?.getCameraPose?.();

    if (!pose) {
      this.eye = [0, 0, 1.2071];
      this.target = [0, 0, 0];
      this.up = [0, 1, 0];
      return;
    }

    this.eye = copyVec3(pose.eye, [0, 0, 1.2071]);
    this.target = copyVec3(pose.target, [0, 0, 0]);
    this.up = copyVec3(pose.up, [0, 1, 0]);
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
    this.vuport?.setProjection?.(0);
    this.syncFromViewport();
  }

  _basis() {
    const fwd = normalize3([
      this.target[0] - this.eye[0],
      this.target[1] - this.eye[1],
      this.target[2] - this.eye[2],
    ]);

    let right = cross(fwd, this.up);

    if (length3(right) < 1e-6) {
      right = [1, 0, 0];
    } else {
      right = normalize3(right);
    }

    const upCam = normalize3(cross(right, fwd));

    return { fwd, right, upCam };
  }

  _distance() {
    return Math.max(
      this.minDistance,
      Math.min(this.maxDistance, distance3(this.eye, this.target))
    );
  }

  _onPointerDown(ev) {
    if (ev.button !== 0) return;

    ev.preventDefault();

    this.isPanning = true;
    this.lastX = ev.clientX;
    this.lastY = ev.clientY;

    this.domElement?.setPointerCapture?.(ev.pointerId);

    this.syncFromViewport();
  }

  _onPointerMove(ev) {
    if (!this.isPanning) return;

    const dx = ev.clientX - this.lastX;
    const dy = ev.clientY - this.lastY;

    this.lastX = ev.clientX;
    this.lastY = ev.clientY;

    const { right, upCam } = this._basis();

    const scale = this.panSpeed * this._distance();

    // Dragging right should usually move the viewed world right,
    // so camera moves opposite screen delta.
    const move = [0, 0, 0];

    addScaled(move, right, -dx * scale);
    addScaled(move, upCam, dy * scale);

    this.eye = add3(this.eye, move);
    this.target = add3(this.target, move);

    this.pushToViewport();
  }

  _onPointerUp(ev) {
    if (!this.isPanning) return;

    this.isPanning = false;

    try {
      this.domElement?.releasePointerCapture?.(ev.pointerId);
    } catch (_) {}
  }

  _onWheel(ev) {
    ev.preventDefault();

    this.syncFromViewport();

    const { fwd } = this._basis();

    const currentDistance = this._distance();
    const factor = 1 + ev.deltaY * this.zoomSpeed;

    const nextDistance = clamp(
      currentDistance * factor,
      this.minDistance,
      this.maxDistance
    );

    // Move eye along view ray. Target stays fixed.
    this.eye = [
      this.target[0] - fwd[0] * nextDistance,
      this.target[1] - fwd[1] * nextDistance,
      this.target[2] - fwd[2] * nextDistance,
    ];

    this.pushToViewport();
  }

  _onDblClick(ev) {
    ev.preventDefault();
    this.resetView();
  }

  update(dt) {}
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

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

function distance3(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];

  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function add3(a, b) {
  return [
    a[0] + b[0],
    a[1] + b[1],
    a[2] + b[2],
  ];
}

function addScaled(out, v, s) {
  out[0] += v[0] * s;
  out[1] += v[1] * s;
  out[2] += v[2] * s;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}