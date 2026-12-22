/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// CameraController.js
//
// Modes:
//   "pan"   : pan + zoom
//   "orbit" : world-up orbit (yaw/pitch, no roll, no flipping)
//   "fly"   : WASD/QE fly with yaw/pitch mouse-look (no roll, Q/E = local up)
//
// Controls:
//
//   Common:
//     - Mouse wheel (orbit/pan): zoom
//     - Double-click: reset to home
//
//   mode === "pan":
//     - Left drag: pan
//
//   mode === "orbit":
//     - Left drag: orbit (yaw/pitch around target, world-up constrained)
//     - Shift + left drag: pan
//
//   mode === "fly":
//     - Left drag: mouse-look
//     - W/S: forward/back
//     - A/D: strafe left/right
//     - Q/E: move local up/down
//     - Shift: speed boost

export class CameraController {
  constructor(vuport, domElement, opts = {}) {
    this.vuport = vuport;
    this.domElement = domElement;

    // === Config ===================================================
    this.mode = opts.mode ?? "orbit";  // "orbit" | "pan" | "fly"

    // Orbit / pan
    this.rotateSpeed = opts.rotateSpeed ?? 0.005;   // radians per pixel
    this.panSpeed    = opts.panSpeed    ?? 0.0012;  // units per pixel * distance
    this.zoomSpeed   = opts.zoomSpeed   ?? 0.001;   // wheel factor

    this.minDistance = opts.minDistance ?? 0.2;
    this.maxDistance = opts.maxDistance ?? 100.0;

    // Fly
    this.flyMoveSpeed   = opts.flyMoveSpeed   ?? 1.0;   // units per second
    this.flyLookSpeed   = opts.flyLookSpeed   ?? 0.002; // radians per pixel
    this.flyBoostFactor = opts.flyBoostFactor ?? 2.0;   // Shift multiplier

    // === Shared camera state =====================================
    this.eye      = [0, 0, 5];
    this.target   = [0, 0, 0];
    this.distance = 5;

    // Orientation as yaw/pitch (no roll)
    this.yaw   = 0; // rotation around world-up
    this.pitch = 0; // vertical angle

    // === Input state ==============================================
    this._pointerState = null; // "panning" | "orbiting" | "looking" | null
    this._lastX = 0;
    this._lastY = 0;

    this._keys = new Set(); // for fly mode

    // === Init from viewport =======================================
    this._syncFromViewport();
    this._snapshotHome();

    // Bind handlers
    this._onKeyDown     = this._onKeyDown.bind(this);
    this._onKeyUp       = this._onKeyUp.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp   = this._onPointerUp.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onWheel       = this._onWheel.bind(this);
    this._onDblClick    = this._onDblClick.bind(this);

    this.enable();
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  enable() {
    window.addEventListener("keydown", this._onKeyDown);
    window.addEventListener("keyup", this._onKeyUp);
    window.addEventListener("pointerup", this._onPointerUp);
    window.addEventListener("pointermove", this._onPointerMove);

    if (this.domElement) {
      this.domElement.addEventListener("pointerdown", this._onPointerDown);
      this.domElement.addEventListener("wheel", this._onWheel, { passive: true });
      this.domElement.addEventListener("dblclick", this._onDblClick);
    }
  }

  disable() {
    window.removeEventListener("keydown", this._onKeyDown);
    window.removeEventListener("keyup", this._onKeyUp);
    window.removeEventListener("pointerup", this._onPointerUp);
    window.removeEventListener("pointermove", this._onPointerMove);

    if (this.domElement) {
      this.domElement.removeEventListener("pointerdown", this._onPointerDown);
      this.domElement.removeEventListener("wheel", this._onWheel);
      this.domElement.removeEventListener("dblclick", this._onDblClick);
    }
  }

  setViewport(vuport) {
    this.vuport = vuport;
    this._syncFromViewport();
    this._snapshotHome();
  }

  setMode(mode) {
    if (mode !== "orbit" && mode !== "pan" && mode !== "fly") {
      throw new Error(`CameraController: unknown mode "${mode}"`);
    }

    // sync from current camera so transition is smooth
    this._syncFromViewport();
    this.mode = mode;
    this._pointerState = null;
  }

  getMode() {
    return this.mode;
  }

  // Call once per frame with dt in seconds
  update(dt) {
    if (this.mode === "fly") {
      this._updateFly(dt);
    }
  }

  // ---------------------------------------------------------------------------
  // Viewport sync & home
  // ---------------------------------------------------------------------------

  _syncFromViewport() {
    if (!this.vuport) return;

    let cam = null;
    if (typeof this.vuport.getSpec === "function") {
      const spec = this.vuport.getSpec();
      cam = spec.camera || spec;
    } else if (this.vuport.camera) {
      cam = this.vuport.camera;
    }

    if (!cam || !cam.eye || !cam.target) {
      this.eye    = [0, 0, 5];
      this.target = [0, 0, 0];
    } else {
      this.eye    = [...cam.eye];
      this.target = [...cam.target];
    }

    const dx = this.target[0] - this.eye[0];
    const dy = this.target[1] - this.eye[1];
    const dz = this.target[2] - this.eye[2];

    this.distance = Math.hypot(dx, dy, dz) || 1.0;

    const forward = _normalize([dx, dy, dz]);
    // derive yaw/pitch from forward (no roll)
    this.pitch = Math.asin(forward[1]);          // [-pi/2, pi/2]
    this.yaw   = Math.atan2(forward[0], forward[2]);

    const maxPitch = Math.PI / 2 - 0.01;
    const minPitch = -maxPitch;
    if (this.pitch > maxPitch) this.pitch = maxPitch;
    if (this.pitch < minPitch) this.pitch = minPitch;

    this._applyToViewport(); // normalize camera shape
  }

  _snapshotHome() {
    this._home = {
      eye: [...this.eye],
      target: [...this.target],
      distance: this.distance,
      yaw: this.yaw,
      pitch: this.pitch,
    };
  }

  _resetToHome() {
    if (!this._home) {
      this._syncFromViewport();
      this._snapshotHome();
      return;
    }

    this.eye      = [...this._home.eye];
    this.target   = [...this._home.target];
    this.distance = this._home.distance;
    this.yaw      = this._home.yaw;
    this.pitch    = this._home.pitch;

    this._applyFromOrbitAngles(); // rebuild to be consistent
  }

  _applyToViewport() {
    this.vuport?.update?.({
      camera: {
        eye: [...this.eye],
        target: [...this.target],
      },
    });
  }

  // Given yaw/pitch/distance/target, rebuild eye (orbit & pan modes)
  _applyFromOrbitAngles() {
    const fwd = this._forwardFromAngles();

    this.eye = [
      this.target[0] - fwd[0] * this.distance,
      this.target[1] - fwd[1] * this.distance,
      this.target[2] - fwd[2] * this.distance,
    ];

    this._applyToViewport();
  }

  // Given yaw/pitch/distance/eye, rebuild target (fly mode)
  _applyFromFlyAngles() {
    const fwd = this._forwardFromAngles();

    this.target = [
      this.eye[0] + fwd[0] * this.distance,
      this.eye[1] + fwd[1] * this.distance,
      this.eye[2] + fwd[2] * this.distance,
    ];

    this._applyToViewport();
  }

  _forwardFromAngles() {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);

    // same convention as your OrbitController / FlyController
    return _normalize([
      sy * cp,
      sp,
      cy * cp,
    ]);
  }

  // ---------------------------------------------------------------------------
  // Input
  // ---------------------------------------------------------------------------

  _onKeyDown(ev) {
    this._keys.add(ev.code);
  }

  _onKeyUp(ev) {
    this._keys.delete(ev.code);
  }

  _onPointerDown(ev) {
    if (ev.button !== 0) return; // left only

    this._lastX = ev.clientX;
    this._lastY = ev.clientY;

    if (this.mode === "orbit") {
      this._pointerState = ev.shiftKey ? "panning" : "orbiting";
    } else if (this.mode === "pan") {
      this._pointerState = "panning";
    } else if (this.mode === "fly") {
      this._pointerState = "looking";
    }

    if (this._pointerState && this.domElement) {
      this.domElement.setPointerCapture(ev.pointerId);
    }
  }

  _onPointerUp(ev) {
    if (!this._pointerState) return;
    this._pointerState = null;
    try {
      this.domElement?.releasePointerCapture(ev.pointerId);
    } catch (_) {}
  }

  _onPointerMove(ev) {
    if (!this._pointerState) return;

    const dx = ev.clientX - this._lastX;
    const dy = ev.clientY - this._lastY;
    this._lastX = ev.clientX;
    this._lastY = ev.clientY;

    if (this._pointerState === "panning") {
      this._handlePan(dx, dy);
    } else if (this._pointerState === "orbiting") {
      this._handleOrbitRotate(dx, dy);
    } else if (this._pointerState === "looking") {
      this._handleFlyLook(dx, dy);
    }
  }

  _onWheel(ev) {
    if (this.mode !== "orbit" && this.mode !== "pan") return;

    const factor = 1 + ev.deltaY * this.zoomSpeed;
    if (factor <= 0) return;

    this.distance *= factor;
    this.distance = Math.max(this.minDistance, Math.min(this.maxDistance, this.distance));

    // Keep orbit geometry consistent
    this._applyFromOrbitAngles();
  }

  _onDblClick(ev) {
    this._resetToHome();
  }

  // ---------------------------------------------------------------------------
  // Orbit + Pan
  // ---------------------------------------------------------------------------

  _handlePan(dx, dy) {
    const fwd = this._forwardFromAngles();

    // world up
    let worldUp = [0, 1, 0];
    if (Math.abs(_dot(fwd, worldUp)) > 0.99) {
      worldUp = [0, 0, 1];
    }

    const right = _normalize(_cross(fwd, worldUp));
    const upCam = _normalize(_cross(right, fwd));

    const scale = this.panSpeed * this.distance;

    const moveRight = -dx * scale;
    const moveUp    =  dy * scale;

    this.target[0] += right[0] * moveRight + upCam[0] * moveUp;
    this.target[1] += right[1] * moveRight + upCam[1] * moveUp;
    this.target[2] += right[2] * moveRight + upCam[2] * moveUp;

    this._applyFromOrbitAngles();
  }

  _handleOrbitRotate(dx, dy) {
    // World-up yaw/pitch orbit (no roll, like p5 default orbit)
    this.yaw   -= dx * this.rotateSpeed;
    this.pitch -= dy * this.rotateSpeed;

    const maxPitch = Math.PI / 2 - 0.01;
    const minPitch = -maxPitch;
    if (this.pitch > maxPitch) this.pitch = maxPitch;
    if (this.pitch < minPitch) this.pitch = minPitch;

    this._applyFromOrbitAngles();
  }

  // ---------------------------------------------------------------------------
  // Fly (matches your original FlyController semantics)
  // ---------------------------------------------------------------------------

  _handleFlyLook(dx, dy) {
    if (this.mode !== "fly") return;

    // Same signs as your original FlyController
    this.yaw   -= dx * this.flyLookSpeed;
    this.pitch -= dy * this.flyLookSpeed;

    const maxPitch = Math.PI / 2 - 0.01;
    const minPitch = -maxPitch;
    if (this.pitch > maxPitch) this.pitch = maxPitch;
    if (this.pitch < minPitch) this.pitch = minPitch;

    this._applyFromFlyAngles();
  }

  _updateFly(dt) {
    if (this._keys.size === 0) return;

    const fwd = this._forwardFromAngles();

    // world up
    let worldUp = [0, 1, 0];
    if (Math.abs(_dot(fwd, worldUp)) > 0.99) {
      worldUp = [0, 0, 1];
    }

    // Same basis construction as your FlyController
    let right = _cross(fwd, worldUp);
    right = _normalize(right);

    let upCam = _cross(right, fwd);
    upCam = _normalize(upCam);

    const boost = (this._keys.has("ShiftLeft") || this._keys.has("ShiftRight"))
      ? this.flyBoostFactor
      : 1.0;

    const speed = this.flyMoveSpeed * boost;
    const step  = speed * dt;

    let move = [0, 0, 0];

    // Forward/back
    if (this._keys.has("KeyW")) {
      move[0] += fwd[0] * step;
      move[1] += fwd[1] * step;
      move[2] += fwd[2] * step;
    }
    if (this._keys.has("KeyS")) {
      move[0] -= fwd[0] * step;
      move[1] -= fwd[1] * step;
      move[2] -= fwd[2] * step;
    }

    // Strafe
    if (this._keys.has("KeyA")) {
      move[0] -= right[0] * step;
      move[1] -= right[1] * step;
      move[2] -= right[2] * step;
    }
    if (this._keys.has("KeyD")) {
      move[0] += right[0] * step;
      move[1] += right[1] * step;
      move[2] += right[2] * step;
    }

    // Local up/down (Q/E) – this is exactly the "relative" behavior you had
    if (this._keys.has("KeyQ")) {
      move[0] += upCam[0] * step;
      move[1] += upCam[1] * step;
      move[2] += upCam[2] * step;
    }
    if (this._keys.has("KeyE")) {
      move[0] -= upCam[0] * step;
      move[1] -= upCam[1] * step;
      move[2] -= upCam[2] * step;
    }

    this.eye = [
      this.eye[0] + move[0],
      this.eye[1] + move[1],
      this.eye[2] + move[2],
    ];

    // Keep target on the look ray at distance
    this._applyFromFlyAngles();
  }
}

// ---------------------------------------------------------------------------
// Vec helpers
// ---------------------------------------------------------------------------

function _dot(a, b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

function _cross(a, b) {
  return [
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0],
  ];
}

function _normalize(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0]/len, v[1]/len, v[2]/len];
}