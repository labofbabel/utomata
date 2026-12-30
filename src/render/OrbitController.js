/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// OrbitController.js
//
// Orbit-style camera controller.
//
// Responsibilities:
// - Reads current camera pose from VUport when activated.
// - Maintains local orbit state: yaw, pitch, distance, target.
// - Converts pointer/wheel input into a new eye/target pose.
// - Reports camera pose back through vuport.setCameraPose(...).
//
// It does NOT:
// - call vuport.update(...)
// - know about the bus
// - switch controller modes
// - own canonical camera state

import { zoomTo } from "./renderMath.js";

export class OrbitController {
   constructor(vuport, domElement, opts = {}) {
      this.mode = "ORBIT";

      this.vuport = vuport;
      this.domElement = domElement;

      this.rotateSpeed = opts.rotateSpeed ?? 0.005;
      this.zoomSpeed = opts.zoomSpeed ?? 0.001;
      this.panSpeed = opts.panSpeed ?? 0.0012;

      // Limits of the wheel; without them, the viewport's clip planes.
      this.minDistance = opts.minDistance;
      this.maxDistance = opts.maxDistance;

      this.minPitch = opts.minPitch ?? -Math.PI / 2 + 0.01;
      this.maxPitch = opts.maxPitch ?? Math.PI / 2 - 0.01;

      this.yaw = 0;
      this.pitch = 0;
      this.distance = 2;
      this.target = [0, 0, 0];
      this.eye = [0, 0, 0];
      this.up = [0, 1, 0];

      this.isRotating = false;
      this.isPanning = false;
      this.lastX = 0;
      this.lastY = 0;

      this._onPointerDown = this._onPointerDown.bind(this);
      this._onPointerMove = this._onPointerMove.bind(this);
      this._onPointerUp = this._onPointerUp.bind(this);
      this._onWheel = this._onWheel.bind(this);
      this._onDblClick = this._onDblClick.bind(this);

      // Initial sync from current viewport pose.
      // This is what makes transition from fly -> orbit seamless.
      this.syncFromViewport();

      this.enable();
   }

   // ---------------------------------------------------------------------------
   // Lifecycle
   // ---------------------------------------------------------------------------

   enable() {
      const el = this.domElement;
      if (!el) return;

      el.addEventListener("pointerdown", this._onPointerDown);
      el.addEventListener("wheel", this._onWheel, { passive: false });
      el.addEventListener("dblclick", this._onDblClick);

      window.addEventListener("pointerup", this._onPointerUp);
      window.addEventListener("pointermove", this._onPointerMove);
   }

   disable() {
      const el = this.domElement;
      if (!el) return;

      el.removeEventListener("pointerdown", this._onPointerDown);
      el.removeEventListener("wheel", this._onWheel);
      el.removeEventListener("dblclick", this._onDblClick);

      window.removeEventListener("pointerup", this._onPointerUp);
      window.removeEventListener("pointermove", this._onPointerMove);

      this.isRotating = false;
      this.isPanning = false;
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
         this.yaw = 0;
         this.pitch = 0;
         this.distance = 2;
         this.target = [0, 0, 0];
         this.up = [0, 1, 0];
         return;
      }

      const eye = copyVec3(pose.eye, [0, 0, 1.2071]);
      const target = copyVec3(pose.target, [0, 0, 0]);
      const up = copyVec3(pose.up, [0, 1, 0]);

      this.target = target;
      this.eye = eye;
      this.up = up;

      const dx = eye[0] - target[0];
      const dy = eye[1] - target[1];
      const dz = eye[2] - target[2];

      this.distance = Math.hypot(dx, dy, dz) || 1.0;

      this.yaw = Math.atan2(dx, dz);
      this.pitch = Math.asin(clamp(dy / this.distance, -1, 1));
      this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);
   }

   pushToViewport() {
      this.eye = this._computeEye();
      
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
   // Orbit math
   // ---------------------------------------------------------------------------

   _computeEye() {
      const t = this.target;

      const cosPitch = Math.cos(this.pitch);
      const sinPitch = Math.sin(this.pitch);
      const sinYaw = Math.sin(this.yaw);
      const cosYaw = Math.cos(this.yaw);

      return [
         t[0] + this.distance * sinYaw * cosPitch,
         t[1] + this.distance * sinPitch,
         t[2] + this.distance * cosYaw * cosPitch,
      ];
   }

   _basisFromOrbit() {
      const cosPitch = Math.cos(this.pitch);
      const sinPitch = Math.sin(this.pitch);
      const sinYaw = Math.sin(this.yaw);
      const cosYaw = Math.cos(this.yaw);

      // Direction from eye toward target.
      const fwd = normalize3([
         -sinYaw * cosPitch,
         -sinPitch,
         -cosYaw * cosPitch,
      ]);

      const worldUp = [0, 1, 0];

      // right = normalize(worldUp x fwd)
      let right = cross(worldUp, fwd);

      if (length3(right) < 1e-6) {
         right = [1, 0, 0];
      } else {
         right = normalize3(right);
      }

      const up = normalize3(cross(fwd, right));

      return { fwd, right, up };
   }

   _handlePan(dx, dy) {
      const { right, up } = this._basisFromOrbit();

      const scale = this.panSpeed * this.distance;

      const moveRight = dx * scale;
      const moveUp = dy * scale;

      this.target = [
         this.target[0] + right[0] * moveRight + up[0] * moveUp,
         this.target[1] + right[1] * moveRight + up[1] * moveUp,
         this.target[2] + right[2] * moveRight + up[2] * moveUp,
      ];

      this.pushToViewport();
   }

   // ---------------------------------------------------------------------------
   // Input handlers
   // ---------------------------------------------------------------------------

   _onPointerDown(ev) {
      if (ev.button !== 0) return;

      this.isRotating = !ev.shiftKey;
      this.isPanning = !!ev.shiftKey;

      this.lastX = ev.clientX;
      this.lastY = ev.clientY;

      this.domElement?.setPointerCapture?.(ev.pointerId);

      // Resync at gesture start in case UI fields or another controller changed pose.
      this.syncFromViewport();
   }

   _onPointerMove(ev) {
      if (!this.isRotating && !this.isPanning) return;

      const dx = ev.clientX - this.lastX;
      const dy = ev.clientY - this.lastY;

      this.lastX = ev.clientX;
      this.lastY = ev.clientY;

      if (this.isPanning) {
         this._handlePan(dx, dy);
         return;
      }

      this.yaw -= dx * this.rotateSpeed;
      this.pitch += dy * this.rotateSpeed;
      this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);

      this.pushToViewport();
   }

   _onPointerUp(ev) {
      if (!this.isRotating && !this.isPanning) return;

      this.isRotating = false;
      this.isPanning = false;

      try {
         this.domElement?.releasePointerCapture?.(ev.pointerId);
      } catch (_) { }
   }

   _onWheel(ev) {
      ev.preventDefault();

      // Resync in case external UI edited the camera since last gesture.
      this.syncFromViewport();

      const factor = 1 + ev.deltaY * this.zoomSpeed;

      this.distance = zoomTo(this.vuport, this.distance, this.distance * factor, {
         min: this.minDistance,
         max: this.maxDistance,
      });

      this.pushToViewport();
   }

   _onDblClick(ev) {
      ev.preventDefault();
      this.resetView();
   }

   // Orbit controller has no per-frame movement.
   update(dt) { }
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