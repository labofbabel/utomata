/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// VUtomata.js
//
// Orchestrates rendering for one or more VUport instances owned by Utomata.
// The canvas shows a single "domain" viewport (default: "default").
// That viewport is just one of the registered VUports; controllers operate
// on the viewport through a viewport-level API (getViewState/setViewState/etc.).

import { OrbitController } from "./OrbitController.js";
import { FlyController } from "./FlyController.js";
import { PanController } from "./PanController.js";

import { mat4LookAt } from "./renderMath.js";

import { AxesWidget } from "./AxesWidget.js";
import { DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";




export class VUtomata {
  constructor(utomata) {
    this.utomata = utomata;
    this.device = utomata.device;
    this.canvas = utomata.canvas || null;
    this.context = utomata.context || null;
    this.presentationFormat = utomata.presentationFormat || "bgra8unorm";

    this._animationFrameId = null;
    this._running = false;
    this._lastFpsFrameTimeMs = null;
    this._lastFpsEmitTimeMs = 0;
    this._fpsEmitIntervalMs = 250; // 4 Hz UI update

    // Controller bookkeeping
    this.controllerMode = "ORBIT";      // "ORBIT" | "FLY" | null
    this.activeController = null;    // OrbitController / FlyController
    this._lastTime = undefined;

    // When false, the active camera controller's pointer/keyboard input is
    // detached (the scene still renders, but the user can't drive the camera).
    // Persisted across controller swaps. Default on.
    this._controlsEnabled = true;

    // Default controller only if we actually have a canvas
    if (this.canvas) {
      this.setController(this.controllerMode);
    }

    // The corner gizmo, made when it is first asked for (setGizmo).
    this.axesWidget = null;

    // The viewport the camera controls move, when it is not the canvas's own.
    this.controlVP = null;
    this._controlSeen = "";

    this.setCanvasViewport(null);
  }


  // ---------------------------------------------------------------------------
  // Spec / settings API – always go through VUport.update
  // ---------------------------------------------------------------------------

  updateViewport(name, spec) {
    if (!spec) return;
    const vps = this._listViewports();
    const vp = vps.find(v => v.name === name);
    if (!vp || typeof vp.update !== "function") return;

    vp.update(spec);
  }

  _listViewports() {
    return this.utomata.listViewports ? this.utomata.listViewports() : [];
  }

  _getCanvasViewport() {
    const vps = this._listViewports();
    if (!vps.length) return null;

    if (this.canvasVP) {
      const cvp = vps.find(v => v.name === this.canvasVP);
      if (cvp) return cvp;
    }

    const main = vps.find(v => v.name === DEFAULT_VIEWPORT_NAME);
    return main || vps[0]; // fallback
  }

  getCanvasViewportName() {
    return this._getCanvasViewport()?.name ?? this.canvasVP ?? null;
  }



  /** The viewport the camera controls move: the canvas's, unless split from it. */
  _getControlViewport() {
    const split = this.controlVP && this._listViewports().find((v) => v.name === this.controlVP);
    return split || this._getCanvasViewport();
  }

  // ---------------------------------------------------------------------------
  // Controllers / canvas view
  // ---------------------------------------------------------------------------

  _attachControllerToVP() {
    if (!this.canvas || !this.controllerMode) return;

    const vp = this._getControlViewport();
    if (!vp) return;

    // Tell the viewport the current controller mode for UI/state display only.
    // This must not move the camera.
    vp.setCameraMode?.(this.controllerMode, { emit: true });

    // If we already have a controller of the same mode, just retarget it.
    if (
      this.activeController &&
      this.activeController.mode === this.controllerMode &&
      typeof this.activeController.setViewport === "function"
    ) {
      // A drag or a held key ends here: it was meant for the viewport before.
      if (this.activeController.vuport !== vp) this.activeController.disable?.();
      this.activeController.setViewport(vp);
      this._applyControlsEnabled();
      vp.emitCameraState?.();
      return;
    }

    // Otherwise dispose old controller.
    if (
      this.activeController &&
      typeof this.activeController.disable === "function"
    ) {
      this.activeController.disable();
    }

    this.activeController = null;

    if (this.controllerMode === "ORBIT") {
      vp.restoreProjection?.();
      this.activeController = new OrbitController(vp, this.canvas, {
        rotateSpeed: 0.005,
        zoomSpeed: 0.001,
      });
    } else if (this.controllerMode === "FLY") {
      vp.restoreProjection?.();
      this.activeController = new FlyController(vp, this.canvas, {
        moveSpeed: 2.0,
        lookSpeed: 0.006,
      });
    } else if (this.controllerMode === "PAN") {
      this.activeController = new PanController(vp, this.canvas, {
        panSpeed: 0.0012,
        zoomSpeed: 0.001,
      });
    }

    // Honor the persisted controls-enabled state on the fresh controller.
    this._applyControlsEnabled();

    // Sync UI labels after attaching.
    vp.emitCameraState?.();
  }

  /** Enable or disable the active controller's input listeners per the flag. */
  _applyControlsEnabled() {
    if (!this.activeController) return;
    if (this._controlsEnabled) this.activeController.enable?.();
    else this.activeController.disable?.();
  }

  /**
   * Toggle camera/viewport input (pointer + keyboard) on the active controller.
   * Rendering is unaffected. State persists across controller/viewport swaps.
   * Embedders who want their own controls can disable this and drive the camera
   * via setViewport()/the viewport API.
   * @param {boolean} enabled
   * @returns {boolean} the new state
   */
  setControlsEnabled(enabled) {
    this._controlsEnabled = !!enabled;
    this._applyControlsEnabled();
    return this._controlsEnabled;
  }

  /** Whether camera/viewport input is currently enabled. */
  getControlsEnabled() {
    return this._controlsEnabled;
  }

  setController(mode) {
    const next = normalizeControllerMode(mode);

    if (this.controllerMode === next) {
      const vp = this._getControlViewport();
      vp?.emitCameraState?.();
      return;
    }

    this.controllerMode = next;
    this._attachControllerToVP();
  }

  /**
   * Show a viewport on the canvas (null: the default one) and link the camera
   * controls to it.
   */
  setCanvasViewport(name, { previous = null, force = false } = {}) {
    const prev = previous ?? this.getCanvasViewportName();
    const requested = viewportName(name) || DEFAULT_VIEWPORT_NAME;
    const vps = this._listViewports();
    const exists = vps.some(v => v.name === requested);
    const fallback = vps.find(v => v.name === DEFAULT_VIEWPORT_NAME) || vps[0] || null;
    const next = exists ? requested : fallback?.name ?? requested;

    this.canvasVP = next;
    this.controlVP = null;
    this._attachControllerToVP();
    this._getControlViewport()?.emitCameraState?.();

    // Announce the change so panels / status displays can resync. Fires for
    // EVERY caller (project load, terminal command, programmatic), so the
    // active viewport is a single source of truth.
    if (force || next !== prev) {
      this.utomata?._emitRendererEvent?.("viewport.canvasChanged", {
        name: next,
        prev,
        requested,
      });
    }
    this._announceControl();
    return next;
  }

  /**
   * Let the camera controls move another viewport than the one on the canvas.
   * null, or the canvas's own name, links them again. The canvas is not touched.
   * An unknown name changes nothing.
   */
  setControlViewport(name) {
    const wanted = viewportName(name);
    if (wanted && !this._listViewports().some((v) => v.name === wanted)) {
      console.warn(`[Utomata] setControlViewport: no viewport '${wanted}'.`);
      return this.getControlViewport();
    }
    this.controlVP = wanted && wanted !== this.getCanvasViewportName() ? wanted : null;
    this._attachControllerToVP();
    this._announceControl();
    return this.getControlViewport();
  }

  getControlViewport() {
    return this._getControlViewport()?.name ?? null;
  }

  /** A viewport is gone: the controls go back to the canvas's if they were on it. */
  releaseControl(name) {
    if (this.controlVP === name) this.setControlViewport(null);
  }

  _announceControl() {
    const name = this.getControlViewport();
    const linked = this.controlVP === null;
    const seen = `${name}/${linked}`;
    if (seen === this._controlSeen) return;
    this._controlSeen = seen;
    this.utomata?._emitRendererEvent?.("viewport.controlChanged", { name, linked });
  }

  /** The axes in the corner of the canvas, turning with its camera. Off by default. */
  setGizmo(on) {
    if (on) {
      this.axesWidget ??= new AxesWidget({ device: this.device, colorFormat: this.presentationFormat });
    } else {
      this.axesWidget?.destroy();
      this.axesWidget = null;
    }
    return Boolean(this.axesWidget);
  }

  getGizmo() {
    return Boolean(this.axesWidget);
  }

  getCanvasViewport() {
    return this.getCanvasViewportName();
  }

  getActiveController() {
    return this.activeController;
  }

  resetCanvasView() {
    const vp = this._getControlViewport();

    vp?.resetCameraHome?.();

    // Active controller must resync its local yaw/pitch/distance/etc.
    this.activeController?.syncFromViewport?.();

    vp?.emitCameraState?.();
  }


  // ---------------------------------------------------------------------------
  // Render loop
  // ---------------------------------------------------------------------------

  start() {
    if (this._running) return;

    this._running = true;
    this._lastFpsFrameTimeMs = null;

    // The frame routine itself (encode due steps, render, submit) lives on the
    // orchestrator as tick(timeMs), so a host with clock: "manual" runs exactly
    // the same code from its own loop. This loop is just the auto clock.
    const frame = (timeMs) => {
      if (!this._running) return;
      this._emitFpsFromFrameTime(timeMs);
      this.utomata.tick(timeMs);
      if (this._running) this._animationFrameId = requestAnimationFrame(frame);
    };

    this._animationFrameId = requestAnimationFrame(frame);
  }

  stop() {
    this._running = false;

    if (this._animationFrameId !== null) {
      cancelAnimationFrame(this._animationFrameId);
      this._animationFrameId = null;
    }

    this._lastFpsFrameTimeMs = null;
  }

  kill() {
    this.stop();
  }

  /** Stop the loop and release input listeners and GPU objects this renderer owns. */
  destroy() {
    this.stop();
    try { this.activeController?.disable?.(); } catch { }
    this.activeController = null;
    try { this.axesWidget?.destroy?.(); } catch { }
    this.axesWidget = null;
  }




  _emitFpsFromFrameTime(timeMs) {
    if (this._lastFpsFrameTimeMs === null) {
      this._lastFpsFrameTimeMs = timeMs;
      return;
    }

    const dt = (timeMs - this._lastFpsFrameTimeMs) / 1000;
    this._lastFpsFrameTimeMs = timeMs;

    if (dt <= 0) return;

    // Throttle UI/event emission.
    if (timeMs - this._lastFpsEmitTimeMs < this._fpsEmitIntervalMs) {
      return;
    }

    this._lastFpsEmitTimeMs = timeMs;

    const fps = 1 / dt;
    const rounded = Math.round(fps * 100) / 100;

    this.utomata?._emitFrameEvent?.("frame.fps", rounded, {
      source: "VUtomata",
    });
  }

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------

  _computeDelta(timeSeconds) {
    if (this._lastTime === undefined) {
      this._lastTime = timeSeconds;
      return 0;
    }
    const dt = timeSeconds - this._lastTime;
    this._lastTime = timeSeconds;
    return dt;
  }


  render(encoder, timeSeconds) {
    const device = this.device;
    const context = this.context;
    const canvas = this.canvas;
    if (!device || !context || !canvas) return;

    const currentTexture = context.getCurrentTexture();
    const colorView = currentTexture.createView();

    const w = canvas.width || 1;
    const h = canvas.height || 1;

    // Update controller once per frame
    const dt = this._computeDelta(timeSeconds);
    if (this.activeController && typeof this.activeController.update === "function") {
      this.activeController.update(dt);
    }

    if (this.utomata.renderEnabled) {
      const vp = this._getCanvasViewport();
      if (!vp) return;

      vp.render(encoder, timeSeconds, {
        colorView,
        targetWidth: w,
        targetHeight: h,
        clear: true
      });

      // --- axes widget (top-right) ---
      // Build a rotation-only view matrix (world->view rotation)
      // We can reuse your camera info from vp.spec.camera.
      const cam = vp?.spec?.camera;
      if (cam && this.axesWidget) {
        const viewRot = _makeViewRotMat4(cam.eye, cam.target, cam.up); // Float32Array(16)

        this.axesWidget.render(encoder, {
          label: `Viewport ${vp.name} axes`,
          colorView,
          canvasW: w,
          canvasH: h,
          viewRot4x4: viewRot,
        });
      }

    }

  }
}


function _makeViewRotMat4(eye, target, up) {
  // Full view matrix; shader multiplies vec4(axis, 0) so translation is ignored anyway.
  return mat4LookAt(eye, target, up);
}

/** A viewport's name as code writes it (^cam) or without the ^; "" for none. */
function viewportName(name) {
  return String(name ?? "").replace(/^\^/, "");
}

function normalizeControllerMode(mode) {
  const m = String(mode || "ORBIT").toUpperCase();

  if (m === "FLY") return "FLY";
  if (m === "PAN") return "PAN";
  return "ORBIT";
}
