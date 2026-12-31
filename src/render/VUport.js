/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import {
  normalize3,
  mat4Mul,
  mat4LookAt,
  mat4Perspective,
  mat4Ortho,
} from "./renderMath.js";

import { DebugOverlay, isGridType } from "./DebugOverlay.js";
import { FormationLabelQuad } from "./FormationLabelQuad.js";

import { ViewportProgram } from "./ViewportProgram.js";
import { ViewportPose } from "./ViewportPose.js";
import { COLOR, hasOutput, perOutput } from "./viewportOutputs.js";
import { LIGHTS, VIEWPORT_VALUES, plainValue } from "./viewportValues.js";
import { CAMERA_VEC4S, LIGHTS_AT, seedHalves } from "../wgsl/cameraWGSL.js";

import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";
import { DEFAULT_VIEWPORT_NAME } from "../lang/UtoLexicon.js";
import { enumConstants } from "../lang/lexiconQueries.js";

// Viewport defaults + projection enum sourced from the single lexicon/defaults
// surface. `diffuse`/`ambient` are intentionally absent from VP (being retired)
// and remain hardcoded below.
const VP = UTO_DEFAULTS.viewport;
const PROJECTION = enumConstants("projection");

// Target sizes a viewport keeps a depth buffer for.
const MAX_DEPTH_SIZES = 4;

// The properties a camera controller moves.
const POSE = ["position", "target", "up"];

export class VUport {
  constructor(utomata, name = DEFAULT_VIEWPORT_NAME, spec = {}) {
    this.name = name;
    // Internal/system viewports (the default viewport) are always present but
    // never shown in user-facing lists and not user-deletable. See UtoLexicon.
    this.internal = name === DEFAULT_VIEWPORT_NAME;
    this.utomata = utomata;
    this.device = utomata.device;
    this.presentationFormat = utomata.presentationFormat || "bgra8unorm";

    // Depth buffers, one per target size: a viewport can draw the canvas and
    // several fields in the same frame.
    this.depthFormat = "depth24plus";
    this._depthTextures = new Map();   // "WxH" -> texture, least recently used first

    // Debug overlay.
    this.debugOverlay = new DebugOverlay({ device: this.device });

    // Camera uniform buffers: free list + every buffer ever made (for destroy).
    this._cameraFree = [];
    this._cameraAll = [];

    // Formation name labels; off by default (setFormationLabelsEnabled).
    this.showFormationLabels = false;
    this.formationLabelQuad = null;
    this._formationLabelQuadFailed = false;

    this.setDebugOverlay({
      enabled: true,
      grid: { plane: this._defaultGrid(), size: 2, step: 0.5, majorEvery: 4 },
    });

    // Single source of truth for camera + shading.
    this.spec = this._makeDefaultSpec();

    // Camera facade for compatibility with existing code/controllers.
    this.camera = this._makeCameraHandle();

    // Expressions, computed on the GPU at each render.
    this.program = new ViewportProgram(this, (values) => this._receiveValues(values));
    this.pose = new ViewportPose(this);
    this._overrides = new Set();    // properties set by hand since the last reset
    this._lastValues = new Map();   // property → the last value its expression had

    // Apply external spec.
    this.update(spec, { emit: false });

    // Home snapshot after defaults + initial spec patch.
    this._cameraHome = this._snapshotCamera();

    // Initial UI sync if listeners are already present.
    this.emitCameraState();
  }

  // ===========================================================================
  // Defaults
  // ===========================================================================

  _makeDefaultSpec() {
    return {
      name: this.name,

      camera: {
        eye: [...VP.position],
        target: [...VP.target],
        up: [...VP.up],

        // [near, far, projection]
        //
        // projection = 0.0  -> true orthographic
        // projection = 0.5  -> baseFovY
        // projection = 1.0  -> very wide rectilinear perspective, near 180°
        projection: [...VP.projection],

        projectionMode: VP.projectionMode,
        baseFovY: VP.baseFovY,

        // Informational only. VUport does not switch controller modes.
        mode: "ORBIT",
      },

      shading: {
        background: [...VP.background],
        ambientColor: [...VP.ambientColor],
        ...Object.fromEntries(LIGHTS.flatMap(({ direction, color }) => [
          [direction, normalize3(VP[direction])], [color, [...VP[color]]],
        ])),
        doubleSided: VP.doubleSided,
      },
    };
  }

  // ===========================================================================
  // Public camera API
  // ===========================================================================

  getCameraPose() {
    const cam = this.spec.camera;

    return {
      eye: [...cam.eye],
      target: [...cam.target],
      up: [...cam.up],
    };
  }

  /** Move the camera by hand. The code's position, look and up wait until a reset. */
  setCameraPose({ eye, target, up } = {}, { emit = true } = {}) {
    const cam = this.spec.camera;
    for (const prop of POSE) this._overrides.add(prop);

    if (isVec3(eye)) {
      cam.eye = toVec3(eye);
    }

    if (isVec3(target)) {
      cam.target = toVec3(target);
    }

    if (isVec3(up)) {
      cam.up = toVec3(up);
    }

    this._normalizeCamera();

    if (emit) {
      this.emitCameraState();
    }
  }

  setPosition(eye, opts = {}) {
    this.setCameraPose({ eye }, opts);
  }

  setTarget(target, opts = {}) {
    this.setCameraPose({ target }, opts);
  }

  resetCameraHome({ emit = true } = {}) {
    const home = this.resolveDeclarativeCameraHome();
    if (!home) return;

    this.setCameraPose(
      {
        eye: home.eye,
        target: home.target,
        up: home.up,
      },
      { emit: false }
    );

    this.setProjection(home.projection[2], { emit: false });
    this.setClipPlanes(home.projection[0], home.projection[1], {
      emit: false,
    });

    this.spec.camera.baseFovY = home.baseFovY;
    this.spec.camera.projectionMode = home.projectionMode;
    this._overrides.clear();

    if (emit) {
      this.emitCameraState();
    }
  }

  snapshotCameraHome() {
    this._cameraHome = this._snapshotCamera();
  }

  resolveDeclarativeCameraHome() {
    if (!this._cameraHome) return null;

    const home = structuredClone(this._cameraHome);
    const sources = this.spec?.__sources;

    // What the code gives now: a uniform's value, or an expression's last one.
    const live = (prop) => sources?.uniforms?.[prop]
      ? plainValue(sources.uniforms[prop], (name) => this.utomata?.getUniformVec3?.(name) ?? null)
      : sources?.expressions?.asts[prop] ? this._lastValues.get(prop) : null;
    const eye = live("position");
    const target = live("target");
    const up = live("up");
    const projection = live("projection");

    if (eye) home.eye = toVec3(eye);
    if (target) home.target = toVec3(target);
    if (up) home.up = normalize3(toVec3(up));
    if (projection) home.projection = normalizeProjection(projection);
    home.projectionMode =
      home.projection[2] <= 0.000001 ? PROJECTION.ORTHO : PROJECTION.PERSPECTIVE;

    this._cameraHome = home;
    return home;
  }

  getProjection() {
    const cam = this.spec.camera;

    return {
      near: cam.projection[0],
      far: cam.projection[1],
      value: cam.projection[2],
      mode: cam.projectionMode,
      baseFovY: cam.baseFovY,
      effectiveFovY: this._effectiveFovY(),
    };
  }

  setProjection(value, { emit = false } = {}) {
    const cam = this.spec.camera;
    this._overrides.add("projection");
    cam.projection[2] = clamp01(Number(value));
    this._normalizeProjectionMode();

    if (emit) {
      this.emitProjectionState();
    }
  }

  /** Undo setProjection(0): back to what the code computes, else to the middle. */
  restoreProjection() {
    const { uniforms, expressions } = this.spec.__sources ?? {};
    if (uniforms?.projection || expressions?.asts.projection) this._overrides.delete("projection");
    else this.setProjection(0.5);
  }

  setClipPlanes(near, far, { emit = false } = {}) {
    const cam = this.spec.camera;
    this._overrides.add("projection");

    if (Number.isFinite(Number(near))) {
      cam.projection[0] = Number(near);
    }

    if (Number.isFinite(Number(far))) {
      cam.projection[1] = Number(far);
    }

    if (cam.projection[0] <= 0) {
      cam.projection[0] = 0.001;
    }

    if (cam.projection[1] <= cam.projection[0]) {
      cam.projection[1] = cam.projection[0] + 1;
    }

    if (emit) {
      this.emitProjectionState();
    }
  }

  /**
   * Informational mode label only.
   * Controller selection belongs to VUtomata.
   * This must not mutate camera pose.
   */
  setCameraMode(mode, { emit = false } = {}) {
    this.spec.camera.mode = normalizeMode(mode);

    if (emit) {
      this.emitCameraMode();
    }
  }

  getCameraMode() {
    return normalizeMode(this.spec.camera.mode);
  }

  // Compatibility alias if older code calls vp.setMode(...).
  setMode(mode, opts = {}) {
    this.setCameraMode(mode, opts);
  }

  // ===========================================================================
  // Debug overlay / grid
  // ===========================================================================

  setDebugOverlay(opts) {
    
    if (!this.debugOverlay) return;
    this.debugOverlay.set(opts);
  }

  /** The default viewport starts with a grid, those of the program without. */
  _defaultGrid() {
    return this.internal ? "xy" : "none";
  }

  /** "none", "xy", "xz", "yz" or several, as in "xy+xz". null: the viewport's default. */
  setGridType(type, { emit = false } = {}) {
    const plane = String(type ?? this._defaultGrid()).toLowerCase();
    if (!isGridType(plane)) {
      console.warn(`[Utomata] ^${this.name}: no grid '${type}'. Use none, xy, xz, yz or several, as in xy+xz.`);
      return;
    }
    this.setDebugOverlay({ grid: { plane } });

    if (emit) this.emitGridState(this.getGridType());
  }

  getGridType() {

    const grid = this.debugOverlay?.settings.grid;

    if (!grid || !grid.enabled) return "none";
    return grid.plane;
  }

  setFormationLabelsEnabled(enabled, { emit = false } = {}) {
    this.showFormationLabels = !!enabled;
    if (emit) this.emitFormationLabelsState();
  }

  getFormationLabelsEnabled() {
    return !!this.showFormationLabels;
  }

  // ===========================================================================
  // Spec update API
  // ===========================================================================

  /**
   * Declarative/spec patch route.
   *
   * Controllers should not use this for live camera motion.
   * Controllers should use setCameraPose(...).
   */
  update(newSpec = {}, { emit = false, resetHome = false } = {}) {
    this.spec = this._mergeSpec(this.spec, newSpec);

    if (newSpec?.__sources) {
      this._overrides.clear();
      this._lastValues.clear();
      this.program.setProgram(newSpec.__sources.expressions ?? null);
    } else {
      for (const [prop, group, key] of VIEWPORT_VALUES) {
        if (newSpec?.[group]?.[key] ?? newSpec?.[key]) this._overrides.add(prop);
      }
    }
    const overrides = new Set(this._overrides);

    this._applyUniformSources();
    this._normalizeCamera();
    this._normalizeShading();

    if (this.spec.debug) {
      const d = this.spec.debug;

      this.debugOverlay?.set({
        enabled: !!d.enabled,
        grid: d.grid,
        axes: d.axes,
      });
    }

    if (resetHome) {
      this.snapshotCameraHome();
    }

    // Keep facade coherent. Its setters count as moves by hand; this is not one.
    const cam = this.spec.camera;
    const sh = this.spec.shading;

    this.camera.set({
      eye: cam.eye,
      target: cam.target,
      up: cam.up,

      near: cam.projection[0],
      far: cam.projection[1],
      projection: cam.projection[2],
      projectionMode: cam.projectionMode,
      fovY: cam.baseFovY,

      background: sh.background,
      lightDir: sh.lightDir,
      ambientColor: sh.ambientColor,
      diffuseColor: sh.diffuseColor,
      doubleSided: sh.doubleSided,
    });
    this._overrides = overrides;

    if (emit) {
      this.emitCameraState();
    }
  }

  getSpec() {
    return structuredClone(this.spec);
  }

  _leaseCameraBuffer(encoder) {
    let buf = this._cameraFree.pop();
    if (!buf) {
      buf = this.device.createBuffer({
        label: `VUport ${this.name} camera`,
        size: CAMERA_VEC4S * 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._cameraAll.push(buf);
    }
    const lease = this.utomata?._leaseUntilSubmitted;
    if (typeof lease === "function") {
      lease.call(this.utomata, encoder, () => { if (this._cameraAll.includes(buf)) this._cameraFree.push(buf); });
    } else {
      this._cameraFree.push(buf);   // no lease tracking: behave as a single shared buffer
    }
    return buf;
  }

  destroy() {
    this.program.destroy();
    this.pose.destroy();
    for (const buf of this._cameraAll ?? []) { try { buf.destroy(); } catch { } }
    this._cameraAll = [];
    this._cameraFree = [];

    for (const tex of this._depthTextures.values()) { try { tex.destroy(); } catch { } }
    this._depthTextures.clear();

    try {
      this.formationLabelQuad?.destroy?.();
    } catch { }
    this.formationLabelQuad = null;
    this._formationLabelQuadFailed = false;

    this.camera = null;
    this.spec = null;
    this._cameraHome = null;

    try { this.debugOverlay?.destroy?.(); } catch { }
    this.debugOverlay = null;
    this.utomata = null;
    this.device = null;
  }

  // ===========================================================================
  // Events for UI
  // ===========================================================================

  emitCameraState() {
    this.emitCameraPose();
    this.emitCameraMode();
    this.emitProjectionState();
  }

  emitCameraPose() {
    const cam = this.spec.camera;
    this._emittedPose = [...cam.eye, ...cam.target, ...cam.up];

    this._emit("viewport.position", [...cam.eye]);
    this._emit("viewport.target", [...cam.target]);

    this._emit("viewport.camera", {
      eye: [...cam.eye],
      target: [...cam.target],
      up: [...cam.up],
    });
  }

  /** Emit the pose if the code moved the camera since the last time. */
  _emitMoveByCode() {
    if (!this.followsCode()) return;
    const { eye, target, up } = this.spec.camera;
    const last = this._emittedPose;
    // `up` is made unit length more than once, which can change its last digit.
    const moved = [...eye, ...target, ...up].some((v, i) => Math.abs(v - last[i]) > 1e-6 * Math.max(1, Math.abs(v)));
    if (moved) this.emitCameraPose();
  }

  emitCameraMode() {
    this._emit("viewport.mode", this.getCameraMode());
  }

  emitProjectionState() {
    const p = this.getProjection();

    this._emit("viewport.projection", p.value);
    this._emit("viewport.projectionMode", p.mode);
  }

  emitGridState(gridType = this.getGridType()) {
    this._emit("viewport.gridType", gridType);
  }

  emitFormationLabelsState(enabled = this.getFormationLabelsEnabled()) {
    this._emit("viewport.formationLabels", !!enabled);
  }

  _emit(eventName, payload) {
    this.utomata?._emitRendererEvent?.(eventName, payload, {
      source: "VUport",
      viewport: this.name,
    });
  }

  // ===========================================================================
  // Spec merging / normalization
  // ===========================================================================

  _mergeSpec(base, patch) {
    const out = structuredClone(base);

    if (!patch || typeof patch !== "object") {
      return out;
    }

    // Camera block.
    if (patch.camera) {
      Object.assign(out.camera, patch.camera);

      if (Array.isArray(patch.camera.eye)) {
        out.camera.eye = [...patch.camera.eye];
      }

      if (Array.isArray(patch.camera.target)) {
        out.camera.target = [...patch.camera.target];
      }

      if (Array.isArray(patch.camera.up)) {
        out.camera.up = [...patch.camera.up];
      }

      if (Array.isArray(patch.camera.projection)) {
        out.camera.projection = [...patch.camera.projection];
      }

      if (patch.camera.baseFovY != null) {
        out.camera.baseFovY = Number(patch.camera.baseFovY);
      }

      if (patch.camera.mode != null) {
        out.camera.mode = normalizeMode(patch.camera.mode);
      }
    }

    // Shading block.
    if (patch.shading) {
      Object.assign(out.shading, patch.shading);

      for (const { direction, color } of LIGHTS) {
        if (Array.isArray(patch.shading[direction])) out.shading[direction] = normalize3(patch.shading[direction]);
        if (Array.isArray(patch.shading[color])) out.shading[color] = [...patch.shading[color]];
      }

      if (Array.isArray(patch.shading.background)) {
        out.shading.background = [...patch.shading.background];
      }

      if (Array.isArray(patch.shading.ambientColor)) {
        out.shading.ambientColor = [...patch.shading.ambientColor];
      }
    }

    // Debug block.
    if (patch.debug) {
      out.debug = structuredClone(patch.debug);
    }

    if (patch.__sources) {
      out.__sources = structuredClone(patch.__sources);
    }

    // Flat shorthand.
    if (patch.mode != null) out.camera.mode = normalizeMode(patch.mode);
    if (Array.isArray(patch.eye)) out.camera.eye = [...patch.eye];
    if (Array.isArray(patch.target)) out.camera.target = [...patch.target];
    if (Array.isArray(patch.up)) out.camera.up = [...patch.up];
    if (Array.isArray(patch.projection)) out.camera.projection = [...patch.projection];

    if (Array.isArray(patch.background)) out.shading.background = [...patch.background];
    if (Array.isArray(patch.diffuseColor)) out.shading.diffuseColor = [...patch.diffuseColor];
    if (Array.isArray(patch.ambientColor)) out.shading.ambientColor = [...patch.ambientColor];

    if (patch.doubleSided != null) out.shading.doubleSided = !!patch.doubleSided;

    if (Array.isArray(patch.diffuseDir)) {
      out.shading.lightDir = normalize3(patch.diffuseDir);
    }

    return out;
  }

  /** Values with a uniform in them, as the uniform is now. */
  _applyUniformSources() {
    const uniforms = this.spec.__sources?.uniforms;
    if (!uniforms) return;
    const getUniform = (name) => this.utomata?.getUniformVec3?.(name) ?? null;
    for (const [prop, group, key] of VIEWPORT_VALUES) {
      if (!uniforms[prop] || this._overrides.has(prop)) continue;
      const value = plainValue(uniforms[prop], getUniform);
      if (value) this.spec[group][key] = value;
    }
  }

  /**
   * Bring every value up to date. Those of expressions are computed into
   * `buffer`, which is null if there are none; `waiting` if they cannot run yet.
   */
  encodeValues(encoder, aspect = 1) {
    this._applyUniformSources();
    this._normalizeCamera();
    this._normalizeShading();
    const isLive = (prop) => !this._overrides.has(prop);
    const buffer = this.program.encode(encoder, { spec: this.spec, aspect, isLive });
    const { asts } = this.program.program ?? {};
    return { buffer, waiting: !buffer && Object.keys(asts ?? {}).some(isLive) };
  }

  /** Values that ViewportProgram computed, for controllers and readouts. */
  _receiveValues(values) {
    for (const [prop, group, key] of VIEWPORT_VALUES) {
      const value = values.get(prop);
      if (!value) continue;
      this._lastValues.set(prop, value);
      if (!this._overrides.has(prop)) this.spec[group][key] = [...value];
    }
    this._emitMoveByCode();
  }

  /** True while the code moves the camera, and not a person: a controller may hold an older pose. */
  followsCode() {
    const { uniforms, expressions } = this.spec.__sources ?? {};
    return POSE.some((p) => (uniforms?.[p] || expressions?.asts[p]) && !this._overrides.has(p));
  }

  _normalizeCamera() {
    const cam = this.spec.camera;

    if (!isVec3(cam.eye)) cam.eye = [...VP.position];
    else cam.eye = toVec3(cam.eye);

    if (!isVec3(cam.target)) cam.target = [...VP.target];
    else cam.target = toVec3(cam.target);

    if (!isVec3(cam.up)) cam.up = [...VP.up];
    else cam.up = normalize3(toVec3(cam.up));

    if (!Array.isArray(cam.projection)) {
      cam.projection = [...VP.projection];
    }

    let near = Number(cam.projection[0]);
    let far = Number(cam.projection[1]);
    let projection = Number(cam.projection[2]);

    if (!Number.isFinite(near) || near <= 0) near = VP.projection[0];
    if (!Number.isFinite(far) || far <= near) far = near + 1;
    if (!Number.isFinite(projection)) projection = VP.projection[2];

    cam.projection = [near, far, clamp01(projection)];

    if (!Number.isFinite(Number(cam.baseFovY))) {
      cam.baseFovY = VP.baseFovY;
    } else {
      cam.baseFovY = Number(cam.baseFovY);
    }

    cam.mode = normalizeMode(cam.mode);

    this._normalizeProjectionMode();
  }

  _normalizeProjectionMode() {
    const cam = this.spec.camera;
    const t = cam.projection?.[2] ?? 0.5;

    cam.projectionMode = t <= 0.000001 ? PROJECTION.ORTHO : PROJECTION.PERSPECTIVE;
  }

  _normalizeShading() {
    const sh = this.spec.shading;

    for (const { direction, color } of LIGHTS) {
      sh[direction] = normalize3(Array.isArray(sh[direction]) ? sh[direction] : VP[direction]);
      if (!Array.isArray(sh[color])) sh[color] = [...VP[color]];
    }

    if (!Array.isArray(sh.background)) sh.background = [...VP.background];
    if (!Array.isArray(sh.ambientColor)) sh.ambientColor = [...VP.ambientColor];

    sh.doubleSided = sh.doubleSided !== false;
  }

  _snapshotCamera() {
    const cam = this.spec.camera;

    return {
      eye: [...cam.eye],
      target: [...cam.target],
      up: [...cam.up],
      projection: [...cam.projection],
      projectionMode: cam.projectionMode,
      baseFovY: cam.baseFovY,
      mode: cam.mode,
    };
  }

  // ===========================================================================
  // Depth + camera uniforms
  // ===========================================================================

  _depthFor(encoder, width, height) {
    const key = `${width}x${height}`;
    let tex = this._depthTextures.get(key);
    if (tex) {
      this._depthTextures.delete(key);
    } else {
      tex = this.device.createTexture({
        label: `VUport ${this.name} depth`,
        size: [width, height, 1],
        format: this.depthFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    this._depthTextures.set(key, tex);

    if (this._depthTextures.size > MAX_DEPTH_SIZES) {
      const [oldKey, old] = this._depthTextures.entries().next().value;
      this._depthTextures.delete(oldKey);
      // The open encoder may still use it.
      this.utomata?._leaseUntilSubmitted?.(encoder, () => old.destroy());
    }
    return tex;
  }

  /** The camera and shading as the Camera struct of cameraWGSL.js. Directions are already unit length. */
  _packCameraUniform(sh, viewProj, viewDir, isPerspective, eye) {
    const tmp = new Float32Array(CAMERA_VEC4S * 4);
    const projection = this.spec?.camera?.projection || VP.projection;

    tmp.set(viewProj, 0);
    // viewDir points toward the viewer, for orthographic; perspective flag.
    tmp.set([viewDir[0], viewDir[1], viewDir[2], isPerspective ? 1 : 0], 16);
    tmp.set([sh.doubleSided ? 1 : 0, eye[0], eye[1], eye[2]], 20);
    tmp.set(sh.ambientColor, 24);
    tmp.set([Number(projection[0]) || 0, Number(projection[1]) || 0, ...seedHalves(this.utomata._seed ?? 0)], 28);
    LIGHTS.forEach(({ direction, color }, i) => {
      tmp.set(sh[direction], (LIGHTS_AT + 2 * i) * 4);
      tmp.set(sh[color], (LIGHTS_AT + 2 * i + 1) * 4);
    });

    return tmp;
  }

  // ===========================================================================
  // Camera facade
  // ===========================================================================

  _makeCameraHandle() {
    const vp = this;

    return {
      get eye() {
        return vp.spec.camera.eye;
      },

      set eye(v) {
        vp.setPosition(v);
      },

      get target() {
        return vp.spec.camera.target;
      },

      set target(v) {
        vp.setTarget(v);
      },

      get up() {
        return vp.spec.camera.up;
      },

      set up(v) {
        vp.setCameraPose({ up: v });
      },

      get projectionMode() {
        return vp.spec.camera.projectionMode;
      },

      set projectionMode(m) {
        vp.spec.camera.projectionMode = m;
        vp.emitProjectionState();
      },

      get near() {
        return vp.spec.camera.projection[0];
      },

      get far() {
        return vp.spec.camera.projection[1];
      },

      get projection() {
        return vp.spec.camera.projection[2];
      },

      set(params = {}) {
        const pose = {};

        if (isVec3(params.eye)) pose.eye = params.eye;
        if (isVec3(params.target)) pose.target = params.target;
        if (isVec3(params.up)) pose.up = params.up;

        if (pose.eye || pose.target || pose.up) {
          vp.setCameraPose(pose, { emit: false });
        }

        if (params.projection !== undefined) {
          vp.setProjection(params.projection, { emit: false });
        }

        if (params.near !== undefined || params.far !== undefined) {
          vp.setClipPlanes(
            params.near ?? vp.spec.camera.projection[0],
            params.far ?? vp.spec.camera.projection[1],
            { emit: false }
          );
        }

        if (params.fovY !== undefined) {
          vp.spec.camera.baseFovY = Number(params.fovY);
        }

        if (params.projectionMode) {
          vp.spec.camera.projectionMode = params.projectionMode;
        }
      },

      resetHome() {
        vp.resetCameraHome();
      },

      getViewProj(aspect) {
        return vp._computeViewProj(aspect);
      },
    };
  }

  // ===========================================================================
  // View/projection math
  // ===========================================================================

  _computeViewMatrix() {
    const cam = this.spec.camera;
    return mat4LookAt(cam.eye, cam.target, cam.up);
  }

  _computeProjMatrix(aspect) {
    const cam = this.spec.camera;
    const [near, far, projection] = cam.projection;

    const mode =
      projection <= 0.000001 || cam.projectionMode === PROJECTION.ORTHO
        ? PROJECTION.ORTHO
        : PROJECTION.PERSPECTIVE;

    if (mode === PROJECTION.ORTHO) {
      const halfHeight = this._orthoHalfHeight();
      const halfWidth = halfHeight * aspect;

      return mat4Ortho(
        -halfWidth,
        halfWidth,
        -halfHeight,
        halfHeight,
        near,
        far
      );
    }

    const fovY = this._effectiveFovY();
    return mat4Perspective(fovY, aspect, near, far);
  }

  _computeViewProj(aspect) {
    const view = this._computeViewMatrix();
    const proj = this._computeProjMatrix(aspect);
    return mat4Mul(proj, view);
  }

  _effectiveFovY() {
    const cam = this.spec.camera;
    const t = clamp01(cam.projection[2] ?? 0.5);

    // t = 0 is handled as true orthographic.
    // t > 0 remains rectilinear perspective.
    //
    // 0.0+ -> narrow perspective
    // 0.5  -> baseFovY
    // 1.0  -> near-180° rectilinear wide angle
    const minFov = (5 * Math.PI) / 180;
    const baseFov = cam.baseFovY ?? VP.baseFovY;
    const maxFov = (179 * Math.PI) / 180;

    if (t <= 0.5) {
      const a = smoothstep(t / 0.5);
      return lerp(minFov, baseFov, a);
    }

    const a = smoothstep((t - 0.5) / 0.5);
    return lerp(baseFov, maxFov, a);
  }

  _orthoHalfHeight() {
    const cam = this.spec.camera;
    const dist = distance3(cam.eye, cam.target);

    const baseFov = cam.baseFovY ?? VP.baseFovY;

    // This makes orthographic framing approximately match the perspective view
    // at the current camera distance and base FOV.
    return Math.max(0.001, Math.tan(baseFov * 0.5) * Math.max(0.001, dist));
  }

  // ===========================================================================
  // Render core
  // ===========================================================================

  _renderToView(encoder, timeSeconds, colorView, width, height, options = {}) {

    if (!this.device) return;
    // No renderEnabled gate here. That switch controls drawing the CANVAS
    // (checked in UtomataOrchestrator.tick). A viewport rendered INTO A FIELD
    // is a simulation input and must render regardless — otherwise turning
    // the display off (or running canvas-less) silently blanks those fields.

    const outputs = options.outputs ?? COLOR;
    const views = { [COLOR]: colorView, depth: options.depthView, normal: options.normalView };

    if (!width || !height || outputs.split("+").some((o) => !views[o])) {
      console.warn(
        `VUport(${this.name}): _renderToView requires a view for each output + width + height.`
      );
      return;
    }

    const depthTexture = this._depthFor(encoder, width, height);
    const aspect = options.aspect ?? width / height;

    const { buffer: computed } = this.encodeValues(encoder, aspect);
    this._emitMoveByCode();

    // ---------------------------------------------------------------------------
    // Camera uniform buffer — pooled, leased to this encoder.
    //
    // queue.writeBuffer lands on the queue BEFORE the commands of an encoder
    // that has not been submitted yet. So two renders recorded into the same
    // encoder must not share a camera buffer (the second write would win for
    // both). Each render therefore takes a buffer from this viewport's pool,
    // leased to `encoder`; the orchestrator hands it back the moment that
    // encoder is submitted, after which rewriting it is safe (queue order).
    // Steady state: one or two buffers per viewport, reused every frame, so
    // the formations' camera bind-group caches hit instead of rebuilding.
    // ---------------------------------------------------------------------------

    const formations = this.utomata.listFormations();
    this.utomata.encodeViewportPoses?.(encoder, formations.map((f) => f?.program?.fieldDeps ?? []));

    const renderCameraBuffer = computed ?? this._leaseCameraBuffer(encoder);

    const sh = this.spec?.shading || this._makeDefaultSpec().shading;

    const viewProj = this.camera.getViewProj(aspect);
    const eye = this.camera.eye;
    const target = this.spec.camera.target;

    // Constant view direction (toward viewer). Used to orient double-sided
    // normals. Per-fragment (eye - worldPos) is only correct under perspective;
    // a constant direction is correct under orthographic too (parallel rays).
    const viewDir = normalize3([
      eye[0] - target[0],
      eye[1] - target[1],
      eye[2] - target[2],
    ]);

    // Effective projection mode, matching _computeProjMatrix. Under perspective
    // the shader orients double-sided normals with the per-fragment view ray;
    // under orthographic it falls back to the constant viewDir above.
    const proj = this.spec.camera.projection[2];
    const isPerspective =
      proj > 0.000001 &&
      this.spec.camera.projectionMode !== PROJECTION.ORTHO;

    const tmp = this._packCameraUniform(
      sh,
      viewProj,
      viewDir,
      isPerspective,
      eye
    );

    if (!computed) this.device.queue.writeBuffer(renderCameraBuffer, 0, tmp);

    // ---------------------------------------------------------------------------
    // Render pass
    // ---------------------------------------------------------------------------

    const depthView = depthTexture.createView();

    const bg = sh.background;
    const clear = options.clear ?? true;
    const attachmentFormat = options.colorFormat || this.presentationFormat;

    const empty = {
      [COLOR]: { r: bg[0], g: bg[1], b: bg[2], a: 1 },
      depth: { r: this.spec.camera.projection[1], g: 0, b: 0, a: 0 },
      normal: { r: 0, g: 0, b: 0, a: 0 },
    };

    let pass = encoder.beginRenderPass({
      label: `Viewport ${this.name} render`,
      colorAttachments: perOutput(outputs, (output) => ({
        view: views[output],
        clearValue: empty[output],
        loadOp: clear ? "clear" : "load",
        storeOp: "store",
      })),

      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    const asts = computed && this.spec.__sources.expressions.asts;
    if (clear && asts && (asts.background || (asts.projection && hasOutput(outputs, "depth")))) {
      this.program.drawBackground(pass, computed, { colorFormat: attachmentFormat, depthFormat: this.depthFormat, outputs });
    }

    for (const f of formations) {
      if (!f) continue;

      if (f.ensurePipeline(this.device, attachmentFormat, outputs) === false) {
        continue;
      }

      const camBG = f.getCameraBindGroup(renderCameraBuffer);

      f.encodeDraw(pass, camBG, timeSeconds, outputs);
    }

    // ---------------------------------------------------------------------------
    // Debug overlay
    // ---------------------------------------------------------------------------
    
    // Fields that read this viewport never get the guides in their picture.
    const includeDebugOverlay =
      this.getGridType() !== "none" &&
      this.utomata._overlayEnabled !== false &&
      (options.includeDebugOverlay ?? true);

    // Labels and guides are on the picture, not in the scene: they leave depth
    // and normals alone.
    if (outputs !== COLOR && (this.showFormationLabels || includeDebugOverlay)) {
      pass.end();
      if (!colorView) return;
      pass = encoder.beginRenderPass({
        label: `Viewport ${this.name} labels and guides`,
        colorAttachments: [{ view: colorView, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: { view: depthView, depthLoadOp: "load", depthStoreOp: "store" },
      });
    }

    if (this.showFormationLabels) {
      this._encodeFormationLabelQuads(pass, {
        formations,
        viewProj,
        eye,
        background: bg,
        colorFormat: attachmentFormat,
      });
    }

    const dbg = this.debugOverlay;

    if (includeDebugOverlay && dbg && dbg.enabled) {
      dbg.ensurePipeline({
        colorFormat: attachmentFormat,
        depthFormat: this.depthFormat,
      });

      dbg.encode(pass, viewProj, width, height);
    }

    pass.end();
  }

  _encodeFormationLabelQuads(pass, { formations, viewProj, eye, background, colorFormat }) {
    if (this._formationLabelQuadFailed) return;
    if (!Array.isArray(formations) || formations.length === 0) return;

    try {
      if (!this.formationLabelQuad) {
        this.formationLabelQuad = new FormationLabelQuad({
          device: this.device,
        });
      }

      this.formationLabelQuad.ensurePipeline({
        colorFormat,
        depthFormat: this.depthFormat,
      });

      this.formationLabelQuad.seed = this.utomata._seed ?? 0;

      let labelIndex = 0;
      for (const formation of formations) {
        if (!formation) continue;
        try {
          this.formationLabelQuad.encode(pass, {
            viewProj,
            eye,
            background,
            formation,
            index: labelIndex,
          });
        } catch (err) {
          console.warn?.(
            `VUport: skipped the formation label for ${formation.name || "unnamed"}.`,
            err
          );
        }
        labelIndex++;
      }
    } catch (err) {
      this._formationLabelQuadFailed = true;
      console.warn?.("VUport: formation labels disabled after a render error.", err);
    }
  }

  /**
   * Public render API: caller MUST supply colorView + targetWidth + targetHeight.
   * `outputs` (viewportOutputs.js) asks for depth and normals as well, or
   * instead: give a depthView and normalView for those, and no colorView
   * unless it is among them.
   */
  render(encoder, timeSeconds, options = {}) {
    const { colorView, targetWidth, targetHeight } = options;

    this._renderToView(
      encoder,
      timeSeconds,
      colorView,
      targetWidth,
      targetHeight,
      options
    );
  }
}

// ===========================================================================
// Helpers
// ===========================================================================

function isVec3(v) {
  return (
    Array.isArray(v) &&
    v.length >= 1 &&
    v.length <= 3 &&
    v.every((n) => Number.isFinite(Number(n)))
  );
}

function toVec3(v) {
  const x = Number(v[0]);
  const y = Number(v[1] ?? x);
  const z = Number(v[2] ?? v[1] ?? x);
  return [x, y, z];
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function normalizeProjection(projection) {
  const src = Array.isArray(projection) ? projection : VP.projection;
  let near = Number(src[0]);
  let far = Number(src[1]);
  let value = Number(src[2]);

  if (!Number.isFinite(near) || near <= 0) near = VP.projection[0];
  if (!Number.isFinite(far) || far <= near) far = near + 1;
  if (!Number.isFinite(value)) value = VP.projection[2];

  return [near, far, clamp01(value)];
}

function normalizeMode(mode) {
  const m = String(mode || "ORBIT").toUpperCase();

  if (m === "FLY") return "FLY";
  if (m === "PAN") return "PAN";
  return "ORBIT";
}



function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(t) {
  t = clamp01(t);
  return t * t * (3 - 2 * t);
}

function distance3(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];

  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}
