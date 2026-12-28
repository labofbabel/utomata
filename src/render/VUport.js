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

import { DebugOverlay } from "./DebugOverlay.js";
import { FormationLabelQuad } from "./FormationLabelQuad.js";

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
      grid: { enabled: true, plane: "xy", size: 2, step: 0.5, majorEvery: 4 },
      axes: { enabled: true },
    });

    // Single source of truth for camera + shading.
    this.spec = this._makeDefaultSpec();

    // Camera facade for compatibility with existing code/controllers.
    this.camera = this._makeCameraHandle();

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
        lightDir: normalize3(VP.lightDir),
        ambientColor: [...VP.ambientColor],
        diffuseColor: [...VP.diffuseColor],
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

  setCameraPose({ eye, target, up } = {}, { emit = true } = {}) {
    const cam = this.spec.camera;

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
    const sources = this.spec?.__sources?.camera;

    const eye = this._resolveDynamicVec3(sources?.eye, home.eye);
    const target = this._resolveDynamicVec3(sources?.target, home.target);
    const up = this._resolveDynamicVec3(sources?.up, home.up);
    const projection = this._resolveDynamicVec3(sources?.projection, home.projection);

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
    cam.projection[2] = clamp01(Number(value));
    this._normalizeProjectionMode();

    if (emit) {
      this.emitProjectionState();
    }
  }

  setClipPlanes(near, far, { emit = false } = {}) {
    const cam = this.spec.camera;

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

  setGridType(type, { emit = false } = {}) {

    const current = this.debugOverlay?.settings.grid || {};

    let plane = type;
    let majorEvery = current.majorEvery ?? 4;

    this.setDebugOverlay({
      grid: {
        ...current,
        enabled: true,
        plane,
        majorEvery,
      },
    });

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

    this._applyDynamicSources();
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

    // Keep facade coherent.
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
        size: 40 * 4,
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

    this._emit("viewport.position", [...cam.eye]);
    this._emit("viewport.target", [...cam.target]);

    this._emit("viewport.camera", {
      eye: [...cam.eye],
      target: [...cam.target],
      up: [...cam.up],
    });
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

      if (Array.isArray(patch.shading.lightDir)) {
        out.shading.lightDir = normalize3(patch.shading.lightDir);
      }

      if (Array.isArray(patch.shading.background)) {
        out.shading.background = [...patch.shading.background];
      }

      if (Array.isArray(patch.shading.diffuseColor)) {
        out.shading.diffuseColor = [...patch.shading.diffuseColor];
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

  _applyDynamicSources() {
    const sources = this.spec?.__sources;
    if (!sources) return;

    const cam = this.spec.camera;
    const sh = this.spec.shading;

    const eye = this._resolveDynamicVec3(sources.camera?.eye, cam.eye);
    const target = this._resolveDynamicVec3(sources.camera?.target, cam.target);
    const up = this._resolveDynamicVec3(sources.camera?.up, cam.up);
    const projection = this._resolveDynamicVec3(sources.camera?.projection, cam.projection);

    if (eye) cam.eye = eye;
    if (target) cam.target = target;
    if (up) cam.up = up;
    if (projection) cam.projection = projection;

    const background = this._resolveDynamicVec3(sources.shading?.background, sh.background);
    const lightDir = this._resolveDynamicVec3(sources.shading?.lightDir, sh.lightDir);
    const ambientColor = this._resolveDynamicVec3(sources.shading?.ambientColor, sh.ambientColor);
    const diffuseColor = this._resolveDynamicVec3(sources.shading?.diffuseColor, sh.diffuseColor);

    if (background) sh.background = background;
    if (lightDir) sh.lightDir = lightDir;
    if (ambientColor) sh.ambientColor = ambientColor;
    if (diffuseColor) sh.diffuseColor = diffuseColor;
  }

  _resolveDynamicVec3(source, currentFallback = [0, 0, 0]) {
    if (!source || !source.ast) return null;

    const fallback = Array.isArray(source.fallback)
      ? source.fallback
      : Array.isArray(currentFallback)
        ? currentFallback
        : [0, 0, 0];

    return this._evalViewportVec3(source.ast, fallback, 3);
  }

  // Resolve a `#A[x,y]` lookup node to its latest-available cell value via the
  // async field-sample cache. Coords must be literal numbers (CPU-side, not
  // WGSL expressions). Returns the cell vec (or null if unresolved / not yet
  // landed). Registers the cell with the cache on first access.
  _resolveViewportCellLookup(node) {
    if (!node || node.type !== "lookup" || !node.fieldName) return null;
    const lit = (n) => {
      if (!n || n.type !== "scalar") return null;
      const v = Number(n.value);
      return Number.isFinite(v) ? v : null;
    };
    const coords = Array.isArray(node.coords) ? node.coords : [];
    const x = lit(coords[0]);
    const y = lit(coords[1]);
    if (x === null || y === null) return null; // non-literal coords: unresolvable here
    const cell = this.utomata?.fieldSampleCache?.get(node.fieldName, x, y);
    return Array.isArray(cell) ? cell : null;
  }

  _evalViewportVec3(node, fallback = [0, 0, 0], dim = 3) {
    if (!node || typeof node.type !== "string") return fallback.slice(0, dim);

    if (node.type === "lookup") {
      const cell = this._resolveViewportCellLookup(node);
      if (!Array.isArray(cell)) return fallback.slice(0, dim);
      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "";
      const out = [];
      for (let i = 0; i < dim; i++) {
        const channel = swizzle[i] || swizzle[swizzle.length - 1] || ["x", "y", "z"][i] || "z";
        const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
        const n = Number(cell[index] ?? fallback[i] ?? 0);
        out.push(Number.isFinite(n) ? n : fallback[i] ?? 0);
      }
      return out;
    }

    if (node.type === "identifier" && typeof node.name === "string" && node.name.startsWith("$")) {
      const value = this.utomata?.getUniformVec3?.(node.name.slice(1));
      if (!Array.isArray(value)) return fallback.slice(0, dim);

      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "";
      const out = [];
      for (let i = 0; i < dim; i++) {
        const channel = swizzle[i] || swizzle[swizzle.length - 1] || ["x", "y", "z"][i] || "z";
        const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
        const n = Number(value[index] ?? fallback[i] ?? 0);
        out.push(Number.isFinite(n) ? n : fallback[i] ?? 0);
      }
      return out;
    }

    if (node.type !== "vector" || !Array.isArray(node.elements)) {
      return fallback.slice(0, dim);
    }

    const out = [];
    let last = fallback[0] ?? 0;

    for (let i = 0; i < dim; i++) {
      const el = node.elements[i];

      if (el && el.type === "vector") {
        const inner = this._evalViewportVec3(el, [last], 1);
        last = inner[0];
        out.push(last);
      } else if (el) {
        last = this._evalViewportScalar(el, last);
        out.push(last);
      } else {
        out.push(last);
      }
    }

    return out;
  }

  _evalViewportScalar(node, fallback = 0) {
    if (!node || typeof node.type !== "string") return fallback;

    if (node.type === "scalar") {
      const n = Number(node.value);
      return Number.isFinite(n) ? n : fallback;
    }

    if (node.type === "lookup") {
      const cell = this._resolveViewportCellLookup(node);
      if (!Array.isArray(cell)) return fallback;
      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "x";
      const channel = swizzle[0] || "x";
      const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
      const n = Number(cell[index] ?? fallback);
      return Number.isFinite(n) ? n : fallback;
    }

    if (node.type === "identifier" && typeof node.name === "string" && node.name.startsWith("$")) {
      const value = this.utomata?.getUniformVec3?.(node.name.slice(1));
      if (!Array.isArray(value)) return fallback;

      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "x";
      const channel = swizzle[0] || "x";
      const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
      const n = Number(value[index] ?? fallback);
      return Number.isFinite(n) ? n : fallback;
    }

    return fallback;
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

    if (Array.isArray(sh.lightDir)) {
      sh.lightDir = normalize3(sh.lightDir);
    } else {
      sh.lightDir = normalize3(VP.lightDir);
    }

    if (!Array.isArray(sh.background)) sh.background = [...VP.background];
    if (!Array.isArray(sh.ambientColor)) sh.ambientColor = [...VP.ambientColor];
    if (!Array.isArray(sh.diffuseColor)) sh.diffuseColor = [...VP.diffuseColor];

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

  /**
   * Pack the camera + shading uniform into a Float32Array matching the WGSL
   * `Camera` struct (40 floats). `sh.lightDir` is already normalised by the
   * spec normalisation pass, so no re-normalisation is needed here.
   *
   * Slots 36..39 were tail padding (the struct is 144 bytes in a 160-byte
   * allocation); near/far now occupy 36..37 so the formation shaders can
   * linearize depth into the alpha channel. Still 40 floats.
   */
  _packCameraUniform(sh, viewProj, viewDir, isPerspective, eye) {
    const tmp = new Float32Array(40);

    // 0..15: viewProj
    tmp.set(viewProj, 0);

    // 16..18: constant view direction (toward viewer, used under ortho)
    // 19: perspective flag (1 = perspective, 0 = orthographic)
    tmp.set([viewDir[0], viewDir[1], viewDir[2], isPerspective ? 1 : 0], 16);

    // 20..23: light direction
    tmp.set([sh.lightDir[0], sh.lightDir[1], sh.lightDir[2], 0], 20);

    // 24..27: scalar params (24 = doubleSided; 25..27 = eye xyz)
    tmp[24] = sh.doubleSided ? 1 : 0;
    tmp[25] = eye[0];
    tmp[26] = eye[1];
    tmp[27] = eye[2];

    // 28..31: ambient color (DSL: fill)
    tmp.set([...sh.ambientColor, 0], 28);

    // 32..35: diffuse color (DSL: light)
    tmp.set([...sh.diffuseColor, 0], 32);

    // 36..37: near / far, straight off the `proj` prop. Only the perspective
    // branch of uto_depth01 reads them; ortho already rasterizes linear depth.
    const projection = this.spec?.camera?.projection || VP.projection;
    tmp[36] = Number(projection[0]) || 0;
    tmp[37] = Number(projection[1]) || 0;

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

    if (!colorView || !width || !height) {
      console.warn(
        `VUport(${this.name}): _renderToView requires view + width + height.`
      );
      return;
    }

    const depthTexture = this._depthFor(encoder, width, height);

    this._applyDynamicSources();
    this._normalizeCamera();
    this._normalizeShading();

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

    const renderCameraBuffer = this._leaseCameraBuffer(encoder);

    const sh = this.spec?.shading || this._makeDefaultSpec().shading;

    const aspect = width / height;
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

    this.device.queue.writeBuffer(renderCameraBuffer, 0, tmp);

    // ---------------------------------------------------------------------------
    // Render pass
    // ---------------------------------------------------------------------------

    const depthView = depthTexture.createView();

    const bg = sh.background;
    const clear = options.clear ?? true;
    const attachmentFormat = options.colorFormat || this.presentationFormat;

    const pass = encoder.beginRenderPass({
      label: `Viewport ${this.name} render`,
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: bg[0], g: bg[1], b: bg[2], a: 1 },
          loadOp: clear ? "clear" : "load",
          storeOp: "store",
        },
      ],

      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    const formations = this.utomata.listFormations();

    for (const f of formations) {
      if (!f) continue;

      if (f.ensurePipeline(this.device, attachmentFormat) === false) {
        continue;
      }

      const camBG = f.getCameraBindGroup(renderCameraBuffer);

      f.encodeDraw(pass, camBG, timeSeconds);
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

    // ---------------------------------------------------------------------------
    // Debug overlay
    // ---------------------------------------------------------------------------
    
    // A guide for the default view only: a viewport the program defines shows
    // what it was given, nothing else.
    const includeDebugOverlay =
      this.internal &&
      this.utomata._overlayEnabled !== false &&
      (options.includeDebugOverlay ?? true);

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
   */
  render(encoder, timeSeconds, options = {}) {
    const { colorView, targetWidth, targetHeight } = options;

    if (!colorView || !targetWidth || !targetHeight) {
      console.warn(
        `VUport(${this.name}): render() requires colorView + targetWidth + targetHeight`
      );
      return;
    }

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
