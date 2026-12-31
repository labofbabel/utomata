/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// DataStream.js
// ---------------------------------------------------------------------------
// A single external input stream, surfaced to the sim as a read-only,
// externally-fed field: it owns one GPU texture that outside data is uploaded
// into, and which kernels/formations sample exactly like a field dependency
// (size-agnostic — the sampler normalizes UV across the stream's native dims).
//
// One DataStream instance == one named input (`<myImg>`). It is deliberately
// NOT a Field and NOT stored in the field map: streams are lib-level fed
// resources, distinct from user-declared, sim-computed fields. The orchestrator
// keeps them in their own `streams` map.
//
// Kinds:
//   IMAGE  — a still image (PNG, etc). setData(ImageBitmap|...) uploads once.   [implemented]
//   WEBCAM — a live video source. setSource(video) and the engine re-uploads    [implemented: Utomata.openWebcam /
//            each new frame from its own tick.                                  setStreamSource]
//   MIC    — a row of cells with what a microphone hears: Utomata.openMic.
//   OSC    — a row of numbers. setData(Float32Array) writes texels.             [provisional]
//
// The texture format/usage are chosen per kind. `version` bumps on every
// (re)allocation or upload so bind-group caches downstream can invalidate.
//   FIELD  — a saved field (FieldFile.js). setData(bytes | frame | lists) uploads it
//            as it was stored. It is read as that field is: its type, size and domains.
// ---------------------------------------------------------------------------

import { FIELD_TYPES, bytesOf, decodeFields, fromLists } from "./FieldFile.js";
import { sizeIs3D } from "./fieldDims.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

export const STREAM_KIND = Object.freeze({
   IMAGE: "image",
   WEBCAM: "webcam",
   MIC: "mic",
   OSC: "osc",
   FIELD: "field",
});

// External-image uploads (IMAGE/WEBCAM via copyExternalImageToTexture) require
// RENDER_ATTACHMENT; raw uploads (OSC via writeTexture) do not.
const IMAGE_USAGE = () =>
   GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
const RAW_USAGE = () =>
   GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING;

/** Kinds that hold numbers, not a picture. */
const isRaw = (kind) => kind === STREAM_KIND.OSC || kind === STREAM_KIND.MIC || kind === STREAM_KIND.FIELD;

/** A saved field: the bytes of a file, a frame of decodeFields(), or numbers from JSON. */
export const isSavedField = (source) =>
   Array.isArray(source) || typeof source === "number" || source instanceof ArrayBuffer || source instanceof Uint8Array || Boolean(source && FIELD_TYPES[source.type] && ArrayBuffer.isView(source.data));

export class DataStream {
   /**
    * @param {object} utomata  the orchestrator (for device/queue).
    * @param {string} name     stream name (the `<name>` authored in source).
    * @param {object} [opts]
    *   - kind:   STREAM_KIND.* (default IMAGE)
    *   - format: GPUTextureFormat (default rgba8unorm for image/webcam,
    *             rgba32float for osc)
    *   - size:   [w, h, d] initial allocation (default [1, 1, 1]); IMAGE
    *             reallocates to the uploaded image's size on setData.
    */
   constructor(utomata, name, opts = {}) {
      this.utomata = utomata;
      this.device = utomata?.device ?? null;
      this.queue = utomata?.queue || utomata?.device?.queue || null;

      this.name = name;
      this.kind = opts.kind || STREAM_KIND.IMAGE;
      this.format =
         opts.format ||
         (isRaw(this.kind) ? "rgba32float" : "rgba8unorm");

      const s = Array.isArray(opts.size) ? opts.size : [1, 1, 1];
      this.size = [Math.max(1, s[0] | 0), Math.max(1, s[1] | 0), Math.max(1, s[2] | 0)];

      this.texture = null;
      this.textureView = null;

      // The saved field it holds, without its texels (FIELD).
      this._saved = null;

      // Bumped on (re)allocation and on every successful upload. Downstream
      // bind-group caches key on it so a new frame / resize invalidates them.
      this.version = 0;

      // True once real data has landed. Until then the texture is the cleared
      // default (transparent/zero), so a field sampling it reads zeros rather
      // than garbage.
      this.ready = false;

      // Live source (setSource): a <video>, canvas or other image-like source,
      // or a microphone ({ read(): Float32Array }), that
      // the engine uploads once per frame from its own tick(). _media is a
      // MediaStream the ENGINE opened (openInput) — stopped on destroy; a
      // source the page passed in is never stopped here, it belongs to the page.
      this.source = null;
      this._media = null;
      this._sourceTime = -1;

      this._allocate(this.size);
   }

   // -------------------------------------------------------------------------
   // Live source (pumped by the engine each frame)
   // -------------------------------------------------------------------------

   /**
    * Bind a live image-like source, or null to detach. The orchestrator calls
    * pumpLive() at the start of every tick, so frames land in step with the
    * simulation with no loop of the caller's own. `media` is a MediaStream the
    * engine opened and therefore owns (stopped on detach/destroy).
    */
   setSource(source, media = null) {
      if (this._media && this._media !== media) {
         stopMedia(this._media);
         this.source?.close?.();
      }
      this.source = source || null;
      this._media = source ? media : null;
      this._sourceTime = -1;
   }

   /**
    * Upload the live source's current frame if it has a new one. A <video>
    * uploads only when a frame is decoded and its time moved; anything else
    * (canvas, OffscreenCanvas) uploads every call.
    */
   pumpLive() {
      const src = this.source;
      if (!src) return false;
      if (typeof src.read === "function") return this._uploadRaw(src.read());
      if (typeof src.readyState === "number") {
         if (src.readyState < 2) return false;            // HAVE_CURRENT_DATA
         if (src.currentTime === this._sourceTime) return false;
         this._sourceTime = src.currentTime;
      }
      return this._uploadExternalImage(src);
   }

   // -------------------------------------------------------------------------
   // Texture lifecycle
   // -------------------------------------------------------------------------

   _usage() {
      return isRaw(this.kind) ? RAW_USAGE() : IMAGE_USAGE();
   }

   _allocate(size) {
      if (!this.device) throw new Error(`DataStream(${this.name}): no device.`);
      const [w, h, d] = size;

      this._destroyTexture();

      this.texture = this.device.createTexture({
         label: `DataStream/${this.name}`,
         size: [w, h, Math.max(1, d)],
         dimension: d > 1 ? "3d" : "2d",
         format: this.format,
         usage: this._usage(),
      });
      this.textureView = this.texture.createView();
      this.size = [w, h, Math.max(1, d)];
      this.version++;
   }

   _destroyTexture() {
      this.texture?.destroy?.();
      this.texture = null;
      this.textureView = null;
   }

   /** Reallocate only if the requested size differs. */
   _ensureSize(w, h, d = 1) {
      if (w === this.size[0] && h === this.size[1] && d === this.size[2]) return;
      this._allocate([w, h, d]);
   }

   // -------------------------------------------------------------------------
   // Upload (kind-dispatched)
   // -------------------------------------------------------------------------

   /**
    * Feed data into the stream. The accepted `source` depends on `kind`:
    *   IMAGE/WEBCAM: an ImageBitmap / HTMLImageElement / HTMLVideoElement /
    *                 VideoFrame / OffscreenCanvas (any GPUImageCopyExternalImage
    *                 source). The texture resizes to the source.
    *   OSC:          a Float32Array of length width*4 (rgba per texel).
    * A saved field goes into a stream of any kind, which is FIELD from then on:
    * the bytes of a file (its first frame), one frame of decodeFields(), or the
    * `value` of a JSONL output (a number, a cell, lists of cells).
    * Throws if it is damaged, of another shape, or larger than the GPU allows.
    * Returns true on success.
    */
   setData(source, opts = {}) {
      if (isSavedField(source)) return this._uploadField(source);
      if (this.kind === STREAM_KIND.FIELD) {
         this.update({ kind: source instanceof Float32Array ? STREAM_KIND.OSC : STREAM_KIND.IMAGE });
      }
      switch (this.kind) {
         case STREAM_KIND.IMAGE:
         case STREAM_KIND.WEBCAM:
            return this._uploadExternalImage(source, opts);
         case STREAM_KIND.MIC:
         case STREAM_KIND.OSC:
            return this._uploadRaw(source, opts);
         default:
            console.warn(`[DataStream] ${this.name}: unknown kind "${this.kind}".`);
            return false;
      }
   }

   /**
    * Live-source convenience: re-upload the current frame of a video source.
    * Prefer setSource(): the engine then pumps it from its own tick. Identical
    * to setData for image-like sources.
    */
   pump(videoSource, opts = {}) {
      return this._uploadExternalImage(videoSource, opts);
   }

   // IMAGE / WEBCAM upload. Resizes the texture to the source, then copies.
   _uploadExternalImage(source, opts = {}) {
      if (!this.device || !this.queue || !source) return false;

      // Per-source-type dimensions. Use `||` (not `??`) so a falsy 0 falls
      // through: an HTMLVideoElement's `.width`/`.height` are the HTML attributes
      // (0 unless set) — the real frame size lives in videoWidth/videoHeight.
      // ImageBitmap/canvas use width/height; <img> uses naturalWidth; VideoFrame
      // uses displayWidth/codedWidth.
      const w = Math.max(1, (source.videoWidth || source.naturalWidth || source.width || source.displayWidth || source.codedWidth || this.size[0]) | 0);
      const h = Math.max(1, (source.videoHeight || source.naturalHeight || source.height || source.displayHeight || source.codedHeight || this.size[1]) | 0);
      this._ensureSize(w, h, 1);

      try {
         this.queue.copyExternalImageToTexture(
            { source, flipY: opts.flipY ?? true },
            { texture: this.texture },
            { width: w, height: h, depthOrArrayLayers: 1 }
         );
      } catch (err) {
         console.warn(`[DataStream] ${this.name}: image upload failed —`, err?.message || err);
         return false;
      }

      this.ready = true;
      this.version++;
      return true;
   }

   _uploadField(source) {
      if (!this.device || !this.queue) return false;
      const { data, ...saved } = bytesOf(source) ? decodeFields(source)[0]
         : Array.isArray(source) || typeof source === "number" ? fromLists(source) : source;
      const { type, width, height, depth } = saved;
      const { maxTextureDimension2D: flat, maxTextureDimension3D: deep } = this.device.limits ?? {};
      const most = depth > 1 ? deep : flat;
      if (Math.max(width, height, depth) > most) {
         throw new Error(`<${this.name}>: a field of (${width}, ${height}, ${depth}) is larger than this GPU allows (${most}).`);
      }

      const { format, cell } = FIELD_TYPES[type];
      this.setSource(null);
      this.kind = STREAM_KIND.FIELD;
      this._saved = saved;
      if (format !== this.format) {
         this.format = format;
         this._allocate([width, height, depth]);
      }
      this._ensureSize(width, height, depth);
      this.queue.writeTexture(
         { texture: this.texture },
         data,
         { bytesPerRow: width * cell, rowsPerImage: height },
         { width, height, depthOrArrayLayers: depth }
      );
      this.ready = true;
      this.version++;
      return true;
   }

   // MIC / OSC: `data` is a Float32Array with 4
   // floats per texel (rgba). Lays it out as a width×1 texture.
   _uploadRaw(data, opts = {}) {
      if (!this.device || !this.queue) return false;
      if (!(data instanceof Float32Array)) {
         console.warn(`[DataStream] ${this.name}: setData expects a Float32Array (rgba per texel).`);
         return false;
      }
      // One row of rgba texels, written straight to the stream's texture.
      const width = Math.max(1, (opts.width ?? (data.length / 4)) | 0);
      this._ensureSize(width, 1, 1);
      try {
         this.queue.writeTexture(
            { texture: this.texture },
            data,
            { bytesPerRow: width * 16, rowsPerImage: 1 },
            { width, height: 1, depthOrArrayLayers: 1 }
         );
      } catch (err) {
         console.warn(`[DataStream] ${this.name}: raw upload failed —`, err?.message || err);
         return false;
      }
      this.ready = true;
      this.version++;
      return true;
   }

   // -------------------------------------------------------------------------
   // Accessors (mirror the field/reader surface)
   // -------------------------------------------------------------------------

   /** Texture view for binding into a kernel/shader dependency slot. */
   getTextureView() {
      return this.textureView;
   }

   getTexture() {
      return this.texture;
   }

   // --- field-dependency shims -------------------------------------------------
  // These let field kernels and formations read a stream as they read a field:
  // a read-only f32 texture, sampled at whatever size it has.

  // Compile-time dependency metadata (read by FieldKernel when a `<name>` dep
   // resolves to this stream). A saved field has its own; the others are floats
   // with field defaults.
   getMode() { return this._saved?.type === "I32" ? "INT" : "FLOAT"; }
   getScale() { return this._saved?.scale ?? UTO_DEFAULTS.field.scale; }
   get stateDom() { return this._saved?.valueDomain; }
   get coordDom() { return this._saved?.coordDomain; }
   get bound() { return this._saved?.bound; }

   /** Whether its size is compiled into what reads it, as that of a field is. */
   hasFixedSize() { return this._saved !== null; }

   /** What readers compile in. When it changes, they compile again. */
   shape() {
      return JSON.stringify(this._saved && [this.dim, this.getMode(), this.getScale(), this.stateDom, this.coordDom, this.bound]);
   }

   getWidth() { return this.size[0]; }
   getHeight() { return this.size[1]; }
   get dim() { return [...this.size]; }

   /** Only a saved field can be. */
   _is3D() {
      return sizeIs3D(this.size);
   }

   /** Native source dimensions [w, h, d]. */
   getDims() {
      return [...this.size];
   }

   isReady() {
      return this.ready;
   }

   /** Reconfigure (kind/format/size). Reallocates if the texture shape changes. */
   update(opts = {}) {
      let realloc = false;
      if (this._saved && opts.kind && opts.kind !== STREAM_KIND.FIELD) {   // no longer that field
         this._saved = null;
         this.size = [1, 1, 1];
      }
      if (opts.kind && opts.kind !== this.kind) {
         this.kind = opts.kind;
         this.format = isRaw(this.kind) ? "rgba32float" : "rgba8unorm";
         realloc = true;
      }
      if (opts.format && opts.format !== this.format) { this.format = opts.format; realloc = true; }
      const s = Array.isArray(opts.size) ? opts.size : null;
      if (s && (s[0] !== this.size[0] || s[1] !== this.size[1] || (s[2] ?? 1) !== this.size[2])) {
         this.size = [Math.max(1, s[0] | 0), Math.max(1, s[1] | 0), Math.max(1, (s[2] ?? 1) | 0)];
         realloc = true;
      }
      if (realloc) {
         this.ready = false;
         this._allocate(this.size);
      }
      return this;
   }

   destroy() {
      this.setSource(null);
      this._destroyTexture();
      this.ready = false;
   }
}

function stopMedia(media) {
   try { media.getTracks().forEach((t) => t.stop()); } catch (_) { }
}
