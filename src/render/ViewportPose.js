/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ViewportPose.js: a viewport's camera as expressions read it, ^cam.position.
//
// One row of four cells (POSE_VALUES), which fields and formations read like any
// other texture. Values computed on the GPU are copied from there to here, never
// by way of the CPU, where they arrive some frames later: what a field reads must
// not depend on how fast the computer is.

import { VALUES_OFFSET } from "./ViewportProgram.js";
import { POSE_VALUES, VIEWPORT_VALUES } from "./viewportValues.js";

const CELLS = VIEWPORT_VALUES.slice(0, POSE_VALUES.length);

export class ViewportPose {
   constructor(vuport) {
      this.vuport = vuport;
      this.dim = [CELLS.length, 1, 1];
      this._texture = null;
      this._view = null;
      this._written = null;   // the values written last; null if they were computed
   }

   // What the shaders' dependencies ask of a field.
   getMode() { return "FLOAT"; }
   _is3D() { return false; }
   getTextureView() {
      if (!this._view) this._allocate();
      return this._view;
   }

   _allocate() {
      this._texture = this.vuport.device.createTexture({
         label: `Viewport ${this.vuport.name} pose`,
         size: this.dim,
         format: "rgba32float",
         usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._view = this._texture.createView();
      this._write();
   }

   /** The camera as it is now, for what `encoder` runs next. */
   encode(encoder) {
      if (!this._texture) this._allocate();
      const { buffer, waiting } = this.vuport.encodeValues(encoder);
      if (buffer) {
         encoder.copyBufferToTexture({ buffer, offset: VALUES_OFFSET }, { texture: this._texture }, this.dim);
         this._written = null;
      } else if (!waiting) {
         this._write();
      }
   }

   _write() {
      const { spec, device } = this.vuport;
      const values = CELLS.flatMap(([, group, key]) => [...spec[group][key], 1]);
      if (this._written?.every((v, i) => v === values[i])) return;
      this._written = values;
      device.queue.writeTexture({ texture: this._texture }, new Float32Array(values), { bytesPerRow: 16 * CELLS.length }, this.dim);
   }

   destroy() {
      this._texture?.destroy();
      this._texture = this._view = null;
   }
}
