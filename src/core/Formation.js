/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Formation.js
import { SurfaceFormation } from "../render/SurfaceFormation.js";
import { InstanceFormation } from "../render/InstanceFormation.js"; // later
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

export class Formation {
   constructor(utomata, name, spec = {}) {
      this.utomata = utomata;
      this.name = name;

      

      const type = (spec.type || UTO_DEFAULTS.formation.type).toUpperCase();

      

      if (type === "INSTANCE") {
         
         this.impl = new InstanceFormation(utomata, name, spec);
      } else {
         this.impl = new SurfaceFormation(utomata, name, spec);
      }

      this.type = type; // high-level type flag for external code, if needed
   }

   update(spec = {}) {

      const nextType = (spec.type || spec.program?.type || this.type).toUpperCase();

      if (nextType !== this.type) {
         this.type = nextType;
         // Recreate impl of the correct kind, reusing spec
         if (nextType === "INSTANCE") {
            this.impl = new InstanceFormation(this.utomata, this.name, {
               ...spec,
               program: spec.program || this.impl.program,
               size: spec.size || this.impl.size,
            });
         } else {
            this.impl = new SurfaceFormation(this.utomata, this.name, {
               ...spec,
               program: spec.program || this.impl.program,
               size: spec.size || this.impl.size,
            });
         }
      } else {
         this.impl.update(spec);
      }
   }
   
   /** @param {string} [outputs] what the drawing writes, see viewportOutputs.js */
   ensurePipeline(device, presentationFormat, outputs) {
      return this.impl.ensurePipeline(device, presentationFormat, outputs);
   }

   /** The pipeline build in flight, or null. */
   get compilePromise() {
      return this.impl._stager._pipelinePromise;
   }

   getCameraBindGroup(cameraBuffer) {
      return this.impl.getCameraBindGroup(cameraBuffer);
   }

   encodeDraw(passEncoder, cameraBindGroup, timeSeconds, outputs) {
      return this.impl.encodeDraw(passEncoder, cameraBindGroup, timeSeconds, outputs);
   }

   destroy() {
      return this.impl.destroy();
   }

   markFieldTexturesDirty(fieldName) {
      this.impl.markFieldTexturesDirty(fieldName);
   }

   // Optional: convenience getters if you need them elsewhere
   get size() {
      return this.impl.size;
   }

   get program() {
      return this.impl.program;
   }

   get device() {
      return this.impl.device;
   }
}
