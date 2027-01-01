/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import {
   getFunctionTable,
   getPreamble
} from "./WGSLRegistry.js";

import { enumConstants } from "../lang/lexiconQueries.js";
import { floatWGSL } from "../lang/lift.js";


// Enum value sets are sourced from the canonical lexicon. (stateDom and
// coordDom share the same value set, so FIELD_DOMAIN draws from stateDom.)
const FIELD_MODE = enumConstants("arith");
const FIELD_DOMAIN = enumConstants("stateDom");
const FIELD_BOUND = enumConstants("bound");
const FIELD_SAMPLE = enumConstants("sample");

/**
 * Places for `$` uniforms in the buffer that all shaders share. A program uses up to
 * 32: the rest is for blocks that still run an earlier version, with names of their own.
 */
export const UTO_PARAMETER_SLOTS = 128;

class BaseFieldProfile {
   /**
    * BaseFieldProfile carries the executing field's mode and policy.
    *
    * Properties:
    *   mode      FLOAT | INT                 -- value representation
    *   stateDom  UNIT | SIGNED | REAL        -- how stored values are interpreted
    *   coordDom  UNIT | SIGNED               -- how absolute coords map to texture address
    *   bound     WRAP | CLAMP                -- boundary policy for addressing
    *   sample    SRC | DST                   -- coordinate frame for lookups
    *   scale     fixed-point Q scale (int mode); harmless for float
    *
    * Backward-compatibility (transitional):
    *   The legacy `domain` arg, when passed alone, populates both
    *   stateDom and coordDom. New callers should pass stateDom/coordDom
    *   explicitly. `this.domain` is preserved as an alias of stateDom
    *   for any external code still reading it.
    */
   constructor({
      mode,
      domain,
      stateDom,
      coordDom,
      bound,
      sample,
      scale,
      is3D,
   }) {
      if (mode !== FIELD_MODE.FLOAT && mode !== FIELD_MODE.INT) {
         throw new Error(`[BaseFieldProfile] Invalid mode "${mode}".`);
      }

      // Resolve stateDom/coordDom, falling back to legacy `domain`.
      const resolvedStateDom = stateDom ?? domain;
      const resolvedCoordDom = coordDom ?? domain;

      if (
         resolvedStateDom !== FIELD_DOMAIN.UNIT &&
         resolvedStateDom !== FIELD_DOMAIN.SIGNED &&
         resolvedStateDom !== FIELD_DOMAIN.REAL
      ) {
         throw new Error(
            `[BaseFieldProfile] Invalid stateDom "${resolvedStateDom}".`
         );
      }

      // coordDom currently supports UNIT and SIGNED; REAL is reserved.
      if (
         resolvedCoordDom !== FIELD_DOMAIN.UNIT &&
         resolvedCoordDom !== FIELD_DOMAIN.SIGNED &&
         resolvedCoordDom !== FIELD_DOMAIN.REAL
      ) {
         throw new Error(
            `[BaseFieldProfile] Invalid coordDom "${resolvedCoordDom}".`
         );
      }

      const resolvedBound = bound ?? FIELD_BOUND.WRAP;
      if (resolvedBound !== FIELD_BOUND.WRAP && resolvedBound !== FIELD_BOUND.CLAMP && resolvedBound !== FIELD_BOUND.ZERO) {
         throw new Error(`[BaseFieldProfile] Invalid bound "${resolvedBound}".`);
      }

      const resolvedSample = sample ?? FIELD_SAMPLE.SOURCE;
      if (resolvedSample !== FIELD_SAMPLE.SOURCE && resolvedSample !== FIELD_SAMPLE.DEST) {
         throw new Error(`[BaseFieldProfile] Invalid sample "${resolvedSample}".`);
      }

      if (!Number.isFinite(Number(scale))) {
         throw new Error(`[BaseFieldProfile] Invalid scale "${scale}".`);
      }

      this.mode = mode;
      this.stateDom = resolvedStateDom;
      this.coordDom = resolvedCoordDom;
      this.bound = resolvedBound;
      this.sample = resolvedSample;
      this.scale = Number(scale);

      // When the executing field is a
      // volume, cell coords gain a real z lane and the kernel scaffold goes
      // texture_3d. 2D emission must remain byte-identical when false.
      this.is3D = Boolean(is3D);

      // Legacy alias. Reads of `this.domain` continue to work and
      // return the state domain (the historical meaning was closer to
      // value interpretation than coord interpretation).
      this.domain = resolvedStateDom;
   }

   get isFloat() {
      return this.mode === FIELD_MODE.FLOAT;
   }

   get isInt() {
      return this.mode === FIELD_MODE.INT;
   }

   // State-domain accessors (value interpretation).

   get isUnitStateDom() {
      return this.stateDom === FIELD_DOMAIN.UNIT;
   }

   get isSignedStateDom() {
      return this.stateDom === FIELD_DOMAIN.SIGNED;
   }

   get isRealStateDom() {
      return this.stateDom === FIELD_DOMAIN.REAL;
   }

   // Coord-domain accessors (coordinate interpretation).

   get isUnitCoordDom() {
      return this.coordDom === FIELD_DOMAIN.UNIT;
   }

   get isSignedCoordDom() {
      return this.coordDom === FIELD_DOMAIN.SIGNED;
   }

   // Legacy aliases (read state-domain). External code that asks "is this
   // a unit-domain profile?" historically meant the state-value side.

   get isUnitDomain() {
      return this.isUnitStateDom;
   }

   get isSignedDomain() {
      return this.isSignedStateDom;
   }

   get isRealDomain() {
      return this.isRealStateDom;
   }

   // ------------------------------------------------------------
   // Coordinate-space policy
   // ------------------------------------------------------------

   /**
    * Returns WGSL code for the domain-space coordinate of a cell centre.
    *
    * UNIT:
    *   x,y in [0,1]
    *
    * SIGNED:
    *   x,y in [-1,1], with 0 at centre
    *
    * REAL:
    *   initially same as UNIT unless/until we define explicit real-space bounds.
    */
   emitCellCoord3({ ix = "ix", iy = "iy", iz = "iz", dims = "dims" } = {}) {
      return this.emitCellCoord3In({
         ix, iy, iz, dims,
         coordDom: this.coordDom,
      });
   }

   /**
    * Like emitCellCoord3 but with explicit coordDom. Used when emitting
    * a cell coord in a frame that isn't necessarily the executing field's
    * (e.g. U inside a reducer body uses the SOURCE field's coordDom).
    *
    * `is3D` is the dimensionality of the field whose cell this is — the
    * source's for U — and defaults to the executing field's. (`dims` must
    * have a z lane when it is true.)
    */
   emitCellCoord3In({ ix = "ix", iy = "iy", iz = "iz", dims = "dims", coordDom, is3D = this.is3D } = {}) {
      // Volumes get a real z lane (same coordDom mapping as x/y). A flat
      // field has one layer, and its z is that layer's centre — the same
      // rule that gives a 1D field's y: 0.5 in UNIT, 0.0 in SIGNED.
      if (coordDom === FIELD_DOMAIN.SIGNED) {
         const z = is3D
            ? `(((f32(${iz}) + 0.5) / f32(${dims}.z)) * 2.0 - 1.0)`
            : this.flatZCoord(coordDom);
         return `vec3<f32>(
    (((f32(${ix}) + 0.5) / f32(${dims}.x)) * 2.0 - 1.0),
    (((f32(${iy}) + 0.5) / f32(${dims}.y)) * 2.0 - 1.0),
    ${z}
  )`;
      }

      // UNIT and temporary REAL default.
      const z = is3D
         ? `(f32(${iz}) + 0.5) / f32(${dims}.z)`
         : this.flatZCoord(coordDom);
      return `vec3<f32>(
    (f32(${ix}) + 0.5) / f32(${dims}.x),
    (f32(${iy}) + 0.5) / f32(${dims}.y),
    ${z}
  )`;
   }

   /**
    * z of a cell in a field with a single layer: the centre of that layer,
    * in `coordDom` (UNIT / REAL 0.5, SIGNED 0.0). Same rule as y on a 1D
    * field, where (0 + 0.5) / 1 gives the centre of its one row.
    */
   flatZCoord(coordDom) {
      return coordDom === FIELD_DOMAIN.SIGNED ? "0.0" : "0.5";
   }

   /**
    * Inverse of `_domainCoordScalarToUnitWith`: takes a unit-space scalar
    * [0,1) and emits its representation in the target `coordDom`.
    *
    *   UNIT  -> pass through (already in [0,1)).
    *   SIGNED -> map [0,1) -> [-1,1) via `* 2 - 1`.
    *
    * Used when expressing an iteration position (which is unit-derived
    * from texel/dims) back into a chosen coord-space.
    */
   _unitScalarToDomainCoordWith(expr, coordDom) {
      if (coordDom === FIELD_DOMAIN.SIGNED) {
         return `((${expr}) * 2.0 - 1.0)`;
      }
      if (coordDom === FIELD_DOMAIN.UNIT || coordDom === FIELD_DOMAIN.REAL) {
         return expr;
      }
      throw new Error(
         `[${this.constructor.name}] unitScalarToDomainCoord not defined for coordDom ${coordDom}.`
      );
   }

   /**
    * Converts an absolute domain coordinate component into normalized [0,1]
    * UV space for texture addressing.
    *
    * Coordinate-space operation: uses coordDom.
    *
    * UNIT:
    *   u is already [0,1]
    *
    * SIGNED:
    *   u is [-1,1], so map to [0,1]
    *
    * REAL:
    *   undefined until explicit bounds exist.
    */
   domainCoordToUnitCoord(expr) {
      if (this.coordDom === FIELD_DOMAIN.SIGNED) {
         return `((${expr}) * 0.5 + 0.5)`;
      }

      if (this.coordDom === FIELD_DOMAIN.UNIT) {
         return `(${expr})`;
      }

      throw new Error(
         `[WGSLFieldBackend] Absolute lookup in REAL coordDom needs explicit coordinate bounds.`
      );
   }

   /**
    * Same shape as domainCoordToUnitCoord but used at the seam between
    * domain-coord expressions and texture sampling. The base implementation
    * is sufficient for both float and int profiles.
    *
    * Coordinate-space operation: uses coordDom.
    */
   domainCoordScalarToUnit(expr) {
      if (this.coordDom === FIELD_DOMAIN.SIGNED) {
         return `((${expr}) * 0.5 + 0.5)`;
      }

      if (this.coordDom === FIELD_DOMAIN.UNIT) {
         return expr;
      }

      if (this.coordDom === FIELD_DOMAIN.REAL) {
         return expr;
      }

      throw new Error(
         `[${this.constructor.name}] Absolute lookup is not defined for coordDom ${this.coordDom}.`
      );
   }

   /**
    * Wrap a unit-space scalar [0,1) coordinate using bound policy.
    * For bound = WRAP this is `fract(u + large_int)` to handle negatives
    * correctly. For bound = CLAMP this is clamp into [0, 0.999999].
    *
    * Note: WGSL `fract(x)` returns x - floor(x), which is [0,1) even for
    * negative x (e.g. fract(-0.1) = 0.9), so we can use it directly.
    */
   wrapUnitScalar(expr) {
      return this._wrapUnitScalarWith(expr, this.bound);
   }

   /**
    * Convert a texel index (i32) into the legal [0, dim) range under the
    * current bound policy. `idxExpr` is an i32 expression, `dimExpr` is
    * a u32 expression for the dimension.
    *
    * Used by all relative-offset and absolute-modulo addressing.
    */
   wrapTexel(idxExpr, dimExpr) {
      return this.wrapTexelWith(idxExpr, dimExpr, this.bound);
   }

   wrapTexelWith(idxExpr, dimExpr, bound) {
      if (bound === FIELD_BOUND.WRAP) {
         // ((i + dim) % dim) handles negative offsets in a single mod.
         // We use the standard double-mod to be safe across implementations.
         return `(((${idxExpr}) % i32(${dimExpr}) + i32(${dimExpr})) % i32(${dimExpr}))`;
      }
      if (bound === FIELD_BOUND.ZERO) {
         // Pass the raw index through; the read goes through loadTexel, which
         // returns 0 outside the field (zero-padded / absorbing edges).
         return `(${idxExpr})`;
      }
      // CLAMP
      return `clamp(${idxExpr}, 0, i32(${dimExpr}) - 1)`;
   }

   /**
    * Returns a `vec2<i32>` texel coordinate from absolute domain coords
    * `x, y`, applying the current `coordDom` and `bound` policy.
    *
    * Pipeline:
    *   1. Map domain coord -> unit space [0,1] via coordDom.
    *   2. Apply bound policy:
    *        WRAP  -> fract(u) keeps the value in [0,1).
    *        CLAMP -> clamp(u, 0, 0.999999) saturates.
    *   3. Quantize to a texel index: floor(unit * dim), then clamp to
    *      [0, dim-1] to guard against fract() returning 1.0 from FP edge
    *      cases on negative inputs.
    *
    * This routine is the single source of truth for absolute-coordinate
    * texel addressing, shared by single lookups and absolute reducers.
    *
    * For cross-frame addressing (sample = SRC reading a dependency with
    * a different coordDom), use `emitTexCoord2FromDomainCoordIn` and pass
    * the source field's coordDom explicitly.
    */
   emitTexCoord2FromDomainCoord({ x, y, dims }) {
      return this.emitTexCoord2FromDomainCoordIn({
         x, y, dims,
         coordDom: this.coordDom,
         bound: this.bound,
      });
   }

   /**
    * Like emitTexCoord2FromDomainCoord but takes coordDom and bound as
    * explicit parameters instead of reading them from `this`. Use this
    * when the coordDom of the source field differs from the executing
    * field's (sample = SRC reading a dep with a different coord-space).
    */
   emitTexCoord2FromDomainCoordIn({ x, y, dims, coordDom, bound }) {
      const u = this._wrapUnitScalarWith(
         this._domainCoordScalarToUnitWith(x, coordDom),
         bound
      );
      const v = this._wrapUnitScalarWith(
         this._domainCoordScalarToUnitWith(y, coordDom),
         bound
      );

      return `vec2<i32>(
    ${this._quantizeTexel(u, `${dims}.x`, bound)},
    ${this._quantizeTexel(v, `${dims}.y`, bound)}
  )`;
   }

   /**
    * Quantize a unit-space coord to a texel index. WRAP/CLAMP clamp into
    * [0, dim-1]; ZERO leaves the raw (possibly out-of-range) index, and the
    * read (loadTexel) returns 0 for it.
    */
   _quantizeTexel(unitExpr, dimComp, bound) {
      const raw = `i32(floor((${unitExpr}) * f32(${dimComp})))`;
      if (bound === FIELD_BOUND.ZERO) return raw;
      return `clamp(${raw}, 0, i32(${dimComp}) - 1)`;
   }

   /**
    * 3D sibling of emitTexCoord2FromDomainCoordIn. The z axis goes
    * through the IDENTICAL coordDom mapping and bound policy as x/y — so
    * `bound: WRAP` wraps z and `bound: CLAMP` clamps z, by construction,
    * never drifting from the other axes.
    */
   emitTexCoord3FromDomainCoordIn({ x, y, z, dims, coordDom, bound }) {
      const u = this._wrapUnitScalarWith(this._domainCoordScalarToUnitWith(x, coordDom), bound);
      const v = this._wrapUnitScalarWith(this._domainCoordScalarToUnitWith(y, coordDom), bound);
      const w = this._wrapUnitScalarWith(this._domainCoordScalarToUnitWith(z, coordDom), bound);

      return `vec3<i32>(
    ${this._quantizeTexel(u, `${dims}.x`, bound)},
    ${this._quantizeTexel(v, `${dims}.y`, bound)},
    ${this._quantizeTexel(w, `${dims}.z`, bound)}
  )`;
   }

   _domainCoordScalarToUnitWith(expr, coordDom) {
      if (coordDom === FIELD_DOMAIN.SIGNED) {
         return `((${expr}) * 0.5 + 0.5)`;
      }
      if (coordDom === FIELD_DOMAIN.UNIT || coordDom === FIELD_DOMAIN.REAL) {
         return expr;
      }
      throw new Error(
         `[${this.constructor.name}] Absolute lookup not defined for coordDom ${coordDom}.`
      );
   }

   _wrapUnitScalarWith(expr, bound) {
      if (bound === FIELD_BOUND.WRAP) {
         return `fract(${expr})`;
      }
      if (bound === FIELD_BOUND.ZERO) {
         // No wrap/clamp: keep the raw unit coord so out-of-[0,1) values
         // quantize to an out-of-bounds texel (loadTexel returns 0).
         return `(${expr})`;
      }
      return `clamp(${expr}, 0.0, 0.999999)`;
   }

   /**
    * Returns WGSL expression for clamping/wrapping absolute coords into legal
    * normalized texture coordinates.
    */
   clampUnitCoord(expr) {
      return `clamp(${expr}, 0.0, 0.999999)`;
   }

   // ------------------------------------------------------------
   // Abstract methods implemented by subclasses
   // ------------------------------------------------------------

   scalarLiteral(_value) {
      throw new Error("scalarLiteral() not implemented.");
   }

   valueScalarType() {
      throw new Error("valueScalarType() not implemented.");
   }

   zeroScalar() {
      throw new Error("zeroScalar() not implemented.");
   }

   zeroVec3() {
      throw new Error("zeroVec3() not implemented.");
   }

   persistVec3(_expr) {
      throw new Error("persistVec3() not implemented.");
   }

   makeOutputColor(_expr) {
      throw new Error("makeOutputColor() not implemented.");
   }

   valueVec3Type() {
      throw new Error("valueVec3Type() not implemented.");
   }

   storageFormat() {
      throw new Error("storageFormat() not implemented.");
   }

   /** The executing field's size as a value vec3; a flat field's z is 1. */
   emitDims(dims = "dims") {
      const t = this.valueScalarType();
      return this.is3D
         ? `vec3<${t}>(${dims})`
         : `vec3<${t}>(${t}(${dims}.x), ${t}(${dims}.y), ${t}(1))`;
   }

   textureSampleType() {
      throw new Error("textureSampleType() not implemented.");
   }
}



export class FloatFieldProfile extends BaseFieldProfile {
   constructor({ domain, stateDom, coordDom, bound, sample, scale, store, eps, is3D }) {
      super({
         mode: FIELD_MODE.FLOAT,
         domain,
         stateDom,
         coordDom,
         bound,
         sample,
         scale,
         is3D,
      });

      // At-rest storage precision. Compute stays
      // f32 regardless: textureStore converts from vec4<f32> and
      // textureLoad returns vec4<f32> for all three formats, so only
      // storageFormat() varies. Constraints (I32->F32, U8->UNIT) are
      // enforced upstream at the Field boundary.
      this.store = store ?? "F32";

      this.functionTable = getFunctionTable("float");
      this.preamble = buildFieldPreamble({
         mode: FIELD_MODE.FLOAT,
         scale: this.scale,
         eps,
      });
   }

   valueScalarType() {
      return "f32";
   }

   valueVec3Type() {
      return "vec3<f32>";
   }

   outputVec4Type() {
      return "vec4<f32>";
   }

   textureSampleType() {
      return "f32";
   }

   storageFormat() {
      if (this.store === "F16") return "rgba16float";
      if (this.store === "U8") return "rgba8unorm";
      return "rgba32float";
   }

   scalarLiteral(value) {
      const n = Number(value);

      if (!Number.isFinite(n)) {
         throw new Error(`[FloatFieldProfile] Cannot emit non-finite scalar "${value}".`);
      }

      return floatWGSL(n);
   }

   zeroScalar() {
      return "0.0";
   }

   zeroVec3() {
      return "vec3<f32>(0.0, 0.0, 0.0)";
   }

   persistVec3(expr) {
      // Value-side operation: uses stateDom.
      if (this.stateDom === FIELD_DOMAIN.UNIT) {
         return `clamp(${expr}, vec3<f32>(0.0), vec3<f32>(1.0))`;
      }

      if (this.stateDom === FIELD_DOMAIN.SIGNED) {
         return `clamp(${expr}, vec3<f32>(-1.0), vec3<f32>(1.0))`;
      }

      return expr;
   }

   makeOutputColor(expr) {
      return `vec4<f32>(${this.persistVec3(expr)}, 1.0)`;
   }

   valueToCoordScalar(expr) {
      return expr;
   }

   valueToCoordVec3(expr) {
      return expr;
   }

   coordScalarToValue(expr) {
      return expr;
   }

   coordVec3ToValue(expr) {
      return expr;
   }

   coordScalarLiteral(value) {
      return this.scalarLiteral(value);
   }

}



export class IntFieldProfile extends BaseFieldProfile {
   constructor({ domain, stateDom, coordDom, bound, sample, scale, eps, is3D }) {
      super({
         mode: FIELD_MODE.INT,
         domain,
         stateDom,
         coordDom,
         bound,
         sample,
         scale,
         is3D,
      });

      this.functionTable = getFunctionTable("int");
      this.preamble = buildFieldPreamble({
         mode: FIELD_MODE.INT,
         scale: this.scale,
         eps,
      });
   }

   valueScalarType() {
      return "i32";
   }

   valueVec3Type() {
      return "vec3<i32>";
   }

   outputVec4Type() {
      return "vec4<i32>";
   }

   textureSampleType() {
      return "i32";
   }

   storageFormat() {
      return "rgba32sint";
   }

   scalarLiteral(value) {
      const n = Number(value);

      if (!Number.isFinite(n)) {
         throw new Error(`[IntFieldProfile] Cannot emit non-finite scalar "${value}".`);
      }

      // Outside the fixed-point range a literal stops at its end, as values do.
      const MAX = 2147483647;
      return `${Math.min(MAX, Math.max(-MAX, Math.round(n * this.scale)))}`;
   }

   zeroScalar() {
      return "0";
   }

   zeroVec3() {
      return "vec3<i32>(0, 0, 0)";
   }

   persistVec3(expr) {
      // Value-side operation: uses stateDom.
      if (this.stateDom === FIELD_DOMAIN.UNIT) {
         return `_iqclamp013(${expr})`;
      }

      if (this.stateDom === FIELD_DOMAIN.SIGNED) {
         return `_iqclamp_signed3(${expr})`;
      }

      return expr;
   }

   makeOutputColor(expr) {
      return `vec4<i32>(${this.persistVec3(expr)}, Q)`;
   }

   valueToCoordScalar(expr) {
      return `_iq_to_f32(${expr})`;
   }

   valueToCoordVec3(expr) {
      return `_iq_to_f32_3(${expr})`;
   }

   coordScalarToValue(expr) {
      return `_f32_to_iq(${expr})`;
   }

   coordVec3ToValue(expr) {
      // FLOAT-PARITY: float mode passes coord
      // values through unchanged, so the fixed-point conversion must not
      // clamp — a [0,1] clamp here silently zeroed negative coords under
      // coordDom SIGNED. Inputs are bounded by construction (coordDom is
      // UNIT or SIGNED only, so |v| <= 1 and round(v*Q) is exact in range),
      // and this matches coordScalarToValue, which does not clamp.
      return `_f32_to_iq3(${expr})`;
   }

   coordScalarLiteral(value) {
      const n = Number(value);

      if (!Number.isFinite(n)) {
         throw new Error(`[IntFieldProfile] Cannot emit non-finite coordinate scalar "${value}".`);
      }

      return floatWGSL(n);
   }

}



// MODE-BOUNDARY SEAM:
// FLOAT kernels carry no fixed-point symbols: the Q constant and the _iq/_f32
// helpers must never appear in one. A FLOAT kernel that samples an INT field
// divides the texel by the scale in place. INT kernels get their fixed-point
// preamble from WGSLRegistry_i32 with the scale injected below.
//
// SCALE POLICY: Field.scale is locked to 65536 project-wide for now
// (enforced in Field._normalizeScale). The injection here stays
// scale-correct anyway so unlocking later is a Field-level change only.
function buildFieldPreamble({ mode, scale, eps }) {
   const modeKey = mode.toLowerCase();
   const modePreamble = getPreamble(modeKey);

   // Per-channel comparison tolerance (eql/lrg/sml). Default 1e-4; baked here
   // so it's mode-independent at authoring. FLOAT uses value-space directly;
   // INT converts to Q-units (round(eps·Q)).
   const e = Array.isArray(eps) ? eps : [0.0001, 0.0001, 0.0001];
   const f32lit = (n) => {
      return floatWGSL(Number.isFinite(n) && n >= 0 ? n : 0.0001);
   };

   if (mode === FIELD_MODE.FLOAT) {
      return modePreamble.replace(
         /const CMP_EPS\s*:\s*vec3<f32>\s*=\s*vec3<f32>\([^)]*\)\s*;/,
         `const CMP_EPS : vec3<f32> = vec3<f32>(${f32lit(e[0])}, ${f32lit(e[1])}, ${f32lit(e[2])});`
      );
   }

   if (mode === FIELD_MODE.INT) {
      // The int registry owns Q/QU and all _iq/_f32 helpers. Both constants
      // must agree with the field's scale: Q backs all fixed-point math, QU
      // backs the integer rand range ([0, Q)).
      const q = Math.trunc(scale);
      const qeps = (n) => Math.max(0, Math.round((Number.isFinite(n) ? n : 0.0001) * q));
      return modePreamble
         .replace(
            /const Q\s*:\s*i32\s*=\s*-?\d+\s*;/,
            `const Q : i32 = ${q};`
         )
         .replace(
            /const QU\s*:\s*u32\s*=\s*\d+u\s*;/,
            `const QU : u32 = ${q}u;`
         )
         .replace(
            /const CMP_EPS\s*:\s*vec3<i32>\s*=\s*vec3<i32>\([^)]*\)\s*;/,
            `const CMP_EPS : vec3<i32> = vec3<i32>(${qeps(e[0])}, ${qeps(e[1])}, ${qeps(e[2])});`
         );
   }

   throw new Error(`[WGSLFieldBackend] Unknown mode "${mode}".`);
}
