/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// WGSLFormationBackend.js
//
// Backend for formations (surfaces, instances, later graphs).
// Takes a FormationProgram (from FormationProgramBuilder) and emits WGSL
// plus binding-layout descriptors suitable for RenderPipeline creation.
//
// Migrated to the strict-vec3 + typed-args registry contract:
//   - Function-table entries receive {expr, isVec3} typed args.
//   - Swizzles are widened on emission via _applyVec3Swizzle:
//       .x   -> .xxx
//       .xy  -> .xyy   (repeat last channel)
//       .xyz -> .xyz   (unchanged)
//   - Scalar literals are the only scalar-shaped node; everything else
//     emits vec3<f32>.
//
// Imports from WGSLRegistry_f32.js directly: formations are float-only
// and never need the int registry's helpers.

import {
   WGSL_FUNCTIONS_FLOAT,
   WGSL_PREAMBLE_FLOAT,
   vec3f,
   scalarf,
} from "./WGSLRegistry_f32.js";

import {
   enumDefault,
   builtinsForScope,
   getConstantNames,
   backendName,
} from "../lang/lexiconQueries.js";

import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";
import { DEFAULT_FIELD_NAME } from "../lang/UtoLexicon.js";

import { getLatticeGeometry } from "./lattice/LatticeGeometries.js";
import {
   LATT_COMMON_HELPERS_WGSL,
   LATT_RAND3D_HELPERS_WGSL,
   lattBlendExpr,
} from "./lattice/LattShared.js";

// ---------------------------------------------------------------------------
// DIAGNOSTICS POLICY
// ---------------------------------------------------------------------------
// User-facing problems must NOT be written to the console directly: they are
// collected and handed to the caller, which emits them as
// `wgsl.diagnostic` / `compile.result` events. Lowering warnings here are
// accumulated on `this.warnings` and returned with the kernel; the formation's
// stager `lower` hook reports them.
//
// `CONSOLE_MIRROR` is a per-module TESTING flag (default false): flip it to true
// while bug-hunting to also echo warnings to the console.
const CONSOLE_MIRROR = false;

// Bare identifiers a formation slot expression may reference, sourced from the
// lexicon: formation-scope built-ins (currently just `uv`) and math constants
// (PI/TAU/…) which are valid WGSL preamble globals. Anything else is rejected.
// DSL spelling -> internal backend key, for formation-scope builtins (uv, step).
const FORMATION_BUILTINS = new Map(
   builtinsForScope("formation").map((b) => [b.dsl, b.backend])
);
const MATH_CONSTANTS = new Set(getConstantNames());

// Unit z of a formation with no z lane (one layer): that layer's centre, as
// for a flat field (WGSLProfiles.flatZCoord). It maps to a volume's middle
// plane, floor(0.5 * depth).
const FLAT_UNIT_Z = "0.5";

// Lattice-body symbol WGSL names, resolved through the same lexicon bridge
// the field host uses (the DSL spellings P/D/R live only in the lexicon).
const LATTICE_POINT = backendName("latticePoint");
const LATTICE_OFFSET = backendName("latticeOffset");
const LATTICE_RANDOM = backendName("latticeRandom");

const UTO_FORMATION_PARAMETER_CAPACITY = 32;

// Bilinear field sampling for `sample = INTERPOLATE` (rendering only). Injected
// into a formation shader when any 2D field lookup is interpolated. Input `uv`
// is the normalized [0,1] coordinate; clamp-to-edge at the borders. Kernel
// field lookups never use this — it lives only in the render backend.
const UTO_BILINEAR_HELPER = /* wgsl */`
fn uto_bilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
  let dim = vec2<f32>(textureDimensions(t));
  let p   = clamp(uv, vec2<f32>(0.0), vec2<f32>(0.999999)) * dim - vec2<f32>(0.5);
  let i0  = floor(p);
  let f   = p - i0;
  let mx  = i32(dim.x) - 1;
  let my  = i32(dim.y) - 1;
  let x0  = clamp(i32(i0.x), 0, mx);
  let y0  = clamp(i32(i0.y), 0, my);
  let x1  = clamp(x0 + 1, 0, mx);
  let y1  = clamp(y0 + 1, 0, my);
  let c00 = textureLoad(t, vec2<i32>(x0, y0), 0).rgb;
  let c10 = textureLoad(t, vec2<i32>(x1, y0), 0).rgb;
  let c01 = textureLoad(t, vec2<i32>(x0, y1), 0).rgb;
  let c11 = textureLoad(t, vec2<i32>(x1, y1), 0).rgb;
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}
`;


export class WGSLFormationBackend {

   // ============================================================
   // PUBLIC ENTRY POINTS
   // ============================================================

   static compileSurface({ program, uniforms, uniformBindings, depDims, size }) {
      const backend = new WGSLFormationBackend(program, uniforms, { uniformBindings, depDims, size });
      return backend._buildSurfaceKernel();
   }

   static compileInstance({ program, uniforms, uniformBindings, primitive, size, depDims }) {
      const backend = new WGSLFormationBackend(program, uniforms, { uniformBindings, depDims });
      return backend._buildInstanceKernel({
         instanceSize: size || [...UTO_DEFAULTS.formation.dim],
         primitive: primitive || UTO_DEFAULTS.formation.primitive,
      });
   }

   static compileDependencyFreeLabelTransform({ program }) {
      const backend = new WGSLFormationBackend(program, [], { uniformBindings: [] });
      return backend._buildDependencyFreeLabelTransformKernel();
   }

   // ============================================================
   // CONSTRUCTOR
   // ============================================================

   constructor(program, uniformRecords = [], options = {}) {
      this.program = program;
      this.aliases = program.aliases || {};   // needed for &ALIAS expansion

      // Formation grid resolution (compile-time constant; the pipeline is keyed
      // on size so the shader recompiles when it changes). Used by SMOOTH
      // shading to size its normal central-difference step as a WGSL literal.
      this.formationSize = options.size || program?.dim || [1, 1, 1];

      // Lowering warnings (unknown uniform / fieldParam, …). Accumulated here and
      // returned with the kernel so the stager can report them as diagnostics.
      this.warnings = [];

      // All user DSL uniform names, e.g. '$time'. Field metadata such as
      // #A.dim/#A.step is a separate internal path and never enters this map.
      const uniformSet = program.uniforms || new Set();
      this.uniformOrder = [...uniformSet]
         .map(u => u.startsWith('$') ? u.slice(1) : u)
         .sort();

      this.uniformValues = new Map();
      for (const rec of uniformRecords) {
         if (!rec || !rec.name) continue;
         const v = rec.value || [0, 0, 0];
         this.uniformValues.set(rec.name, [
            Number(v[0] ?? 0),
            Number(v[1] ?? 0),
            Number(v[2] ?? 0),
         ]);
      }

      this.uniformBindings = new Map();
      for (const rec of options.uniformBindings || []) {
         if (!rec || !rec.name || !Number.isInteger(rec.index)) continue;
         this.uniformBindings.set(rec.name, {
            name: rec.name,
            index: rec.index,
            version: rec.version ?? 0,
         });
      }

      // Which UV expression to use for "plain" #A lookups in this slot
      // (we now pass this via per-call context, so this.currentUV is a fallback)
      this.currentUV = null;

      // cached: which fields the formation depends on
      this.fieldDeps = Array.isArray(program.fieldDeps)
         ? program.fieldDeps
         : [];

      // Bare lookups (`[...]`, see _emitLookup) compile to `defaultTex`, so the
      // #default system field must always have a texture binding. Injected here,
      // once per compile — the single site for this.
      //
      // DELIBERATE COUPLING: this.fieldDeps aliases program.fieldDeps, so the
      // push is visible to everyone holding the program object — the renderers'
      // texture-bind fallback, markFieldTexturesDirty, and the orchestrator's
      // externally-sampled set all rely on seeing `default` here. The includes-
      // guard keeps recompiles of the same program idempotent. Decoupling this
      // (immutable program; renderers reading only bindingLayout.textureDeps)
      // needs a GPU-verified pass across Surface/InstanceFormation.
      if (!this.fieldDeps.includes(DEFAULT_FIELD_NAME)) {
         this.fieldDeps.push(DEFAULT_FIELD_NAME);
      }

      // Per-dep dimensions (resolved by the formation at compile
      // time from the live fields). A dep with depth > 1 is a volume → it
      // binds texture_3d and is addressed with vec3 texels.
      this.depDims = options.depDims || program.dependencyDims || {};

      // Live field params used by formations:
      //   #A.dim -> field_A_size (the binding keeps the internal name; the language name is dim)
      //   #A.step -> field_A_step
      // These are emitted as @group(3) uniforms, not baked literals.
      this.fieldUniforms = [];
      this.fieldUniformIndex = new Map();

      // LATT (formation host): helper sources registered during slot
      // emission, injected into the shader by the wrap templates. Mirrors
      // the field host's latticeFns registration; the noise math and the
      // geometry descriptors are the SHARED modules (lattice/LattShared.js,
      // lattice/LattRect.js, lattice/LattCube.js) — only the expression
      // lowering of coord/body is formation-specific, like every other
      // construct in this backend.
      this.latticeFns = [];
      this._latticeSourceCache = new Map();
      this._latticeCount = 0;
      this._latticeCommonEmitted = false;
      this._lattice3DRandEmitted = false;

      // DSL->WGSL symbol scope, non-null only while lowering a LATT body
      // (P/D/R from the lexicon's lattice scope).
      this._latticeScope = null;
   }

   /** Is this field dependency a volume (depth > 1)? */
   _depIs3D(name) {
      return ((this.depDims?.[name] ?? [])[2] ?? 1) > 1;
   }

   // Record a lowering warning. Collected on `this.warnings` (returned with the
   // kernel, reported by the stager) and only echoed to the console when the
   // CONSOLE_MIRROR testing flag is on.
   _warn(phase, message) {
      this.warnings.push({ phase, message });
      if (CONSOLE_MIRROR) {
         console.warn(`[WGSLFormationBackend] ${message}`);
      }
   }


   // ============================================================
   // SURFACE KERNEL
   // ============================================================

   _buildSurfaceKernel() {
      const slots = this.program.slots || {};

      // Strata (3D surfaces): dim.z > 1 draws one instanced sheet per z layer.
      // Layered kernels carry the per-layer cell coord (uvw) into every
      // vertex-stage slot and the fragment color, so C.z and bare 3D-dep
      // lookups address the sheet's own layer. sz == 1 is one sheet at its
      // layer's centre (bare 3D deps read the middle plane; #A[u,v,z]
      // overrides) — mirrors emit3DCell in _buildInstanceKernel, except a
      // 3D dep alone does NOT create layers; only dim.z does.
      const layers = Math.max(1, (this.formationSize?.[2] ?? 1) | 0);
      const layered = layers > 1;
      const uvwExpr = layered ? "uvw" : undefined;

      // sample = DEST cell steps: one formation cell in unit uv space, per
      // axis. Surface uv steps 1/cols in u and 1/rows in v (mirrors
      // _ensureGeometry and SMOOTH's duLit); z steps one stratum when
      // layered. null z = one layer (a DEST dz stays in it).
      const stepRows = Math.max(1, (this.formationSize?.[0] ?? 1) | 0);
      const stepCols = Math.max(1, (this.formationSize?.[1] ?? 1) | 0);
      this._cellSteps = {
         x: 1 / stepCols,
         y: 1 / stepRows,
         z: layered ? 1 / layers : null,
      };

      const posExprWGSL = this._emitVec3Expr(
         slots.position?.ast,
         { stage: "vertex", uvExpr: "uvIn", uvwExpr }
      );

      const rotationUnit = this.program?.rotationUnit ?? UTO_DEFAULTS.formation.rotationUnit;

      const rotRawExprWGSL = this._emitVec3Expr(
         slots.rotation?.ast,
         { stage: "vertex", uvExpr: "uvIn", uvwExpr }
      );

      const rotExprWGSL = this._emitRotationRadiansExpr(
         rotRawExprWGSL,
         rotationUnit
      );

      const sclExprWGSL = this._emitVec3Expr(
         slots.scale?.ast,
         { stage: "vertex", uvExpr: "uvIn", uvwExpr }
      );

      const dispExprWGSL = this._emitVec3Expr(
         slots.displace?.ast,
         { stage: "vertex", uvExpr: "uvIn", uvwExpr }
      );

      const colorExprWGSL = this._emitVec3Expr(
         slots.color?.ast,
         { stage: "fragment", uvExpr: "in.uv", uvwExpr }
      );

      const code = this._wrapAsSurfaceShader({
         posExprWGSL,
         rotExprWGSL,
         sclExprWGSL,
         dispExprWGSL,
         colorExprWGSL,
         fieldDeps: this.fieldDeps,
         layers,
      });

      const {
         cameraLayout,
         paramsLayout,
         texturesLayout,
         textureDeps3D,
         fieldUniformLayout,
         vertexBufferLayout,
      } = this._buildCommonBindingLayouts("SURFACE");

      return {
         code,
         warnings: this.warnings,
         bindingLayout: {
            cameraLayout,
            paramsLayout,
            texturesLayout,
            // The dep list the texture layout was built from — the COMMITTED
            // source for the texture bind group, so it can never drift from the
            // live (possibly rejected) program.
            textureDeps: this.fieldDeps,
            textureDeps3D,
            fieldUniformLayout,
            fieldUniforms: this.fieldUniforms,
            userUniform: this._getUserUniformBinding(),
            vertexBufferLayout,
         },
         depthFormat: "depth24plus",
         primitive: {
            topology: "triangle-list",
            cullMode: "none",
         },
      };
   }

   // ============================================================
   // INSTANCE KERNEL
   // ============================================================

   _buildInstanceKernel({ instanceSize, primitive }) {
      let sx = 1, sy = 1, sz = 1;
      if (Array.isArray(instanceSize) && instanceSize.length === 3) {
         sx = Math.max(1, instanceSize[0] | 0);
         sy = Math.max(1, instanceSize[1] | 0);
         sz = Math.max(1, instanceSize[2] | 0);
      }

      const slots = this.program.slots || {};

      // The per-instance cell coord gains a real z lane (cellUVW)
      // when EITHER the instance lattice is volumetric (sz > 1) OR a field
      // dep is a volume. UV.z and bare 3D-dep lookups read it. Kept off for
      // the 2D-lattice + 2D-dep case so those kernels stay byte-identical.
      const emit3DCell = sz > 1 || this.fieldDeps.some((d) => this._depIs3D(d));
      const cellUVWExpr = emit3DCell ? "cellUVW" : undefined;

      // sample = DEST cell steps: one lattice cell in unit space per axis
      // (cellUV.x steps 1/sx — dims order matches instanceCoords). z steps a
      // layer only on volumetric lattices; null = one layer (dz stays in it).
      this._cellSteps = {
         x: 1 / sx,
         y: 1 / sy,
         z: sz > 1 ? 1 / sz : null,
      };

      const posExprWGSL = this._emitVec3Expr(
         slots.position?.ast,
         { stage: "vertex", uvExpr: "uvIn" }
      );

      const sclExprWGSL = this._emitVec3Expr(
         slots.scale?.ast,
         { stage: "vertex", uvExpr: "uvIn" }
      );

      // Default i_pos = C (from UtoDefaults): lays instances on a lattice
      // spanning the domain box. Placement is 1:1 in domain coords on all
      // axes — SIGNED [-1,1], UNIT [0,1] — identical to the surface disp slot.
      const instPosExprWGSL = this._emitVec3Expr(
         slots.iPos?.ast,
         { stage: "vertex", uvExpr: "cellUV", uvwExpr: cellUVWExpr }
      );

      const rotationUnit = this.program?.rotationUnit ?? UTO_DEFAULTS.formation.rotationUnit;

      const rotRawExprWGSL = this._emitVec3Expr(
         slots.rotation?.ast,
         { stage: "vertex", uvExpr: "uvIn" }
      );

      const rotExprWGSL = this._emitRotationRadiansExpr(
         rotRawExprWGSL,
         rotationUnit
      );

      const instRotRawExprWGSL = this._emitVec3Expr(
         slots.iRot?.ast,
         { stage: "vertex", uvExpr: "cellUV", uvwExpr: cellUVWExpr }
      );

      const instRotExprWGSL = this._emitRotationRadiansExpr(
         instRotRawExprWGSL,
         rotationUnit
      );

      const instSclExprWGSL = this._emitVec3Expr(
         slots.iScl?.ast,
         { stage: "vertex", uvExpr: "cellUV", uvwExpr: cellUVWExpr }
      );

      // Pivot in the primitive's native local space (default from UtoDefaults).
      const instPivExprWGSL = this._emitVec3Expr(
         slots.iPiv?.ast,
         { stage: "vertex", uvExpr: "cellUV", uvwExpr: cellUVWExpr }
      );

      const instColorExprWGSL = this._emitVec3Expr(
         slots.color?.ast,
         { stage: "vertex", uvExpr: "cellUV", uvwExpr: cellUVWExpr }
      );

      const code = this._wrapAsInstanceShader({
         instanceSize: [sx, sy, sz],
         primitive,
         posExprWGSL,
         rotExprWGSL,
         sclExprWGSL,
         instPosExprWGSL,
         instRotExprWGSL,
         instSclExprWGSL,
         instPivExprWGSL,
         instColorExprWGSL,
         fieldDeps: this.fieldDeps,
      });

      const {
         cameraLayout,
         paramsLayout,
         texturesLayout,
         textureDeps3D,
         fieldUniformLayout,
         vertexBufferLayout,
      } = this._buildCommonBindingLayouts("INSTANCE_PNUV");

      return {
         code,
         warnings: this.warnings,
         bindingLayout: {
            cameraLayout,
            paramsLayout,
            texturesLayout,
            // COMMITTED dep list (see surface kernel) — keeps the texture bind
            // group consistent with the committed pipeline.
            textureDeps: this.fieldDeps,
            textureDeps3D,
            fieldUniformLayout,
            fieldUniforms: this.fieldUniforms,
            userUniform: this._getUserUniformBinding(),
            vertexBufferLayout,
         },
         depthFormat: "depth24plus",
         primitive: {
            topology: "triangle-list",
            cullMode: "none",
         },
      };
   }

   _buildDependencyFreeLabelTransformKernel() {
      const slots = this.program.slots || {};
      const labelUV = "labelUV";

      this._assertDependencyFreeLabelExpr(slots.position?.ast, "position");
      this._assertDependencyFreeLabelExpr(slots.rotation?.ast, "rotation");
      this._assertDependencyFreeLabelExpr(slots.scale?.ast, "scale");

      const posExprWGSL = this._emitVec3Expr(
         slots.position?.ast,
         { stage: "vertex", uvExpr: labelUV }
      );

      const rotationUnit = this.program?.rotationUnit ?? UTO_DEFAULTS.formation.rotationUnit;
      const rotRawExprWGSL = this._emitVec3Expr(
         slots.rotation?.ast,
         { stage: "vertex", uvExpr: labelUV }
      );
      const rotExprWGSL = this._emitRotationRadiansExpr(rotRawExprWGSL, rotationUnit);

      const sclExprWGSL = this._emitVec3Expr(
         slots.scale?.ast,
         { stage: "vertex", uvExpr: labelUV }
      );

      return {
         code: this._wrapAsDependencyFreeLabelTransformShader({
            posExprWGSL,
            rotExprWGSL,
            sclExprWGSL,
         }),
         warnings: this.warnings,
         vertexBufferLayout: {
            arrayStride: 2 * 4,
            attributes: [
               { shaderLocation: 0, offset: 0, format: "float32x2" },
            ],
         },
      };
   }

   _assertDependencyFreeLabelExpr(ast, slotName, seenAliases = new Set()) {
      if (!ast) return;

      const visit = (node) => {
         if (!node || typeof node !== "object") return;

         if (
            node.type === "lookup" ||
            node.type === "fieldParam" ||
            node.type === "reducer" ||
            node.type === "viewportLookup"
         ) {
            throw new Error(`label ${slotName} uses external dependency node '${node.type}'`);
         }

         if (node.type === "identifier" && typeof node.name === "string") {
            const name = node.name;
            if (name.startsWith("$")) {
               throw new Error(`label ${slotName} uses uniform ${name}`);
            }

            if (name.startsWith("&")) {
               const aliasName = name.slice(1);
               if (seenAliases.has(aliasName)) return;
               const alias = this.aliases?.[aliasName];
               if (!alias?.ast) {
                  throw new Error(`label ${slotName} uses unknown alias ${name}`);
               }
               seenAliases.add(aliasName);
               visit(alias.ast);
               return;
            }

            if (FORMATION_BUILTINS.get(name) === "globalStep") {
               throw new Error(`label ${slotName} uses global step`);
            }
         }

         for (const value of Object.values(node)) {
            if (Array.isArray(value)) {
               for (const child of value) visit(child);
            } else if (value && typeof value === "object") {
               visit(value);
            }
         }
      };

      visit(ast);
   }

   // ============================================================
   // COMMON BINDING LAYOUTS (shared by surface + instance)
   // ============================================================

   _buildCommonBindingLayouts(vertexMode = "SURFACE") {
      const cameraLayout = {
         entries: [
            {
               binding: 0,
               visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
               buffer: { type: "uniform" },
            },
         ],
      };

      const paramsLayout = {
         entries: [
            {
               binding: 0,
               visibility: GPUShaderStage.VERTEX,
               buffer: { type: "uniform" },
            },
         ],
      };

      let texturesLayout = null;
      if (this.fieldDeps.length > 0) {
         // Texture-only bindings: formations read fields with
         // textureLoad exclusively — no samplers. The old layout bound a
         // filtering sampler per dep that no WGSL ever referenced; it only
         // validated because texture/sampler compatibility is checked
         // against STATIC usage pairs. If filtering is ever wanted, it is a
         // deliberate feature: request float32-filterable (or prefer
         // F16/U8 stores, filterable in core) and add sampler bindings back
         // together with textureSample.
         const texEntries = this.fieldDeps.map((dep, i) => ({
            binding: i,
            visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            // 3D dep → texture_3d view; 2D unchanged.
            texture: {
               sampleType: "unfilterable-float",
               viewDimension: this._depIs3D(dep) ? "3d" : "2d",
            },
         }));

         texturesLayout = { entries: texEntries };
      }

      let vertexBufferLayout;

      if (vertexMode === "INSTANCE_PNUV") {
         vertexBufferLayout = {
            arrayStride: 8 * 4,
            attributes: [
               { shaderLocation: 0, offset: 0 * 4, format: "float32x3" },
               { shaderLocation: 1, offset: 3 * 4, format: "float32x3" },
               { shaderLocation: 2, offset: 6 * 4, format: "float32x2" },
            ],
         };
      } else {
         vertexBufferLayout = {
            arrayStride: 5 * 4,
            attributes: [
               { shaderLocation: 0, offset: 0 * 4, format: "float32x3" },
               { shaderLocation: 1, offset: 3 * 4, format: "float32x2" },
            ],
         };
      }

      const userUniform = this._getUserUniformBinding();
      let fieldUniformEntries = [];

      if (this.fieldUniforms.length > 0) {
         fieldUniformEntries = this.fieldUniforms.map(u => ({
            binding: u.binding,
            visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            buffer: { type: "uniform" },
         }));
      }

      if (userUniform) {
         fieldUniformEntries.push({
            binding: userUniform.binding,
            visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            buffer: { type: "uniform" },
         });
      }

      let fieldUniformLayout = null;
      if (fieldUniformEntries.length > 0) {
         fieldUniformLayout = {
            entries: fieldUniformEntries,
         };
      }

      // Tell the runtime which texture-dep slots are volumes so it
      // binds the field's native 3D view (and a 3D fallback when missing).
      const textureDeps3D = {};
      this.fieldDeps.forEach((dep) => {
         if (this._depIs3D(dep)) textureDeps3D[dep] = true;
      });

      return {
         cameraLayout,
         paramsLayout,
         texturesLayout,
         textureDeps: [...this.fieldDeps],
         textureDeps3D,
         fieldUniformLayout,
         vertexBufferLayout,
      };
   }

   // ============================================================
   // Strict-vec3 infrastructure
   // ============================================================

   /**
    * Returns true if emitting `node` produces a vec3-shaped WGSL expression.
    * Scalar literals, and unary expressions wrapping scalar-shaped operands,
    * are scalar-shaped; everything else is vec3-shaped by backend invariant.
    */
   _isVec3Node(node) {
      if (!node || typeof node.type !== "string") return false;
      if (node.type === "unary") return this._isVec3Node(node.operand);
      return node.type !== "scalar";
   }

   /**
    * Emit `node` and return a typed argument {expr, isVec3} for passing
    * to a function-table entry.
    */
   _emitTypedArg(node, ctx) {
      return {
         expr: this._emitExpression(node, ctx),
         isVec3: this._isVec3Node(node),
      };
   }

   _emitLookupCoordExprs(node, ctx, { min = 1, max = 3 } = {}) {
      if (!Array.isArray(node.coords)) {
         throw new Error(
            `[WGSLFormationBackend] Lookup mode "${node.mode}" is missing coords array.`
         );
      }

      if (node.coords.length < min || node.coords.length > max) {
         throw new Error(
            `[WGSLFormationBackend] Lookup mode "${node.mode}" expects ${min}-${max} coords, got ${node.coords.length}.`
         );
      }

      if (node.coords.some(c => !c)) {
         throw new Error(
            `[WGSLFormationBackend] Lookup coords contain null/undefined entries.`
         );
      }

      if (node.coords.length === 1) {
         const coord = vec3f(this._emitTypedArg(node.coords[0], ctx));
         return {
            x: `(${coord}).x`,
            y: `(${coord}).y`,
            z: `(${coord}).z`,
            hasZ: true,
            source: "vector",
         };
      }

      return {
         x: scalarf(this._emitTypedArg(node.coords[0], ctx)),
         y: scalarf(this._emitTypedArg(node.coords[1], ctx)),
         z: node.coords[2] ? scalarf(this._emitTypedArg(node.coords[2], ctx)) : null,
         hasZ: Boolean(node.coords[2]),
         source: "components",
      };
   }

   /**
    * Apply a swizzle to an expression, widening sub-vec3 swizzles per the
    * strict-vec3 policy:
    *    .x   -> .xxx
    *    .xy  -> .xyy   (repeat last channel)
    *    .xyz -> .xyz   (unchanged)
    */
   _applyVec3Swizzle(expr, swizzle) {
      if (!swizzle) return expr;

      const s = String(swizzle);
      let widened;

      if (s.length === 1) {
         widened = s + s + s;
      } else if (s.length === 2) {
         widened = s + s[s.length - 1];
      } else if (s.length === 3) {
         widened = s;
      } else {
         throw new Error(
            `[WGSLFormationBackend] Unexpected swizzle length ${s.length}: "${s}"`
         );
      }

      return `(${expr}).${widened}`;
   }

   // ============================================================
   // AST → WGSL
   // ============================================================

   // Slot default VALUES live in UTO_DEFAULTS.formation and are injected as ASTs
   // by FormationProgramBuilder, so `ast` is populated for every real formation.
   // The zero-vector here is only an unreachable safety for a missing AST.
   _emitVec3Expr(ast, ctx) {
      if (!ast) return "vec3<f32>(0.0, 0.0, 0.0)";
      const expr = this._emitExpression(ast, ctx);
      return expr || "vec3<f32>(0.0, 0.0, 0.0)";
   }

   _emitExpression(node, ctx) {
      if (!node || typeof node.type !== "string") return "vec3<f32>(0.0, 0.0, 0.0)";

      const stage = typeof ctx === "string" ? ctx : (ctx?.stage ?? "vertex");
      const fullCtx = typeof ctx === "string"
         ? { stage, uvExpr: stage === "vertex" ? "uvIn" : "in.uv" }
         : {
            stage,
            uvExpr: ctx?.uvExpr ?? (stage === "vertex" ? "uvIn" : "in.uv"),
            // Carry the per-instance 3D cell coord (cellUVW) so a
            // bare 3D-field lookup maps each instance to its voxel.
            uvwExpr: ctx?.uvwExpr,
         };

      switch (node.type) {
         case "scalar":
            return this._emitScalar(node);

         case "unary":
            return this._emitUnary(node, fullCtx);

         case "vector":
            return this._emitVector(node, fullCtx);

         case "call":
            return this._emitCall(node, fullCtx);

         case "identifier":
            return this._emitIdentifier(node, fullCtx);

         case "lookup":
            return this._emitLookup(node, fullCtx);

         case "fieldParam":
            return this._emitFieldParam(node);

         case "lattice":
            return this._emitLattice(node, fullCtx);

         default:
            throw new Error("Unknown AST node type in formation backend: " + node.type);
      }
   }

   _emitScalar(node) {
      const n = Number(node.value);
      if (!Number.isFinite(n)) return "0.0";
      if (Number.isInteger(n)) return `${n}.0`;
      return `${n}`;
   }

   _emitUnary(node, ctx) {
      if (node.op !== "-") {
         throw new Error(
            `[WGSLFormationBackend] Unsupported unary operator "${node.op}".`
         );
      }

      return `(-(${this._emitExpression(node.operand, ctx)}))`;
   }

   _emitVector(node, ctx) {
      const elems = node.elements.map(e => scalarf(this._emitTypedArg(e, ctx)));

      let x, y, z;
      if (elems.length === 1) {
         x = y = z = elems[0];
      } else if (elems.length === 2) {
         x = elems[0];
         y = elems[1];
         z = "0.0";
      } else if (elems.length === 3) {
         [x, y, z] = elems;
      } else {
         throw new Error(
            `[WGSLFormationBackend] vec() expected 1-3 elements, got ${elems.length}.`
         );
      }

      const expr = `vec3<f32>(${x}, ${y}, ${z})`;
      return this._applyVec3Swizzle(expr, node.swizzle);
   }

   _emitCall(node, ctx) {
      const fn = node.name;

      // idx / crd: the formation's own grid (its dim, its coord_dom), the
      // same rule as in a field. See WGSLFieldExpressionEmitter._emitGridCall.
      if (fn === "idx" || fn === "crd") {
         if (!Array.isArray(node.args) || node.args.length !== 1) {
            throw new Error(`[WGSLFormationBackend] ${fn}() expected 1 args, got ${node.args?.length ?? 0}`);
         }
         const a = vec3f(this._emitTypedArg(node.args[0], ctx));
         const size = (i) => `${Math.max(1, Number(this.formationSize?.[i] ?? 1) | 0)}.0`;
         const dim = `vec3<f32>(${size(0)}, ${size(1)}, ${size(2)})`;
         const signed = (this.program?.coordDom ?? "SIGNED") === "SIGNED";
         let expr;
         if (fn === "idx") {
            const unit = signed ? `((${a}) * 0.5 + vec3<f32>(0.5))` : `(${a})`;
            expr = `floor(${unit} * ${dim})`;
         } else {
            const unit = `(((${a}) + vec3<f32>(0.5)) / ${dim})`;
            expr = signed ? `(${unit} * 2.0 - vec3<f32>(1.0))` : unit;
         }
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      const args = node.args.map(a => this._emitTypedArg(a, ctx));

      const emitter = WGSL_FUNCTIONS_FLOAT[fn];
      let baseExpr;

      if (emitter) {
         baseExpr = emitter(node, args);
      } else {
         const exprArgs = args.map(a => vec3f(a));
         baseExpr = `${fn}(${exprArgs.join(", ")})`;
      }

      return this._applyVec3Swizzle(baseExpr, node.swizzle);
   }

   _emitUniform(name) {
      const binding = this.uniformBindings.get(name);
      if (binding && Number.isInteger(binding.index)) {
         return `(utoParams.values[${binding.index}].xyz)`;
      }

      const v = this.uniformValues.get(name);

      if (!v) {
         this._warn("uniform", `Unknown uniform $${name} in formation; using vec3(0.0).`);
         return "vec3<f32>(0.0, 0.0, 0.0)";
      }

      const [x, y, z] = v;
      return `vec3<f32>(${x ?? 0}, ${y ?? 0}, ${z ?? 0})`;
   }

   _emitIdentifier(node, ctx) {
      const name = node.name;

      if (name.startsWith('$')) {
         const uname = name.slice(1);
         const expr = this._emitUniform(uname);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (name.startsWith('&')) {
         const aliasName = name.slice(1);
         const alias = this.aliases[aliasName];

         if (!alias || !alias.ast) {
            throw new Error(`Unknown alias &${aliasName}`);
         }

         const expr = this._emitExpression(alias.ast, ctx);
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      // Lattice-body scope (P/D/R -> lattice point/offset/random parameters),
      // active only while lowering a LATT body. Spellings come from the
      // lexicon (builtinsForScope("lattice")); the WGSL names are the helper
      // function's parameters.
      if (this._latticeScope && this._latticeScope[name]) {
         return this._applyVec3Swizzle(`(${this._latticeScope[name]})`, node.swizzle);
      }

      // Formation-scope built-ins (recognition via the lexicon). `uv` is the
      // only one today; its lowering is a context-dependent vec3 wrap of the
      // stage UV source, so it stays as custom emit logic here.
      //
      // The user-facing UV is [-1,1] so it aligns with geometry placement
      // (surface span [-0.5,0.5] after the instance *0.5). The raw [0,1] source
      // is kept for field-texture lookups (see _emitLookup), which need [0,1].
      if (FORMATION_BUILTINS.has(name)) {
         const backendKey = FORMATION_BUILTINS.get(name);

         // `step` (global): a single @group(3) uniform holding the scheduler tick,
         // distinct from #A.step (a per-field uniform).
         if (backendKey === "globalStep") {
            const uName = "global_step";
            this._registerFieldUniform(uName, null, "globalStep");
            const expr = `vec3<f32>((${uName}).x, (${uName}).x, (${uName}).x)`;
            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         // `uv` / `C` (formation projection builtin). coordDom controls the
         // mapping: SIGNED (default) remaps the [0,1] cell coord to [-1,1]
         // (the historical behavior); UNIT passes [0,1] through. Absolute field
         // lookups undo this same coordDom mapping (see _coordDomToUnit) so
         // `#A[C]` lands on the matching texel regardless of coordDom.
         // A z lane (cellUVW / strata uvw) makes C.z the element's layer.
         // Without one the formation is a single layer, and C.z is that
         // layer's centre, as for a flat field: unit 0.5 (SIGNED 0.0).
         const uv = (ctx && ctx.uvExpr) || this.currentUV || "in.uv";
         const uvw = ctx && ctx.uvwExpr;
         const signed = (this.program?.coordDom ?? "SIGNED") === "SIGNED";
         const map = (c) => (signed ? `${c} * 2.0 - 1.0` : c);
         const z = uvw ? map(`${uvw}.z`) : (signed ? "0.0" : "0.5");
         const expr = `vec3<f32>(${map(`${uv}.x`)}, ${map(`${uv}.y`)}, ${z})`;
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      // Math constants (PI etc.) are declared in the WGSL registry preamble;
      // emit the name as-is. This is the only constants check in the formation
      // emitter — WGSLFieldExpressionEmitter has its own parallel one for
      // fields (verified live: `PI` here emits vec3<f32>(PI), not a dup).
      if (MATH_CONSTANTS.has(name)) {
         return this._applyVec3Swizzle(`vec3<f32>(${name})`, node.swizzle);
      }

      // Anything else is not a recognised formation expression identifier.
      // Previously this fell through and emitted the raw name, producing an
      // invalid shader silently; now it is reported.
      throw new Error(
         `[WGSLFormationBackend] Unknown identifier "${name}" in formation expression.`
      );
   }

   _registerFieldUniform(name, fieldName, prop) {
      if (!this.fieldUniformIndex.has(name)) {
         const binding = this.fieldUniforms.length;
         this.fieldUniformIndex.set(name, binding);
         this.fieldUniforms.push({ name, fieldName, prop, binding });
      }

      return this.fieldUniformIndex.get(name);
   }

   _emitFieldUniformDecls() {
      if (!this.fieldUniforms || this.fieldUniforms.length === 0) return "";

      return this.fieldUniforms.map(u => `
@group(3) @binding(${u.binding})
var<uniform> ${u.name} : vec4<f32>;`).join("\n");
   }

   _emitUserUniformDecls() {
      if (!this.uniformBindings || this.uniformBindings.size === 0) return "";
      const userUniform = this._getUserUniformBinding();
      if (!userUniform) return "";

      return /* wgsl */`
struct UtoParameters {
  values : array<vec4<f32>, ${UTO_FORMATION_PARAMETER_CAPACITY}>,
};

@group(3) @binding(${userUniform.binding})
var<uniform> utoParams : UtoParameters;
`;
   }

   _getUserUniformBinding() {
      if (!this.uniformBindings || this.uniformBindings.size === 0) return null;
      return { binding: this.fieldUniforms.length };
   }

   _emitFieldParam(node) {
      const prop = node.prop;
      const selfName = this.program.fieldName;
      const target = node.fieldName || selfName;

      if (!target) {
         this._warn("fieldParam", "fieldParam has no target field; emitting vec3(0.0).");
         return "vec3<f32>(0.0, 0.0, 0.0)";
      }

      if (prop === "dim") {
         const uName = `field_${target}_size`;
         this._registerFieldUniform(uName, target, "dim");
         const expr = `(${uName}).xyz`;
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (prop === "step") {
         const uName = `field_${target}_step`;
         this._registerFieldUniform(uName, target, "step");
         const expr = `vec3<f32>((${uName}).x, (${uName}).x, (${uName}).x)`;
         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      this._warn("fieldParam", `Unknown fieldParam prop '${prop}', emitting vec3(0).`);
      return "vec3<f32>(0.0, 0.0, 0.0)";
   }

   // ============================================================
   // LATT (formation host)
   // ============================================================
   //
   // The same lattice family fields use, lowered for the render stage. All
   // host-independent pieces are SHARED with the field host: the geometry
   // descriptors (corner enumeration/mixing), the hash/rand helpers, and the
   // blend lowering — so LATT[coord] yields bit-identical noise in a field
   // and a formation. Only this orchestration is formation-specific:
   //
   //   - coord is evaluated AT THE CALL SITE (full slot context: C, uv/uvw,
   //     lookups, uniforms), then passed into the helper as a value — no
   //     cell re-derivation, no hoisting.
   //   - the body is lowered by THIS emitter inside the helper, with the
   //     lexicon's lattice-scope symbols (P/D/R) bound to the helper params
   //     and uv/uvw forwarded so C and bare lookups resolve exactly as they
   //     would at the call site.
   _emitLattice(node, ctx) {
      const geometry = node.geometry || "RECT";
      const blend = node.blend || "QUINTIC";

      const isLattKind = node.kind === "LATT" || node.kind == null;
      const descriptor = isLattKind ? getLatticeGeometry(geometry) : null;

      if (!descriptor) {
         throw new Error(
            `[WGSLFormationBackend] Unsupported lattice construct: kind=${node.kind}, geometry=${geometry}, blend=${blend}.`
         );
      }

      const blendExpr = lattBlendExpr(blend);

      if (!this._latticeCommonEmitted) {
         this._latticeCommonEmitted = true;
         this.latticeFns.push(LATT_COMMON_HELPERS_WGSL);
      }
      if (descriptor.needsRand3D && !this._lattice3DRandEmitted) {
         this._lattice3DRandEmitted = true;
         this.latticeFns.push(LATT_RAND3D_HELPERS_WGSL);
      }

      // Coord: full slot context — C / uv / lookups resolve at the call site.
      const coordExpr = this._emitVec3Expr(node.coord, ctx);

      // Body: lowered inside the helper's scope. uv (and uvw, when the call
      // site has one) ride along as parameters so any C / bare lookup in the
      // body means the same thing it would at the call site. When the call
      // site has NO uvw lane, the body context omits it too, so C.z stays
      // the same literal 0 in both places (uvwParam is passed but unused).
      const hasUVW = Boolean(ctx?.uvwExpr);
      const bodyCtx = {
         stage: ctx?.stage ?? "vertex",
         uvExpr: "uvParam",
         uvwExpr: hasUVW ? "uvwParam" : undefined,
      };

      const latticeSymbols = {};
      for (const { dsl, backend } of builtinsForScope("lattice")) {
         latticeSymbols[dsl] = backend;
      }

      const prevScope = this._latticeScope;
      this._latticeScope = latticeSymbols;
      let bodyExpr;
      try {
         bodyExpr = this._emitVec3Expr(node.body, bodyCtx);
      } finally {
         this._latticeScope = prevScope;
      }

      // Built with a placeholder name; interned on registration (dedup),
      // mirroring the field host.
      const fnName = "__LATT_FN__";
      const bodyFn = `${fnName}_body`;

      const sig = "lattCoordIn: vec3<f32>, uvParam: vec2<f32>, uvwParam: vec3<f32>";

      const bodySrc = `
fn ${bodyFn}(
  ${LATTICE_POINT} : vec3<f32>,
  ${LATTICE_OFFSET} : vec3<f32>,
  ${LATTICE_RANDOM} : vec3<f32>,
  uvParam : vec2<f32>,
  uvwParam : vec3<f32>
) -> vec3<f32> {
  return ${bodyExpr};
}`.trim();

      const prelude = `  let lattCoord = lattCoordIn;`;

      const bodyCall = (pointExpr, randExpr) =>
         `${bodyFn}(${pointExpr}, lattCoord - ${pointExpr}, ${randExpr}, uvParam, uvwParam)`;

      const scaffoldSrc = descriptor.emitScaffold({
         fnName,
         sig,
         prelude,
         blendExpr,
         bodyCall,
      });

      const combinedSrc = `${bodySrc}\n\n${scaffoldSrc}`;
      let internedName = this._latticeSourceCache.get(combinedSrc);
      if (!internedName) {
         internedName = `_latt_${descriptor.name.toLowerCase()}_${this._latticeCount++}`;
         this.latticeFns.push(combinedSrc.replaceAll("__LATT_FN__", internedName));
         this._latticeSourceCache.set(combinedSrc, internedName);
      }

      const uvArg = ctx?.uvExpr || "in.uv";
      const uvwArg = hasUVW ? ctx.uvwExpr : "vec3<f32>(0.0)";
      const expr = `${internedName}(${coordExpr}, ${uvArg}, ${uvwArg})`;
      return this._applyVec3Swizzle(expr, node.swizzle);
   }

   /** LATT helper declarations for the wrap templates (empty when unused). */
   _emitLatticeDecls() {
      if (!this.latticeFns || this.latticeFns.length === 0) return "";
      return "\n" + this.latticeFns.join("\n\n") + "\n";
   }

   _emitRotationRadiansExpr(exprWGSL, rotationUnit = UTO_DEFAULTS.formation.rotationUnit) {
      const unit = String(rotationUnit ?? UTO_DEFAULTS.formation.rotationUnit)
         .trim()
         .replace(/^["']|["']$/g, "")
         .toUpperCase();

      if (
         unit === "TWO_PI" ||
         unit === "TAU"
      ) {
         return `(${exprWGSL})`;
      }

      if (
         unit === "SIGNED"
      ) {
         return `((${exprWGSL}) * vec3<f32>(PI))`;
      }

      if (
         unit === "UNIT"
      ) {
         return `((${exprWGSL}) * vec3<f32>(TAU))`;
      }

      throw new Error(
         `[WGSLFormationBackend] Unknown rotationUnit "${rotationUnit}".`
      );
   }

   // ============================================================
   // Lookups: #A, #A[u,v], #A[du,dv]
   // ============================================================

   // Map a domain-coordinate component (expressed in the formation's coordDom)
   // into the [0,1] unit space used for texel addressing. This mirrors the
   // field backend's WGSLProfiles._domainCoordScalarToUnitWith so that a
   // formation absolute lookup (`#A[coord]`) lands on the same texel a field
   // absolute lookup would. SIGNED (default): [-1,1] -> [0,1] via *0.5+0.5;
   // UNIT: already [0,1], pass through.
   _coordDomToUnit(expr) {
      const signed = (this.program?.coordDom ?? "SIGNED") === "SIGNED";
      return signed ? `((${expr}) * 0.5 + 0.5)` : `(${expr})`;
   }

   _emitLookup(node, ctx) {
      let field = node.fieldName;
      if (!field) {
         field = DEFAULT_FIELD_NAME;
      }

      const texName = `${field}Tex`;
      const uvExpr = ctx.uvExpr || "in.uv";
      const is3D = this._depIs3D(field);

      // sample = INTERPOLATE bilinear-filters the sampled field (rendering only).
      // 2D bare/abs lookups route through the uto_bilinear helper; 3D stays
      // nearest for now. This does NOT affect kernel field lookups.
      const interpolate =
         !is3D &&
         (this.program?.sampleFilter ?? UTO_DEFAULTS.formation.sampleFilter) === "INTERPOLATE";

      // 3D-dep texel: vec3 with the z axis. The 2D paths below are
      // kept verbatim so 2D-dep emission stays byte-identical.
      const axis3 = (coord, ax) => `clamp(
      i32(floor(clamp(${coord}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).${ax}))),
      0,
      i32(textureDimensions(${texName}).${ax} - 1u)
    )`;

      if (!node.mode || !node.coords) {
         // Bare #A on a 3D dep: the element's own position mapped into the
         // volume. With a z lane (cellUVW / strata uvw) that is its layer;
         // a single-layer formation sits at its layer's centre (unit 0.5),
         // so it reads the volume's middle plane, as a flat field does.
         if (is3D) {
            const uvw = ctx.uvwExpr;
            const zCoord = uvw ? `${uvw}.z` : FLAT_UNIT_Z;
            const xy = uvw || uvExpr;
            const expr = `textureLoad(${texName}, vec3<i32>(${axis3(`${xy}.x`, "x")}, ${axis3(`${xy}.y`, "y")}, ${axis3(zCoord, "z")}), 0).rgb`;
            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         const expr = interpolate
            ? `uto_bilinear(${texName}, vec2<f32>(${uvExpr}.x, ${uvExpr}.y))`
            : `
textureLoad(
  ${texName},
  vec2<i32>(
    clamp(
      i32(floor(clamp(${uvExpr}.x, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).x))),
      0,
      i32(textureDimensions(${texName}).x - 1u)
    ),
    clamp(
      i32(floor(clamp(${uvExpr}.y, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).y))),
      0,
      i32(textureDimensions(${texName}).y - 1u)
    )
  ),
  0
).rgb`.trim();

         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (node.mode === "abs") {
         const coords = this._emitLookupCoordExprs(node, ctx);
         // Absolute-lookup coords are domain coordinates in the formation's
         // coordDom (e.g. `C` / `uv` arrive SIGNED as [-1,1]); remap them to
         // [0,1] before quantizing, exactly as field absolute sampling does.
         // Without this, a SIGNED coord is treated as already-[0,1] and the
         // negative half collapses onto texel 0 while the positive half
         // double-steps — the row/column skipping this fixes.
         const ux = this._coordDomToUnit(coords.x);
         const uy = this._coordDomToUnit(coords.y);

         // 3D dep: honor z — the section is an authored coordinate (a constant
         // plane, a sine through the volume, a field-driven z…). An omitted z
         // is the element's own z, as in a field's absolute lookup.
         if (is3D) {
            const uz = coords.hasZ
               ? this._coordDomToUnit(coords.z)
               : (ctx.uvwExpr ? `${ctx.uvwExpr}.z` : FLAT_UNIT_Z);
            const expr = `textureLoad(${texName}, vec3<i32>(${axis3(ux, "x")}, ${axis3(uy, "y")}, ${axis3(uz, "z")}), 0).rgb`;
            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         // 2D dep: z dropped (no third axis).
         const expr = interpolate
            ? `uto_bilinear(${texName}, vec2<f32>(${ux}, ${uy}))`
            : `
textureLoad(
  ${texName},
  vec2<i32>(
    clamp(
      i32(floor(clamp(${ux}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).x))),
      0,
      i32(textureDimensions(${texName}).x - 1u)
    ),
    clamp(
      i32(floor(clamp(${uy}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).y))),
      0,
      i32(textureDimensions(${texName}).y - 1u)
    )
  ),
  0
).rgb`.trim();

         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      if (node.mode === "rel") {
         // Relative lookup, formation host. The `sample` prop selects the
         // offset's coordinate frame, echoing the field prop exactly:
         //
         //   SOURCE (default) — offsets are in the SAMPLED FIELD's texels:
         //     uv' = uv + round(d) / dim(A). #A(1,0) is "my position, one
         //     texel of A over", independent of the formation's own dim.
         //   DEST — offsets are in the FORMATION's own lattice cells:
         //     uv' = uv + round(d) * cellStep. #A(1,0) is "my neighbour
         //     element's position".
         //
         // Both anchor at this element's cell coord (the bare-lookup anchor)
         // and round to whole steps, then the usual clamped dep sampling.
         const sampleMode = this.program?.sample ?? UTO_DEFAULTS.formation.sample;
         const coords = this._emitLookupCoordExprs(node, ctx);

         if (sampleMode === "DEST") {
            const steps = this._cellSteps || { x: 1, y: 1, z: null };
            const lit = (v) => Number(v).toPrecision(8);

            if (is3D) {
               const uvw = ctx.uvwExpr;

               // A DEST z offset steps formation layers. A single-layer
               // formation has one layer, so the offset stays in it (its
               // centre), as on any axis with one cell.
               const xy = uvw || uvExpr;
               const rx = `(${xy}.x + round(${coords.x}) * ${lit(steps.x)})`;
               const ry = `(${xy}.y + round(${coords.y}) * ${lit(steps.y)})`;
               const zAnchor = uvw ? `${uvw}.z` : FLAT_UNIT_Z;
               const rz = coords.hasZ && steps.z != null
                  ? `(${zAnchor} + round(${coords.z}) * ${lit(steps.z)})`
                  : zAnchor;

               const expr = `textureLoad(${texName}, vec3<i32>(${axis3(rx, "x")}, ${axis3(ry, "y")}, ${axis3(rz, "z")}), 0).rgb`;
               return this._applyVec3Swizzle(expr, node.swizzle);
            }

            const rx = `(${uvExpr}.x + round(${coords.x}) * ${lit(steps.x)})`;
            const ry = `(${uvExpr}.y + round(${coords.y}) * ${lit(steps.y)})`;

            const expr = interpolate
               ? `uto_bilinear(${texName}, vec2<f32>(${rx}, ${ry}))`
               : `
textureLoad(
  ${texName},
  vec2<i32>(
    clamp(
      i32(floor(clamp(${rx}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).x))),
      0,
      i32(textureDimensions(${texName}).x - 1u)
    ),
    clamp(
      i32(floor(clamp(${ry}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).y))),
      0,
      i32(textureDimensions(${texName}).y - 1u)
    )
  ),
  0
).rgb`.trim();

            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         // SOURCE (default): dep-texel offsets.
         const texDim = (ax) => `f32(textureDimensions(${texName}).${ax})`;

         if (is3D) {
            const uvw = ctx.uvwExpr;
            const xy = uvw || uvExpr;
            const rx = `(${xy}.x + round(${coords.x}) / ${texDim("x")})`;
            const ry = `(${xy}.y + round(${coords.y}) / ${texDim("y")})`;

            // z anchor mirrors the bare lookup (this element's layer, or the
            // middle plane without a z lane); dz then steps texels of A.
            const zAnchor = uvw ? `${uvw}.z` : FLAT_UNIT_Z;
            const rz = coords.hasZ
               ? `(${zAnchor} + round(${coords.z}) / ${texDim("z")})`
               : zAnchor;

            const expr = `textureLoad(${texName}, vec3<i32>(${axis3(rx, "x")}, ${axis3(ry, "y")}, ${axis3(rz, "z")}), 0).rgb`;
            return this._applyVec3Swizzle(expr, node.swizzle);
         }

         // 2D dep: z offset dropped (no third axis), like field rel lookups.
         const rx = `(${uvExpr}.x + round(${coords.x}) / ${texDim("x")})`;
         const ry = `(${uvExpr}.y + round(${coords.y}) / ${texDim("y")})`;

         const expr = interpolate
            ? `uto_bilinear(${texName}, vec2<f32>(${rx}, ${ry}))`
            : `
textureLoad(
  ${texName},
  vec2<i32>(
    clamp(
      i32(floor(clamp(${rx}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).x))),
      0,
      i32(textureDimensions(${texName}).x - 1u)
    ),
    clamp(
      i32(floor(clamp(${ry}, 0.0, 0.999999)
                * f32(textureDimensions(${texName}).y))),
      0,
      i32(textureDimensions(${texName}).y - 1u)
    )
  ),
  0
).rgb`.trim();

         return this._applyVec3Swizzle(expr, node.swizzle);
      }

      throw new Error("Unsupported lookup mode in formations: " + node.mode);
   }

   // ============================================================
   // WGSL TEMPLATES
   // ============================================================

   // -------- SURFACE SHADER ------------------------------------

   _wrapAsSurfaceShader({
      posExprWGSL,
      rotExprWGSL,
      sclExprWGSL,
      dispExprWGSL,
      colorExprWGSL,
      fieldDeps,
      layers = 1,
   }) {
      // Strata: dim.z > 1 renders one instanced sheet per z layer. Each sheet
      // gets its own cell-coord z lane (w), so slot expressions displace and
      // color every layer independently. layers == 1 emits none of this.
      const layerCount = Math.max(1, layers | 0);
      const layered = layerCount > 1;

      // fieldDeps already includes #default (injected in the constructor).
      const textureDecls = fieldDeps
         .map((dep, i) => `
@group(2) @binding(${i})
var ${dep}Tex : ${this._depIs3D(dep) ? "texture_3d" : "texture_2d"}<f32>;`)
         .join("\n");

      const fieldUniformDecls = this._emitFieldUniformDecls();
      const userUniformDecls = this._emitUserUniformDecls();

      // shade = SMOOTH computes interpolated per-vertex normals from the
      // displaced surface; FACE (default) keeps the faceted screen-derivative
      // normal. The mesh uv spacing (1/cols in u, 1/rows in v) is a compile-time
      // constant, baked in as the normal central-difference step.
      const smooth = (this.program?.shade ?? UTO_DEFAULTS.formation.shade) === "SMOOTH";
      const rows = Math.max(2, Number(this.formationSize?.[0] ?? 1) | 0);
      const cols = Math.max(2, Number(this.formationSize?.[1] ?? 1) | 0);
      const duLit = (1 / cols).toPrecision(8); // u step = 1/cols
      const dvLit = (1 / rows).toPrecision(8); // v step = 1/rows

      // Bilinear helper injected when sample = INTERPOLATE (rendering only).
      const interpolate = (this.program?.sampleFilter ?? UTO_DEFAULTS.formation.sampleFilter) === "INTERPOLATE";
      const bilinearHelper = interpolate ? UTO_BILINEAR_HELPER : "";

      return /* wgsl */`
${WGSL_PREAMBLE_FLOAT}

struct Camera {
  viewProj       : mat4x4<f32>,

  viewDir        : vec3<f32>,
  perspective    : f32,

  lightDir       : vec3<f32>,
  _pad1          : f32,

  doubleSided    : f32,
  eyeX           : f32,
  eyeY           : f32,
  eyeZ           : f32,

  ambientColor   : vec3<f32>,
  _pad3          : f32,

  diffuseColor   : vec3<f32>,
  _pad4          : f32,

  // Camera near/far, from the viewport's proj prop. Needed ONLY to
  // linearize depth under perspective (see uto_depth01). These land in the
  // buffer's existing tail padding — the struct was 144 bytes in a 160-byte
  // allocation — so nothing resizes.
  near           : f32,
  far            : f32,
  _pad5          : vec2<f32>,
};

struct PlaneParams {
  pos : vec3<f32>,
  _p0 : f32,
  rot : vec3<f32>,
  _p1 : f32,
  scl : vec3<f32>,
  _p2 : f32,
};

@group(0) @binding(0)
var<uniform> camera : Camera;

// Normalized linear depth in [0,1] across the camera's near..far, written to
// the alpha channel of every formation fragment.
//
// Under ORTHO the rasterizer already interpolates a linear normalized depth
// into position.z, so it is used as-is. Under PERSPECTIVE position.z is
// hyperbolic; position.w is 1/clip.w and clip.w is the positive view-axis
// distance (the projection matrix sets m[11] = -1), so 1/position.w recovers
// the linear distance, which is then normalized by hand.
fn uto_depth01(fragCoord : vec4<f32>) -> f32 {
  if (camera.perspective > 0.5) {
    let viewDist = 1.0 / fragCoord.w;
    return clamp(
      (viewDist - camera.near) / max(camera.far - camera.near, 1e-6),
      0.0,
      1.0
    );
  }
  return clamp(fragCoord.z, 0.0, 1.0);
}

@group(1) @binding(0)
var<uniform> plane : PlaneParams;

${textureDecls}
${bilinearHelper}${this._emitLatticeDecls()}
${fieldUniformDecls}

${userUniformDecls}

struct VSOut {
  @builtin(position) position : vec4<f32>,
  @location(0) uv      : vec2<f32>,
  @location(1) worldPos: vec3<f32>,${smooth ? "\n  @location(2) normal  : vec3<f32>," : ""}${layered ? "\n  @location(3) w       : f32," : ""}
};

fn mat4_from_trs(pos: vec3<f32>, rot: vec3<f32>, scl: vec3<f32>) -> mat4x4<f32> {
  let sx = scl.x;
  let sy = scl.y;
  let sz = scl.z;

  let cx = cos(rot.x);
  let sx_ = sin(rot.x);
  let cy = cos(rot.y);
  let sy_ = sin(rot.y);
  let cz = cos(rot.z);
  let sz_ = sin(rot.z);

  let r00 = cz * cy;
  let r01 = cz * sy_ * sx_ - sz_ * cx;
  let r02 = cz * sy_ * cx + sz_ * sx_;

  let r10 = sz_ * cy;
  let r11 = sz_ * sy_ * sx_ + cz * cx;
  let r12 = sz_ * sy_ * cx - cz * sx_;

  let r20 = -sy_;
  let r21 = cy * sx_;
  let r22 = cy * cx;

  return mat4x4<f32>(
    vec4<f32>(r00 * sx, r10 * sx, r20 * sx, 0.0),
    vec4<f32>(r01 * sy, r11 * sy, r21 * sy, 0.0),
    vec4<f32>(r02 * sz, r12 * sz, r22 * sz, 0.0),
    vec4<f32>(pos.x, pos.y, pos.z, 1.0),
  );
}

${layered ? `const LAYERS : u32 = ${layerCount}u;
` : ""}
fn displace_at(uvParam: vec2<f32>${layered ? ", w: f32" : ""}) -> vec3<f32> {
  let uv   = uvParam;
  let uvIn = uvParam;${layered ? `
  let uvw  = vec3<f32>(uvParam, w);` : ""}
  return ${dispExprWGSL};
}

@vertex
fn vs(
  @location(0) localPos : vec3<f32>,
  @location(1) uvIn     : vec2<f32>${layered ? `,
  @builtin(instance_index) layer : u32` : ""}
) -> VSOut {
${layered ? `  // Stratum coordinate: sheet k of LAYERS, centred in its layer. This is
  // the z lane of the cell coord (C.z after the coordDom map), so each
  // instanced sheet displaces and samples independently.
  let w   = (f32(layer) + 0.5) / f32(LAYERS);
  let uvw = vec3<f32>(uvIn, w);

` : ""}  var pos = ${posExprWGSL};
  let rot = ${rotExprWGSL};
  let scl = ${sclExprWGSL};

  let model = mat4_from_trs(pos, rot, scl);

  let uv = uvIn;
  // Absolute placement: disp IS the vertex position, 1:1 in domain coords on
  // all three axes (SIGNED spans [-1,1], UNIT [0,1] — same box as instances).
  // Default disp = C is the flat plane spanning the domain.
  var displaced = displace_at(uv${layered ? ", w" : ""});

  let worldPos4 = model * vec4<f32>(displaced, 1.0);
  var out : VSOut;
  out.position = camera.viewProj * worldPos4;
  out.uv       = uvIn;
  out.worldPos = worldPos4.xyz;${layered ? "\n  out.w        = w;" : ""}
${smooth ? `
  // Analytic world-space normal from neighbouring grid samples. The mesh uv
  // spacing (1/cols in u, 1/rows in v) is baked in at compile time. Sample the
  // displaced surface at uv+du / uv+dv, transform to world via the same model
  // matrix, and cross the tangents. The fragment renormalizes; sign is resolved
  // there (toward viewer / front_facing) as for FACE.
  let n_du = ${duLit};
  let n_dv = ${dvLit};
  let n_pU = displace_at(uv + vec2<f32>(n_du, 0.0)${layered ? ", w" : ""});
  let n_pV = displace_at(uv + vec2<f32>(0.0, n_dv)${layered ? ", w" : ""});
  let n_wU = (model * vec4<f32>(n_pU, 1.0)).xyz;
  let n_wV = (model * vec4<f32>(n_pV, 1.0)).xyz;
  out.normal = cross(n_wU - worldPos4.xyz, n_wV - worldPos4.xyz);
` : ""}
  return out;
}

@fragment
fn fs(
  in: VSOut,
  @builtin(front_facing) isFront : bool
) -> @location(0) vec4<f32> {
${layered ? `  // Per-layer cell coord for fragment-stage expressions (color): C.z and
  // bare 3D-dep lookups resolve to this sheet's layer.
  let uvw = vec3<f32>(in.uv, in.w);
` : ""}
  let baseColor = ${colorExprWGSL};

${smooth ? `  var N = normalize(in.normal);` : `  let dpx = dpdx(in.worldPos);
  let dpy = dpdy(in.worldPos);
  var N   = normalize(cross(dpx, dpy));`}

  // Normal sign is resolved identically here and in the instance shader so a
  // given light_dir lights both consistently. When double-sided (default) the
  // normal is oriented toward the viewer, which is winding-independent — unlike
  // front_facing, which the surface and instance geometry builders disagree on.
  if (camera.doubleSided > 0.5) {
    // Orient the normal toward the viewer. Under perspective the view
    // direction varies per fragment (eye - worldPos); under orthographic the
    // rays are parallel, so a constant viewDir is used instead. Using the
    // constant direction everywhere makes off-centre geometry flip its whole
    // surface at once as the camera crosses the midpoint of an axis.
    let V = select(camera.viewDir,
                   vec3<f32>(camera.eyeX, camera.eyeY, camera.eyeZ) - in.worldPos,
                   camera.perspective > 0.5);
    if (dot(N, V) < 0.0) { N = -N; }
  } else if (!isFront) {
    N = -N;
  }

  let L = normalize(-camera.lightDir);
  let ndotl = max(dot(N, L), 0.0);

  // Non-physical, multiplicative model: intensity lives in the colour
  // magnitudes (fill = ambientColor, light = diffuseColor).
  let lightingRGB = camera.ambientColor + camera.diffuseColor * ndotl;

  return vec4<f32>(baseColor.rgb * lightingRGB, uto_depth01(in.position));
}
`;
   }

   _wrapAsDependencyFreeLabelTransformShader({
      posExprWGSL,
      rotExprWGSL,
      sclExprWGSL,
   }) {
      return /* wgsl */`
${WGSL_PREAMBLE_FLOAT}

struct LabelParams {
  viewProj : mat4x4<f32>,
  pos      : vec4<f32>,
  rot      : vec4<f32>,
  scl      : vec4<f32>,
  anchor   : vec4<f32>,
  size     : vec4<f32>,
  glyph    : vec4<f32>,
  offset   : vec4<f32>,
  bg       : vec4<f32>,
  fg       : vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params : LabelParams;
@group(0) @binding(1)
var glyphSampler : sampler;
@group(0) @binding(2)
var glyphAtlas : texture_2d<f32>;
${this._emitLatticeDecls()}

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

fn mat3_from_euler(rot: vec3<f32>) -> mat3x3<f32> {
  let cx = cos(rot.x);
  let sx = sin(rot.x);
  let cy = cos(rot.y);
  let sy = sin(rot.y);
  let cz = cos(rot.z);
  let sz = sin(rot.z);

  let r00 = cz * cy;
  let r01 = cz * sy * sx - sz * cx;
  let r02 = cz * sy * cx + sz * sx;

  let r10 = sz * cy;
  let r11 = sz * sy * sx + cz * cx;
  let r12 = sz * sy * cx - cz * sx;

  let r20 = -sy;
  let r21 = cy * sx;
  let r22 = cy * cx;

  return mat3x3<f32>(
    vec3<f32>(r00, r10, r20),
    vec3<f32>(r01, r11, r21),
    vec3<f32>(r02, r12, r22),
  );
}

@vertex
fn vs_main(@location(0) localPos : vec2<f32>) -> VSOut {
  let labelUV = vec2<f32>(0.0, 1.0);
  let gPos = ${posExprWGSL};
  let gRot = ${rotExprWGSL};
  let gScl = ${sclExprWGSL};
  let rot = mat3_from_euler(gRot);
  let anchor = params.anchor.xyz * gScl;
  let local = anchor + params.offset.xyz + vec3<f32>(localPos * params.size.xy, 0.0);
  let world = gPos + rot * local;

  var out : VSOut;
  out.pos = params.viewProj * vec4<f32>(world, 1.0);
  out.uv = params.glyph.xy + vec2<f32>(localPos.x, 1.0 - localPos.y) * params.glyph.zw;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  if (params.glyph.z > 0.0 && params.glyph.w > 0.0) {
    let mask = step(0.5, textureSample(glyphAtlas, glyphSampler, in.uv).r);
    return vec4<f32>(mix(params.bg.rgb, params.fg.rgb, mask), 1.0);
  }
  return vec4<f32>(params.bg.rgb, 1.0);
}
`;
   }

   // -------- INSTANCE SHADER -----------------------------------

   _wrapAsInstanceShader({
      instanceSize,
      primitive,
      posExprWGSL,
      rotExprWGSL,
      sclExprWGSL,
      instPosExprWGSL,
      instRotExprWGSL,
      instSclExprWGSL,
      instPivExprWGSL,
      instColorExprWGSL,
      fieldDeps,
   }) {

      // fieldDeps already includes #default (injected in the constructor).
      const [sx, sy, sz] = Array.isArray(instanceSize)
         ? instanceSize.map(v => Math.max(1, v | 0))
         : [1, 1, 1];

      // Emit the per-instance 3D cell coord when the lattice is
      // volumetric OR a dep is a volume (must match emit3DCell in
      // _buildInstanceKernel, which gates the slot contexts' uvwExpr).
      // Kept off for the 2D-lattice + 2D-dep case (2D kernels stay unchanged).
      const cellUVWDecl = (sz > 1 || (fieldDeps || []).some((d) => this._depIs3D(d)))
         ? `
  // Per-instance cell coord INCLUDING z: a volumetric instance lattice maps
  // to the matching voxel of a 3D field dep (bare #vol). #vol[u,v,z] overrides.
  let cellUVW = vec3<f32>(
    cellUV.x,
    cellUV.y,
    (f32(ijk.z) + 0.5) / f32(INSTANCE_SIZE.z)
  );`
         : "";

      const textureDecls = (fieldDeps || [])
         .map((dep, i) => `
@group(2) @binding(${i})
var ${dep}Tex : ${this._depIs3D(dep) ? "texture_3d" : "texture_2d"}<f32>;`)
         .join("\n");

      const fieldUniformDecls = this._emitFieldUniformDecls();
      const userUniformDecls = this._emitUserUniformDecls();

      // Bilinear helper injected when sample = INTERPOLATE (rendering only).
      const interpolate = (this.program?.sampleFilter ?? UTO_DEFAULTS.formation.sampleFilter) === "INTERPOLATE";
      const bilinearHelper = interpolate ? UTO_BILINEAR_HELPER : "";

      return /* wgsl */`
${WGSL_PREAMBLE_FLOAT}

struct Camera {
  viewProj       : mat4x4<f32>,

  viewDir        : vec3<f32>,
  perspective    : f32,

  lightDir       : vec3<f32>,
  _pad1          : f32,

  doubleSided    : f32,
  eyeX           : f32,
  eyeY           : f32,
  eyeZ           : f32,

  ambientColor   : vec3<f32>,
  _pad3          : f32,

  diffuseColor   : vec3<f32>,
  _pad4          : f32,

  // Camera near/far, from the viewport's proj prop. Needed ONLY to
  // linearize depth under perspective (see uto_depth01). These land in the
  // buffer's existing tail padding — the struct was 144 bytes in a 160-byte
  // allocation — so nothing resizes.
  near           : f32,
  far            : f32,
  _pad5          : vec2<f32>,
};

struct InstanceParams {
  pos : vec3<f32>,
  _p0 : f32,
  rot : vec3<f32>,
  _p1 : f32,
  scl : vec3<f32>,
  _p2 : f32,
};

@group(0) @binding(0)
var<uniform> camera : Camera;

// Normalized linear depth in [0,1] across the camera's near..far, written to
// the alpha channel of every formation fragment.
//
// Under ORTHO the rasterizer already interpolates a linear normalized depth
// into position.z, so it is used as-is. Under PERSPECTIVE position.z is
// hyperbolic; position.w is 1/clip.w and clip.w is the positive view-axis
// distance (the projection matrix sets m[11] = -1), so 1/position.w recovers
// the linear distance, which is then normalized by hand.
fn uto_depth01(fragCoord : vec4<f32>) -> f32 {
  if (camera.perspective > 0.5) {
    let viewDist = 1.0 / fragCoord.w;
    return clamp(
      (viewDist - camera.near) / max(camera.far - camera.near, 1e-6),
      0.0,
      1.0
    );
  }
  return clamp(fragCoord.z, 0.0, 1.0);
}

@group(1) @binding(0)
var<uniform> instParams : InstanceParams;

${textureDecls}
${bilinearHelper}${this._emitLatticeDecls()}
${fieldUniformDecls}

${userUniformDecls}

fn mat4_from_trs(pos: vec3<f32>, rot: vec3<f32>, scl: vec3<f32>) -> mat4x4<f32> {
  let sx = scl.x;
  let sy = scl.y;
  let sz = scl.z;

  let cx = cos(rot.x);
  let sx_ = sin(rot.x);
  let cy = cos(rot.y);
  let sy_ = sin(rot.y);
  let cz = cos(rot.z);
  let sz_ = sin(rot.z);

  let r00 = cz * cy;
  let r01 = cz * sy_ * sx_ - sz_ * cx;
  let r02 = cz * sy_ * cx + sz_ * sx_;

  let r10 = sz_ * cy;
  let r11 = sz_ * sy_ * sx_ + cz * cx;
  let r12 = sz_ * sy_ * cx - cz * sx_;

  let r20 = -sy_;
  let r21 = cy * sx_;
  let r22 = cy * cx;

  return mat4x4<f32>(
    vec4<f32>(r00 * sx, r10 * sx, r20 * sx, 0.0),
    vec4<f32>(r01 * sy, r11 * sy, r21 * sy, 0.0),
    vec4<f32>(r02 * sz, r12 * sz, r22 * sz, 0.0),
    vec4<f32>(pos.x, pos.y, pos.z, 1.0),
  );
}

const INSTANCE_SIZE : vec3<u32> = vec3<u32>(${sx}u, ${sy}u, ${sz}u);
const DOMAIN_SPAN : f32 = ${(this.program?.coordDom ?? "SIGNED") === "SIGNED" ? "2.0" : "1.0"};

// Default primitive size = one lattice cell of the domain box: span / dims.
// DOMAIN_SPAN is the coordDom extent (SIGNED [-1,1] -> 2, UNIT [0,1] -> 1),
// so a full lattice of default-scale primitives tiles the box exactly in
// either domain.
fn primitive_local(localPos: vec3<f32>, dimsXY: vec2<f32>) -> vec3<f32> {
  let maxDim = max(dimsXY.x, dimsXY.y);
  let scale  = DOMAIN_SPAN / max(maxDim, 1.0);
  return localPos * vec3<f32>(scale, scale, scale);
}

fn instanceCoords(i: u32, dims: vec3<u32>) -> vec3<u32> {
  let sx = dims.x;
  let sy = dims.y;
  let sxsy = sx * sy;
  let iz = i / sxsy;
  let rem = i - iz * sxsy;
  let iy = rem / sx;
  let ix = rem - iy * sx;
  return vec3<u32>(ix, iy, iz);
}

struct VSOut {
  @builtin(position) position : vec4<f32>,
  @location(0) uv       : vec2<f32>,
  @location(1) color    : vec3<f32>,
  @location(2) worldPos : vec3<f32>,
  @location(3) worldNrm : vec3<f32>,
};

@vertex
fn vs(
  @location(0) localPos    : vec3<f32>,
  @location(1) localNormal : vec3<f32>,
  @location(2) uvIn        : vec2<f32>,
  @builtin(instance_index) instIndex : u32
) -> VSOut {

  let ijk    = instanceCoords(instIndex, INSTANCE_SIZE);
  let dimsXY = vec2<f32>(f32(INSTANCE_SIZE.x), f32(INSTANCE_SIZE.y));
  let cellXY = vec2<f32>(f32(ijk.x), f32(ijk.y));

  let cellUV = vec2<f32>(
    (cellXY.x + 0.5) / dimsXY.x,
    (cellXY.y + 0.5) / dimsXY.y
  );${cellUVWDecl}

  // Pivot in native primitive space: shift before primitive_local so the pivot
  // scales with the geometry. Rotation/scale then centre on this point, which
  // lands at instPos.
  let instPiv : vec3<f32> = ${instPivExprWGSL};
  let primLocal = primitive_local(localPos - instPiv, dimsXY);

  // Absolute placement: i_pos IS the instance position, 1:1 in domain coords
  // on all three axes (SIGNED spans [-1,1], UNIT [0,1] — same box as the
  // surface disp slot). Default i_pos = C lays the lattice across the domain.
  let instPos : vec3<f32> = ${instPosExprWGSL};

  let instRot   : vec3<f32> = ${instRotExprWGSL};
  let instScale : vec3<f32> = ${instSclExprWGSL};

  let modelInst = mat4_from_trs(instPos, instRot, instScale);

  var gPos = ${posExprWGSL};
  let gRot = ${rotExprWGSL};
  var gScl = ${sclExprWGSL};

  let modelGlobal = mat4_from_trs(gPos, gRot, gScl);
  let model = modelGlobal * modelInst;

  let worldPos4 = model * vec4<f32>(primLocal, 1.0);

  let rotInst = mat4_from_trs(
    vec3<f32>(0.0),
    instRot,
    vec3<f32>(1.0)
  );

  let rotGlobal = mat4_from_trs(
    vec3<f32>(0.0),
    gRot,
    vec3<f32>(1.0)
  );

  let rot = rotGlobal * rotInst;
  let worldNrm = normalize((rot * vec4<f32>(localNormal, 0.0)).xyz);

  let rgb : vec3<f32> = ${instColorExprWGSL};

  var out : VSOut;
  out.position = camera.viewProj * worldPos4;
  out.uv       = uvIn;
  out.color    = rgb;
  out.worldPos = worldPos4.xyz;
  out.worldNrm = worldNrm;
  return out;
}

@fragment
fn fs(
  in : VSOut,
  @builtin(front_facing) isFront : bool
) -> @location(0) vec4<f32> {

  var N = normalize(in.worldNrm);

  // Normal sign is resolved identically here and in the surface shader so a
  // given light_dir lights both consistently. When double-sided (default) the
  // normal is oriented toward the viewer, which is winding-independent — unlike
  // front_facing, which the surface and instance geometry builders disagree on.
  if (camera.doubleSided > 0.5) {
    // Orient the normal toward the viewer. Under perspective the view
    // direction varies per fragment (eye - worldPos); under orthographic the
    // rays are parallel, so a constant viewDir is used instead. Using the
    // constant direction everywhere makes off-centre geometry flip its whole
    // surface at once as the camera crosses the midpoint of an axis.
    let V = select(camera.viewDir,
                   vec3<f32>(camera.eyeX, camera.eyeY, camera.eyeZ) - in.worldPos,
                   camera.perspective > 0.5);
    if (dot(N, V) < 0.0) { N = -N; }
  } else if (!isFront) {
    N = -N;
  }

  let L = normalize(-camera.lightDir);
  let ndotl = max(dot(N, L), 0.0);

  // Non-physical, multiplicative model: intensity lives in the colour
  // magnitudes (fill = ambientColor, light = diffuseColor).
  let litColor = in.color * (camera.ambientColor + camera.diffuseColor * ndotl);

  return vec4<f32>(litColor, uto_depth01(in.position));
}
`;
   }
}
