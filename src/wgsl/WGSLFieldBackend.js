/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ============================================================
// WGSLFieldBackend
// ============================================================
//
// Orchestrator for field compilation. Drives the pipeline:
//
//   1. Build binding layout from program dependencies and viewports.
//   2. Construct expression emitter and reducer emitter, wire them.
//   3. Emit set/run expressions via the expression emitter.
//      (Reducers/lattices populate helper-function collections during this.)
//   4. Assemble final kernel: preamble + helpers + bindings + main.
//
// Public interface preserved from previous monolithic implementation:
//
//   WGSLFieldBackend.compile({ program, uniforms, mode, domain, scale })
//
// Returns { code, bindingLayout, dependencies, viewportDependencies,
//           workgroupSizeX, workgroupSizeY }.
//
// What this file does NOT do:
//   - Emit expressions (delegated to WGSLFieldExpressionEmitter).
//   - Emit reducer/lattice helpers (delegated to WGSLFieldReducerEmitter).
//   - Define type representation (delegated to WGSLProfiles).
//
// Behavior is preserved byte-for-byte from the pre-split implementation.

import {
   FloatFieldProfile,
   IntFieldProfile,
} from "./WGSLProfiles.js";

const UTO_FIELD_PARAMETER_CAPACITY = 32;

import {
   WGSLFieldExpressionEmitter,
} from "./WGSLFieldExpressionEmitter.js";

import {
   WGSLFieldReducerEmitter,
} from "./WGSLFieldReducerEmitter.js";

import { enumConstants } from "../lang/lexiconQueries.js";


// Enum value sets sourced from the canonical lexicon.
const FIELD_MODE = enumConstants("arith");
const FIELD_DOMAIN = enumConstants("stateDom");
const FIELD_BOUND = enumConstants("bound");

/**
 * `_uto_load0_<shape>`: a texel read for bound = ZERO. Outside the field it
 * is 0 on any axis with more than one cell; WGSL does not promise that from
 * an out-of-bounds textureLoad, which may return any texel. On an axis with
 * one cell every index is that cell — the same rule as reducer windows, and
 * what WRAP and CLAMP already do there. `shape` is "2f", "2i" or "3f".
 */
function zeroLoadHelper(shape) {
   const n = shape[0];
   const type = shape[1] === "i" ? "i32" : "f32";
   const v = `vec${n}<i32>`;
   return `fn _uto_load0_${shape}(t: texture_${n}d<${type}>, c: ${v}) -> vec4<${type}> {
  let d = ${v}(textureDimensions(t));
  if (any(((c < ${v}(0)) | (c >= d)) & (d > ${v}(1)))) { return vec4<${type}>(0); }
  return textureLoad(t, clamp(c, ${v}(0), d - ${v}(1)), 0);
}`;
}
const FIELD_SAMPLE = enumConstants("sample");


function assertMode(mode) {
   if (mode !== FIELD_MODE.FLOAT && mode !== FIELD_MODE.INT) {
      throw new Error(
         `[WGSLFieldBackend] Invalid mode "${mode}". Expected "FLOAT" or "INT".`
      );
   }
   return mode;
}

function assertDomain(domain, label = "domain") {

   if (
      domain !== FIELD_DOMAIN.UNIT &&
      domain !== FIELD_DOMAIN.SIGNED &&
      domain !== FIELD_DOMAIN.REAL
   ) {
      throw new Error(
         `[WGSLFieldBackend] Invalid ${label} "${domain}". Expected "UNIT", "SIGNED", or "REAL".`
      );
   }
   return domain;
}

function assertBound(bound) {
   if (bound !== FIELD_BOUND.WRAP && bound !== FIELD_BOUND.CLAMP && bound !== FIELD_BOUND.ZERO) {
      throw new Error(
         `[WGSLFieldBackend] Invalid bound "${bound}". Expected "WRAP", "CLAMP", or "ZERO".`
      );
   }
   return bound;
}

function assertSample(sample) {
   if (sample !== FIELD_SAMPLE.SOURCE && sample !== FIELD_SAMPLE.DEST) {
      throw new Error(
         `[WGSLFieldBackend] Invalid sample "${sample}". Expected "SOURCE" or "DEST".`
      );
   }
   return sample;
}

function assertScale(scale) {
   const n = Number(scale);
   if (!Number.isFinite(n) || n <= 0) {
      throw new Error(`[WGSLFieldBackend] Invalid scale "${scale}".`);
   }
   return Math.floor(n);
}

const FIELD_STORE = enumConstants("store");

function assertStore(store, mode) {
   if (store !== FIELD_STORE.F32 && store !== FIELD_STORE.F16 && store !== FIELD_STORE.U8) {
      throw new Error(
         `[WGSLFieldBackend] Invalid store "${store}". Expected "F32", "F16", or "U8".`
      );
   }
   // Last line of defense — Field._applyStoreContainment demotes upstream.
   if (mode === FIELD_MODE.INT && store !== FIELD_STORE.F32) {
      throw new Error(
         `[WGSLFieldBackend] INT mode requires store F32 (got "${store}").`
      );
   }
   return store;
}

// Per-channel comparison tolerance (CMP_EPS) for eql/lrg/sml. Field normalizes
// it upstream; this defaults + clamps for direct/headless callers.
const DEFAULT_EPS = [0.0001, 0.0001, 0.0001];
function normalizeEps(eps) {
   if (!Array.isArray(eps)) {
      const n = Number(eps);
      if (Number.isFinite(n) && n >= 0) return [n, n, n];
      return [...DEFAULT_EPS];
   }
   return [0, 1, 2].map((i) =>
      Number.isFinite(eps[i]) && eps[i] >= 0 ? eps[i] : DEFAULT_EPS[i]
   );
}

function createFieldProfile({ mode, store, stateDom, coordDom, bound, sample, scale, eps, is3D }) {
   assertMode(mode);
   assertStore(store, mode);
   assertDomain(stateDom, "stateDom");
   assertDomain(coordDom, "coordDom");
   assertBound(bound);
   assertSample(sample);

   if (is3D && mode === FIELD_MODE.INT) {
      // Last line of defense — Field._applyIntModeContainment demotes upstream.
      throw new Error(`[WGSLFieldBackend] 3D fields are FLOAT-only (got mode INT).`);
   }

   if (mode === FIELD_MODE.FLOAT) {
      return new FloatFieldProfile({ stateDom, coordDom, bound, sample, scale, store, eps, is3D });
   }

   if (mode === FIELD_MODE.INT) {
      return new IntFieldProfile({ stateDom, coordDom, bound, sample, scale, eps });
   }

   throw new Error(`[WGSLFieldBackend] Unreachable mode "${mode}".`);
}


export class WGSLFieldBackend {
   /**
    * compile() accepts the new policy options (stateDom, coordDom, bound,
    * sample) and the older `domain` option. When `domain` is
    * provided alone, both stateDom and coordDom default to it. Defaults:
    *   stateDom: SIGNED
    *   coordDom: SIGNED
    *   bound:    WRAP
    *   sample:   SRC
    *
    * The `domain = UNIT` default is kept when callers pass `domain` and no
    * other options.
    */
   static compile({
      program,
      uniforms,
      uniformBindings,
      mode = FIELD_MODE.FLOAT,
      store = FIELD_STORE.F32,
      domain = FIELD_DOMAIN.UNIT,
      stateDom,
      coordDom,
      bound = FIELD_BOUND.WRAP,
      sample = FIELD_SAMPLE.SOURCE,
      scale = 65536,
      eps,
      depth = 1,
   }) {

      const backend = new WGSLFieldBackend(program, uniforms, {
         mode,
         store,
         domain,
         stateDom,
         coordDom,
         bound,
         sample,
         scale,
         eps,
         depth,
         uniformBindings,
      });

      return backend._buildKernel();
   }

   constructor(program, uniformRecords = [], options = {}) {
      this.program = program;

      this.mode = assertMode(options.mode);

      // Legacy: `options.domain` populates both stateDom and coordDom
      // when explicit values aren't provided.
      const legacyDomain = options.domain;
      this.stateDom = assertDomain(
         options.stateDom ?? legacyDomain,
         "stateDom"
      );
      this.coordDom = assertDomain(
         options.coordDom ?? legacyDomain,
         "coordDom"
      );
      this.bound = assertBound(options.bound ?? FIELD_BOUND.WRAP);
      this.sample = assertSample(options.sample ?? FIELD_SAMPLE.SOURCE);
      this.scale = assertScale(options.scale ?? 65536);
      this.store = assertStore(options.store ?? FIELD_STORE.F32, this.mode);
      this.eps = normalizeEps(options.eps);

      // depth > 1 = volume kernel.
      const depth = Number(options.depth ?? 1);
      this.is3D = Number.isFinite(depth) && depth > 1;

      // Legacy alias.
      this.domain = this.stateDom;

      this.profile = createFieldProfile({
         mode: this.mode,
         store: this.store,
         stateDom: this.stateDom,
         coordDom: this.coordDom,
         bound: this.bound,
         sample: this.sample,
         scale: this.scale,
         eps: this.eps,
         is3D: this.is3D,
      });

      

      if (this.profile.mode !== this.mode) {
         throw new Error(
            `[WGSLFieldBackend] Profile mode mismatch: backend=${this.mode}, profile=${this.profile.mode}.`
         );
      }

      this.preamble = this.profile.preamble;

      this.uniformValues = new Map();

      for (const rec of uniformRecords || []) {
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

      this.setAST = program.set?.ast;
      this.runAST = program.run?.ast;

      this.depNames = program.dependencies || [];
      this.usesSelf = Boolean(program.usesSelf);

      this.viewportNames = program.viewportNames || [];

      this.bindingLayout = null;

      // Emitters are constructed during _buildKernel, after the binding
      // layout is known (the expression emitter reads dep policies from it).
      this.expressions = null;
      this.reducers = null;
   }

   _buildKernel() {
      // Viewport-into-field stays 2D-only for now
      // (viewport textures are 2D render targets; the per-slice semantics
      // of sampling one into a volume are undecided — refuse loudly).
      if (this.is3D && (this.viewportNames?.length ?? 0) > 0) {
         throw new Error(
            `[WGSLFieldBackend] Viewport sampling (^${this.viewportNames[0]}) is not supported in 3D fields yet.`
         );
      }

      // 1. Binding layout first.
      this.bindingLayout = this._makeBindingLayout();

      // 2. Construct emitters and wire them.
      this.expressions = new WGSLFieldExpressionEmitter({
         profile: this.profile,
         program: this.program,
         uniformValues: this.uniformValues,
         uniformBindings: this.uniformBindings,
         bindingLayout: this.bindingLayout,
      });

      this.reducers = new WGSLFieldReducerEmitter({
         profile: this.profile,
         program: this.program,
      });

      this.expressions.setReducerEmitter(this.reducers);
      this.reducers.setExpressionEmitter(this.expressions);

      // 3. Emit expressions. This is where reducers populate reducerFns.
      const setExpr = this.expressions.emitValueVec3(this.setAST);
      const runExpr = this.expressions.emitValueVec3(this.runAST);

      // 4. Aliases (currently macro-expanded, so no decls).
      const aliasDecls = this._emitAliasDeclarations();

      // 5. Collect generated helper functions.
      const reducerDecls =
         this.reducers.reducerFns.length
            ? "\n" + this.reducers.reducerFns.join("\n\n") + "\n"
            : "";

      const latticeDecls =
         this.reducers.latticeFns.length
            ? "\n" + this.reducers.latticeFns.join("\n\n") + "\n"
            : "";

      // Guarded loads for bound = ZERO (WGSLFieldExpressionEmitter.loadTexel),
      // only those this kernel uses. Module scope, so order does not matter.
      const zeroLoadDecls = [...this.expressions.zeroLoads].sort().map(zeroLoadHelper).join("\n\n");

      // 6. Wrap kernel.
      const code = this._wrapAsKernel({
         setExpr,
         runExpr,
         aliasDecls,
         reducerDecls: zeroLoadDecls ? `\n${zeroLoadDecls}\n${reducerDecls}` : reducerDecls,
         latticeDecls,
      });

      return {
         code,
         bindingLayout: this.bindingLayout,
         dependencies: [...this.depNames],
         viewportDependencies: [...this.viewportNames],
         // 2D keeps (8,8,1) — byte/behavior invariance. 3D trades footprint
         // shape for a z lane (not yet benchmarked).
         workgroupSizeX: this.is3D ? 4 : 8,
         workgroupSizeY: this.is3D ? 4 : 8,
         workgroupSizeZ: this.is3D ? 4 : 1,
      };
   }


   _makeBindingLayout() {
      const deps = this.depNames || [];
      const viewportNames = this.viewportNames || [];

      const layout = {
         selfInput: null,
         selfOutput: null,
         sim: null,
         deps: {},
         depPolicies: {},
         viewportDeps: {},
         uniforms: this.uniformBindings.size > 0
            ? {
               group: 1,
               binding: 0,
               capacity: UTO_FIELD_PARAMETER_CAPACITY,
               names: [...this.uniformBindings.keys()],
            }
            : null,
      };

      let next = 0;

      if (this.usesSelf) {
         layout.selfInput = next++;
      }

      layout.selfOutput = next++;
      layout.sim = next++;

      for (const dep of deps) {
         layout.deps[dep] = next++;
         layout.depPolicies[dep] = this._getDependencySamplingPolicy(dep);
      }

      for (const vp of viewportNames) {
         layout.viewportDeps[vp] = next++;
      }

      return layout;
   }

   _getDependencySamplingPolicy(depName) {
      const depMode = this.program.dependencyModes?.[depName];

      if (!depMode) {
         throw new Error(
            `[WGSLFieldBackend] Missing dependency mode for #${depName}.`
         );
      }

      if (depMode !== FIELD_MODE.FLOAT && depMode !== FIELD_MODE.INT) {
         throw new Error(
            `[WGSLFieldBackend] Invalid dependency mode "${depMode}" for #${depName}.`
         );
      }

      const currentMode = this.profile.mode;

      if (currentMode !== FIELD_MODE.FLOAT && currentMode !== FIELD_MODE.INT) {
         throw new Error(
            `[WGSLFieldBackend] Invalid current profile mode "${currentMode}".`
         );
      }

      // Per-dep state/coord/bound policy. The compiler doesn't currently
      // surface these per-dependency, so for now they default to the
      // executing field's policy. Once compiler support lands, these can
      // come from `this.program.dependencyCoordDoms`, etc.
      const depCoordDom = this.program.dependencyCoordDoms?.[depName] ?? this.coordDom;
      const depStateDom = this.program.dependencyStateDoms?.[depName] ?? this.stateDom;
      const depBound = this.program.dependencyBounds?.[depName] ?? this.bound;
      const depDepth = (this.program.dependencyDims?.[depName] ?? [])[2] ?? 1;
      const depIs3D = depDepth > 1;

      // 3D dep: volumes have NO presentable mirror, so they are
      // ALWAYS read as native STATE through a texture_3d binding. 3D is
      // FLOAT-only, so the sample is f32 (an INT kernel sampling it converts
      // via the usual f32->iq path). dimensionality drives the texture decl
      // and the runtime bind-group gap guard.
      if (depIs3D) {
         return {
            textureRole: "STATE",
            valueMode: FIELD_MODE.FLOAT,
            sampleType: "f32",
            dimensionality: "3d",
            coordDom: depCoordDom,
            stateDom: depStateDom,
            bound: depBound,
         };
      }

      // Native integer path: INT kernel reading INT dependency.
      if (currentMode === FIELD_MODE.INT && depMode === FIELD_MODE.INT) {
         return {
            textureRole: "STATE",
            valueMode: FIELD_MODE.INT,
            sampleType: "i32",
            dimensionality: "2d",
            coordDom: depCoordDom,
            stateDom: depStateDom,
            bound: depBound,
         };
      }

      // Float-presentable path:
      //   FLOAT->FLOAT, FLOAT->INT mirror, INT->FLOAT.
      return {
         textureRole: "PRESENTABLE",
         valueMode: FIELD_MODE.FLOAT,
         sampleType: "f32",
         dimensionality: "2d",
         coordDom: depCoordDom,
         stateDom: depStateDom,
         bound: depBound,
      };
   }

   _emitAliasDeclarations() {
      // Aliases are macro-expanded AST expressions (see expression emitter).
      // No WGSL-level `let` declarations.
      return "";
   }

   /**
    * REDUCER/LATTICE CALL HOISTING (perf, pairs with the reducer-source
    * dedup in WGSLFieldReducerEmitter._internReducerFn).
    *
    * Macro-expanded aliases duplicate helper CALLS as well as helper
    * sources: `&a` holding a reducer and referenced twice yields two
    * identical `_reduce_N(ix, iy, dims)` executions — each a full window
    * loop. Helper calls take only (ix, iy, dims) and are pure within an
    * invocation, so each unique call is hoisted into a single `let` per
    * phase branch and every occurrence references the local. A canonical
    * boids sketch drops from 14 loop executions per cell to 5.
    */
   _hoistHelperCalls(expr) {
      // Helper calls take (ix, iy, dims) in 2D or (ix, iy, iz, dims) in 3D;
      // both are pure within an invocation. Capture the FULL call so the
      // hoisted local replaces the exact occurrences.
      const callRe = /(_reduce_\d+|_latt_[a-z0-9]+_\d+)\((?:ix, iy, iz, dims|ix, iy, dims)\)/g;

      const calls = new Map(); // full call string -> hoisted local name
      let match;
      while ((match = callRe.exec(expr)) !== null) {
         if (!calls.has(match[0])) calls.set(match[0], `${match[1]}_v`);
      }

      if (calls.size === 0) return { decls: "", expr };

      let out = expr;
      const declLines = [];
      for (const [fullCall, local] of calls) {
         declLines.push(`     let ${local} = ${fullCall};`);
         out = out.split(fullCall).join(local);
      }

      return { decls: declLines.join("\n") + "\n", expr: out };
   }

   _emitTexDimsDecls() {
      let code = "";

      this.expressions.usedTextures.forEach(tex => {
         const name = `${tex}Dims`;
         code += `  let ${name} = textureDimensions(${tex});\n`;
      });

      return code;
   }

   _emitDependencyTextureDecls() {
      const out = [];

      for (const dep of this.depNames) {
         const policy = this.bindingLayout?.depPolicies?.[dep];

         if (!policy) {
            throw new Error(
               `[WGSLFieldBackend] Missing dependency sampling policy for #${dep}.`
            );
         }

         if (policy.sampleType !== "f32" && policy.sampleType !== "i32") {
            throw new Error(
               `[WGSLFieldBackend] Invalid dependency sampleType "${policy.sampleType}" for #${dep}.`
            );
         }

         // 3D deps bind texture_3d (native volume STATE); 2D deps unchanged.
         const texDim = policy.dimensionality === "3d" ? "texture_3d" : "texture_2d";
         out.push(`@group(0) @binding(${this.bindingLayout.deps[dep]})
var ${dep}Tex : ${texDim}<${policy.sampleType}>;`);
      }

      return out.join("\n\n");
   }

   _emitViewportTextureDecls() {
      const out = [];

      const vpDeps = this.bindingLayout?.viewportDeps || {};

      for (const vpName of this.viewportNames || []) {
         const bindingIndex = vpDeps[vpName];

         if (bindingIndex === undefined || bindingIndex === null) {
            throw new Error(
               `[WGSLFieldBackend] Missing viewport binding for ^${vpName}.`
            );
         }

         out.push(`@group(0) @binding(${bindingIndex})
var viewport_${vpName}Tex : texture_2d<f32>;`);
      }

      return out.join("\n\n");
   }

   _emitUniformBufferDecls() {
      if (!this.bindingLayout?.uniforms) return "";

      return /* wgsl */`
struct UtoParameters {
  values : array<vec4<f32>, ${UTO_FIELD_PARAMETER_CAPACITY}>,
};

@group(${this.bindingLayout.uniforms.group}) @binding(${this.bindingLayout.uniforms.binding})
var<uniform> utoParams : UtoParameters;
`;
   }

   _wrapAsKernel({ setExpr, runExpr, aliasDecls, reducerDecls, latticeDecls }) {
      const b = this.bindingLayout;

      // The self textures are the only bindings whose dimension
      // follows the executing field; deps keep their own dimensionality
      // (2D deps bind texture_2d regardless of who samples them).
      const selfTexDim = this.is3D ? "texture_3d" : "texture_2d";
      const selfStoreDim = this.is3D ? "texture_storage_3d" : "texture_storage_2d";

      const selfInputDecl = b.selfInput !== null
         ? `@group(0) @binding(${b.selfInput})
var inputTex : ${selfTexDim}<${this.profile.textureSampleType()}>;`
         : ``;

      const selfOutputDecl = `@group(0) @binding(${b.selfOutput})
var outputTex : ${selfStoreDim}<${this.profile.storageFormat()}, write>;`;

      const depDecls = this._emitDependencyTextureDecls();
      const viewportDecls = this._emitViewportTextureDecls();
      const uniformDecls = this._emitUniformBufferDecls();

      const colorDecl = `var color : ${this.profile.outputVec4Type()};`;

      const setHoist = this._hoistHelperCalls(this.profile.makeOutputColor(setExpr));
      const runHoist = this._hoistHelperCalls(this.profile.makeOutputColor(runExpr));
      const setColorExpr = setHoist.expr;
      const runColorExpr = runHoist.expr;

      return /* wgsl */`
${this.preamble}

${reducerDecls}

${latticeDecls}

// --- Bindings ---
${selfInputDecl}

${selfOutputDecl}

struct SimUniforms {
  time : f32,
  step : u32,          // this field's own step (per-field step)
  phase : u32,
  globalStep : u32,    // global scheduler tick (the bare step builtin)
  seed : vec3<u32>,   // scalar project RNG salt replicated across xyz; 0 = identity
  _pad2 : u32,
};

@group(0) @binding(${b.sim})
var<uniform> sim : SimUniforms;

// Dependent fields
${depDecls}

// Viewport textures
${viewportDecls}

// Global parameters
${uniformDecls}

@compute @workgroup_size(${this.is3D ? "4, 4, 4" : "8, 8"})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(outputTex);

  if (gid.x >= dims.x || gid.y >= dims.y${this.is3D ? " || gid.z >= dims.z" : ""}) {
    return;
  }

  let ix = gid.x;
  let iy = gid.y;
  let iz = ${this.is3D ? "gid.z" : "0u"};
  // Publish the project RNG salt to the shared rand helpers (see _uto_seed_salt).
  _uto_seed_salt = sim.seed;

  // Domain-space coordinate.
  let cell = ${this.profile.emitCellCoord3({ ix: "ix", iy: "iy", dims: "dims" })};
  let C = cell;

  // Field metadata. Still 2D-backed, but named as field-space metadata.
  let field = ${this.profile.valueVec3Type()}(
    ${this.profile.isInt ? "i32(dims.x)" : "f32(dims.x)"},
    ${this.profile.isInt ? "i32(dims.y)" : "f32(dims.y)"},
    ${this.is3D ? "f32(dims.z)" : (this.profile.isInt ? "1" : "1.0")}
  );

${this._emitTexDimsDecls()}

${aliasDecls}

  ${colorDecl}
   // set / run
   if (sim.step == 0u) {
${setHoist.decls}     color = ${setColorExpr};
   } else {
${runHoist.decls}     color = ${runColorExpr};
   }

   textureStore(outputTex, ${this.is3D ? "vec3<i32>(i32(ix), i32(iy), i32(iz))" : "vec2<i32>(i32(ix), i32(iy))"}, color);
}
`;
   }
}
