# Architecture

The map. What's where, who talks to whom, what's the public surface.

## Top-down view

```
                          ┌─────────────────────────┐
  App / external code → → │       Utomata           │   ← src/core/Utomata.js
                          │  (public facade)        │
                          └────────────┬────────────┘
                                       │ delegates
                                       ▼
                          ┌─────────────────────────┐
                          │  UtomataOrchestrator    │   ← src/core/UtomataOrchestrator.js
                          │  (the engine)           │
                          │                         │
                          │  owns: registries,      │
                          │  GPU device,            │
                          │  Scheduler, VUtomata,   │
                          │  Logger, Profiler,      │
                          │  event channels         │
                          └────────────┬────────────┘
                ┌──────────────────────┼──────────────────────┐
                ▼                      ▼                      ▼
         ┌────────────┐        ┌──────────────┐        ┌────────────┐
         │  Field     │        │  Formation   │        │  VUport    │
         │  (× N)     │        │  (× N)       │        │  (× N)     │
         └─────┬──────┘        └──────┬───────┘        └──────┬─────┘
               │ has-a                │ delegates             │
        ┌──────┴───────┐              │ to SurfaceFormation   │
        ▼              ▼              │ or InstanceFormation  │
   FieldKernel     FieldRuntime       │                       │
   (compile)       (GPU + dispatch)   ▼                       ▼
                                   src/render/...        Camera controllers
                                                         (Orbit / Fly / Pan)

         ┌────────────┐        ┌──────────────┐        ┌────────────┐
         │  Scheduler │        │  VUtomata    │        │  Compiler  │
         │            │        │ (render loop)│        │ (DSL→IR)   │
         └────────────┘        └──────────────┘        └────────────┘
              │                       │                       │
              └─ ticks fields ─────────┘                       │
                                                               │
                                              ┌─ WGSL backend ─┘
                                              │
                                              ▼
                                       Field._kernel pipelines
```

## The two-layer Utomata

There is one `Utomata` user-facing class and one `UtomataOrchestrator`
behind it. The contract:

- **`Utomata` (facade)** — `src/core/Utomata.js`. The **only** public
  surface. App code MUST go through this. Heavy JSDoc on every method,
  curated method set. Constructor: `new Utomata(canvas)`.
- **`UtomataOrchestrator`** — `src/core/UtomataOrchestrator.js`. The
  actual engine. Holds registries (fields, formations, viewports,
  triggers, uniforms), the GPU device + queue + context, the scheduler,
  the active renderer, the logger, the profiler, and the three event
  channel listener maps. **Not for external use**; the facade does not
  expose it as a property.
- **Internal classes** (Field, Scheduler, VUtomata, UtoLogger,
  UtoProfiler, etc.) receive an `UtomataOrchestrator` instance through
  their constructors and call it `utomata` by convention.

### Why two layers

To control what's public without restricting what's reachable inside
the lib. Internal classes need broad access to `_emit*`, `device`,
`queue`, `_submitCommandEncoderSafely`. App code shouldn't see any of
that. The facade is the airlock.

> NOTE: If you add a method that's only useful internally, add it on
> the orchestrator. If it's truly external API, add it on the facade
> and have it delegate. Resist exposing the orchestrator directly.

## The three-class Field

A `Field` is composed of three cooperating classes:

| Class | File | Owns |
|---|---|---|
| `Field` | `src/core/Field.js` | Facade. Identity, mutable params (dim/every/program), lifecycle (`update`, `compile`, `set`, `encodeStep`, `commitStep`, `destroy`), diagnostics emission helpers, getter proxies. |
| `FieldKernel` | `src/core/FieldKernel.js` | Compile pipeline. `compileAsync`, `_buildKernelSafely`, supersession state machine (`_kernelDirty`, `_compilePromise`, `_inFlightKernelKey`, `_pendingRecompile`, accepted/rejected key tracking). The key includes the live properties of every field it reads. **Writes** the compiled outputs (pipeline, shaderModule, kernel, bindingLayout). |
| `FieldRuntime` | `src/core/FieldRuntime.js` | GPU resources + per-tick dispatch. Textures (one state texture, or two when something reads the field while it is written; viewport-rendered), uniform buffers, bind groups, `_encodeKernelOnce`, `set`, `commitStep`, dependency texture binding. **Reads** compiled outputs from `field._kernel`. |

A kernel commits only if its key is still current when the build finishes;
a newer compile supersedes an older one in flight, and the last good
pipeline keeps running until the new one commits.

A field's texture is in the field's own format: float or integer (I32), 2D or
3D. Kernels and formations are compiled for the format of each field they read
and convert as they load (`src/core/depTextures.js`). When a field changes
format its readers recompile, and until then they do not bind it.

## Compilation pipeline (high-level)

DSL source text →

1. `UtoMacroPreprocessor` — text-level macros (`src/compiler/UtoMacroPreprocessor.js`)
2. `UtoCompiler.compileUtoProgram()` — splits + diffs against last good (`src/compiler/UtoCompiler.js`)
3. Per-block builders — `FieldProgramBuilder`, `FormationProgramBuilder`, `ViewportProgramBuilder` (each in `src/compiler/`)
4. `UtoAST` — parses expressions into AST
5. `TriggerParser` — handles `@trigger` blocks
6. Returns to `Utomata.compile()` as `{ updates, deletions, errors }`
7. Per-`update` of kind `"field"` → `Utomata.setField()` → `Field.update()` + `Field.compile()` →
8. `FieldKernel._buildKernelSafely()` →
9. `WGSLFieldBackend.compile()` emits WGSL (`src/wgsl/WGSLFieldBackend.js`)
10. `device.createShaderModule()` → `shaderModule.getCompilationInfo()` → `device.createComputePipelineAsync()`
11. Commit happens only if the kernelKey is still current (supersession check).

## Rendering / scheduling

- **`Scheduler`** (`src/core/Scheduler.js`) — sim-tick loop. Owns
  `simHz`, `tick`, `maxTicksPerFrame`, `offlineTimeStep`. Drives each
  field's `encodeStep` + `commitStep` per tick. Decoupled from the
  render loop.
- **`VUtomata`** (`src/render/VUtomata.js`) — the default renderer.
  Owns the `requestAnimationFrame` loop, pulls due ticks from
  `Scheduler.encodeDueTicksForFrame()`, then calls `render()`. Holds
  the active camera controller (Orbit / Fly / Pan). Selects the active
  canvas viewport by name (`canvasVP`).
- **`VUport`** (`src/render/VUport.js`) — a single viewport / camera
  state holder. Emits camera state via `_emitRendererEvent`. Multiple
  VUports can exist; one is the "canvas viewport" at any time (the
  thing that renders to the actual `<canvas>`).
- **Camera controllers** (`src/render/{OrbitController,FlyController,PanController}.js`)
  — handle pointer input, derive camera pose, push to the active VUport.
- **Formations** (`src/core/Formation.js` → `SurfaceFormation` /
  `InstanceFormation` in `src/render/`) — read field textures and write
  them into a viewport's render target.

Simulation and rendering are **independent control planes**. The facade
exposes `play/pause` for sim only and `enableRendering` for the render
loop. A paused sim can still be rendered for inspection; a running sim
can run with rendering disabled (batch mode).

## Event system

Three channels, all on `UtomataOrchestrator`, all exposed through the
facade via `onSystemEvent / onRendererEvent / onFrameEvent`:

| Channel | What lives here |
|---|---|
| System | Structural changes, compile results, diagnostics, GPU errors, profiler events |
| Renderer | Per-viewport state (position, target, camera, projection, grid type, canvas viewport change) |
| Frame | Per-frame signals (ticks, render, fps) |

Subscription: `const unsub = utomata.onSystemEvent("compile.result", cb)`.
Each `on*` returns an unsubscribe function. Listeners are dispatched by
**exact event name** — no wildcards (except the profiler's broadcast
bucket `profile.event`).

The full catalogue is in [API.md](./API.md#events).

To add an event: pick the channel (system: structure, compile,
diagnostics; renderer: viewport and camera; frame: per-frame timing), emit it
with `this.utomata?._emitSystemEvent?.(name, payload, ctx)` (or
`_emitRendererEvent` / `_emitFrameEvent`), and add a row to API.md.
The event is the source of truth; any console output at the same site is
incidental.

## Profiling

Always present at `utomata.profiler`. Off by default. When enabled, it
emits `profile.*` events on the system channel and accumulates
per-category stats + per-WGSL-hash cache-hint history. Reads via
`snapshot()` (structured) and `humanReport()` (display-ready).

The API and the category list are in [API.md](./API.md#profiler).

Probes are tagged `// [PROFILER]` in the source; grep for the tag to find
them all. A new one:

```js
// [PROFILER] <what this measures>
const __p = this.utomata?.profiler?.start("category.name", { staticContext });
doWork();
__p?.end({ resultContext });
```

`timeAsync(category, payload, fn)` wraps async work and `mark(category,
payload)` records a point event. The `?.` chain keeps a probe safe when the
profiler is absent or off.

## Initialization

One path. The constructor takes a canvas or an options object; two
independent choices decide what the instance owns:

- `canvas` given → it configures and draws into it; absent → no surface.
- `device` given → borrowed (never destroyed here); absent → owned.

Plus a clock (`"auto"` own rAF loop, or `"manual"`: the host calls
`tick(timeMs)`). `destroy()` releases only what the instance owns. Full
details, and the shared-device rules: [API.md](./API.md#constructing).

## What's intentionally not abstracted

- **No DI container.** Classes take `(utomata, opts)` directly.
  Construction order matters and is laid out explicitly in
  `UtomataOrchestrator.init()`.
- **No reactive state.** Events are the mechanism for "tell the UI."
  No observables, no proxies. Plain function listeners.
- **No build step for the source.** Pure ESM: `src/index.js` runs as is.
  `dist/` is a single-file bundle of it (`npm run build:lib`).
- **No test framework.** `npm test` runs plain Node scripts in `tests/node/test-*.mjs`
  (no GPU needed). GPU behaviour is checked by the suites in `tests/gpu/`
  (a browser page, or `npm run test:gpu` in Deno).

## Where to start reading

1. `src/index.js` — what's exported.
2. `src/core/Utomata.js` — the public surface, top-to-bottom.
3. `src/core/UtomataOrchestrator.js` — the engine, top sections (init + compile).
4. `src/core/Field.js` — the facade Field; constructor + the public methods.
5. `docs/GLOSSARY.md`, for the terms that mean different things in
   different places.

The rest unfolds from those.
