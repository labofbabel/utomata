# Glossary

Quick disambiguation for terms that overlap or look similar in the code.

## Code-level terms

### `program` vs `kernel`

- **program** — a `Field`'s IR object. Output of `FieldProgramBuilder`.
  Holds AST, dependencies, `usesSelf`, function refs, etc. Lives on
  `Field.program` and is read by `_buildKernelSafely` to drive WGSL
  emission.
- **kernel** — the compiled WGSL output. Returned by
  `WGSLFieldBackend.compile()`. Has `{ code, bindingLayout, dependencies,
  workgroupSizeX/Y, ... }`. Lives on `FieldKernel.kernel`. Notably:
  `kernel.code` is the WGSL string, NOT to be confused with the
  textual DSL `program`.

> Same `dependencies` list appears in both — the IR computes them
> from AST analysis; the kernel passes them through. Different `code`
> shape: program has AST objects; kernel has WGSL string.

### `pipeline` vs `shaderModule` vs `kernel`

- **shaderModule** — `GPUShaderModule`. Built from `kernel.code` via
  `device.createShaderModule()`. One per Field. Throwable + diagnostic-
  emitting.
- **pipeline** — `GPUComputePipeline`. Built from the shaderModule via
  `device.createComputePipelineAsync()`. One per Field. The bind-group
  layout (per group index) is read off the pipeline.
- **kernel** — as above, the IR-level output of the WGSL backend.

Layered: kernel → shaderModule → pipeline.

### `kernelKey` vs `wgslHash`

- **kernelKey** — `JSON.stringify` of the field's name, mode, store, sample,
  coordDom, stateDom, bound, scale, eps, size and program.
  Identity for one *compile candidate* of one field. Used by the
  supersession state machine to detect "this field's program has
  changed since I started building."
- **wgslHash** — djb2 of the final emitted WGSL string. Identity for
  the *shader text*. Used by the profiler's cache-hint classifier to
  detect when the same WGSL is being recompiled (potentially-cacheable).

Different scopes: kernelKey is per-field-state, wgslHash is per-output-text.
Two fields can have different kernelKeys but the same wgslHash if their
WGSL emission happens to produce identical bytes.

### `mode` (Field) vs `mode` (camera)

- `Field.mode` — `"FLOAT"` | `"INT"`. The native state texture format.
- Camera `mode` (on VUport, controller types) — `"ORBIT"` | `"FLY"` | `"PAN"`.

These never share a variable; the overlap is in conversation.

### `scale` (Field) vs `scale` (VUport)

- `Field.scale` — fixed-point divisor for INT mode. Power of two,
  default 65536. Has no effect in FLOAT mode (though stored anyway).
- VUport `scale` (if you encounter it) — graphical / projection scale.
  Unrelated.

### `stateDom` vs `coordDom` (Field)

- `Field.stateDom` — how stored values are read and clamped: `"SIGNED"`
  (default, -1..1), `"UNIT"` (0..1) or `"REAL"` (no clamp).
- `Field.coordDom` — how absolute coordinates map onto the field's grid:
  `"SIGNED"` (default, -1..1) or `"UNIT"` (0..1).

Both are part of the kernelKey: changing either rebuilds the field's kernel.

### `usesSelf` / `_isPingPong()`

- `program.usesSelf` — boolean set by `FieldProgramBuilder` if the
  program reads its own previous output (e.g. `#` with no name, or
  `#A` from within field `A`).
- `Field._isPingPong()` — whether the field needs two textures, swapped after
  each commit: it uses itself, or it runs and another field or a formation
  samples it.

### `setSrc` / `runSrc` vs `setAST` / `runAST` vs the actual AST

- `setSrc` / `runSrc` — raw expression text (the DSL source for set/run).
  Kept for diagnostic display.
- `setAST` / `runAST` — the parsed AST of those expressions (output of
  `UtoAST`).
- The "actual AST" inside `program` — the IR's representation, often
  including normalized form.

The Field stores both source and AST; the program builder also
produces a normalized form. Mostly redundant — kept for debugging.

### `step` (Field) vs `tick` (Scheduler)

- `Field.step` — the field's own iteration counter. Increments after
  each successful `encodeStep`. Reset to 0 by `set()`.
- `Scheduler.tick` — the global sim tick counter. Increments each time
  `Scheduler.step()` runs.

A field with `rate: 2` ticks once every 2 scheduler ticks, so its
`field.step` increments at half the rate of `scheduler.tick`.

### `rate` (Field) vs `simHz` (Scheduler) vs FPS

- `Field.rate` — positive integer divider. `rate: 1` means step every
  scheduler tick; `rate: 2` means every other; etc.
- `Scheduler.simHz` — target simulation ticks per second.
- FPS — render frames per second (independent of simHz; one render
  frame can run multiple sim ticks via `Scheduler.encodeDueTicksForFrame`).

### `canvas viewport` vs `viewport` vs `VUport`

- **viewport** — a logical camera + render-target pairing. Named.
  Created via DSL `^name { ... }`.
- **VUport** — the JS class implementing one viewport.
  `src/render/VUport.js`.
- **canvas viewport** — the one viewport currently rendering to the
  HTML `<canvas>` element. Selected by `utomata.setCanvasViewport(name)`.
  Held as `vuRenderer.canvasVP` (name) and resolved via
  `vuRenderer.getCanvasViewport()` (returns the name) /
  `utomata.getActiveCanvasViewport()` (returns the VUport instance).

- **control viewport** — the one viewport the camera controls move: the canvas
  viewport, unless `utomata.setControlViewport(name)` splits them.

Multiple viewports can exist; one is the active canvas viewport.

### Renderer vs VUtomata

- **renderer** — the orchestrator's `this.renderer` slot. Held as
  generic `setRenderer(renderer)` so alternate renderers could plug
  in. In practice, only `VUtomata` is used.
- **VUtomata** — the default renderer class
  (`src/render/VUtomata.js`). Owns the rAF loop, the camera
  controllers, the canvas viewport.

So in practice `utomata._core.renderer === utomata._core.vuRenderer`.
The two slots are kept distinct because the orchestrator stores the
VUtomata-specifically-typed reference for hot paths.

## File / class name conventions

- `// [PROFILER]` — comment tag marking every profiler probe in the
  lib. `grep -rn "\[PROFILER\]" src/` finds them all.
- `// NOTE:` — informational; not a TODO, but worth knowing.

## "Active" anything

The word "active" appears in many contexts; here's a disambiguation:

- **active canvas viewport** — the named viewport currently driving
  the canvas. Set by `setCanvasViewport`.
- **active camera** / **active controller** — the camera controller
  currently bound to the control viewport. Set by
  `setActiveCamera(type)`.

Don't conflate. They're independent.
