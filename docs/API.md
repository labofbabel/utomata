# Utomata API

The JavaScript API of the engine: one class, `Utomata`, plus a few pure
helpers. The language itself is documented at [utomata.net](https://utomata.net)
and enumerated in [LANGUAGE.md](./LANGUAGE.md).

- [Importing](#importing)
- [Constructing](#constructing)
- [Compiling and running](#compiling-and-running)
- [The clock](#the-clock)
- [Method reference](#method-reference)
- [Live inputs](#live-inputs)
- [Handing a field to another library](#handing-a-field-to-another-library)
- [Reading fields back](#reading-fields-back)
- [Sketch capsules](#sketch-capsules)
- [Programs as JSON](#programs-as-json)
- [Events](#events)
- [Profiler](#profiler)
- [Teardown](#teardown)
- [Sharing a device](#sharing-a-device)
- [Outside the browser](#outside-the-browser)

## Importing

```js
import { Utomata } from "utomata";
```

| Export | What it is |
|---|---|
| `Utomata` | the engine |
| `encodeField`, `decodeFields` | [fields as files](#fields-as-files), without an engine instance |
| `encodeSketch`, `decodeSketch` | the sketch codec, without an engine instance (pure, runs in Node) |
| `programToJSON`, `programFromJSON`, `patchProgram` | a program as JSON, and edits to part of a source (pure, runs in Node) |
| `getSyntaxFeed`, `Feeder` | the language vocabulary as data (the same object as `utomata/feeder.json`; also `Utomata.syntaxFeed()`) |
| `UtoSourceIndex`, `UtoSourceError` | source scanning and the diagnostic error type |
| `UTOMATA_VERSION` | the engine version |

The package ships the source (`src/index.js`, the default entry) and a
single-file build with the same exports, for a plain page with no bundler:

| Import | |
|---|---|
| `utomata` | the source modules |
| `utomata/utomata.min.js` | the single-file build (`utomata/utomata.js` is the readable one) |
| `utomata/codec` | the sketch codec alone |
| `utomata/json` | the JSON functions alone, as `toJSON`, `fromJSON` and `patch` |
| `utomata/feeder.json` | the language feed |

## Constructing

```js
new Utomata(canvas)               // draws into the canvas, creates its own device
new Utomata({ canvas, device })   // draws into the canvas, borrows a device
new Utomata({ device })           // no canvas, borrows a device (a guest in three.js…)
new Utomata({})                   // no canvas, creates its own device (batch work)

await u.init();                   // before any other call
```

Two independent choices:

| Option | Given | Absent |
|---|---|---|
| `canvas` | configure its WebGPU context and draw into it | no surface; rendering is off |
| `device` | **borrowed**: never destroyed, never reconfigured | **owned**: requested in `init()`, destroyed in `destroy()` |

Other options: `render` (true with a canvas), `overlay` (the viewports' grids;
true), `gizmo` (axes in the corner of the canvas; false), `controls` (camera
input; true), `clock` (see [The clock](#the-clock)).

`Utomata.requestDevice()` returns a device with the limits and features the
engine asks for itself (the adapter's full texture and buffer limits;
`timestamp-query` and `float32-filterable` when offered). The caller owns it
and can lend it to any number of instances or other libraries.

## Compiling and running

```js
u.compile(source, { set: true });  // parse, diff and apply; { set: true } seeds every field
await u.whenCompiled();            // wait until it is live and holds its first values
u.start();                         // run the simulation and the render loop
```

`compile()` is incremental: a recompile keeps running fields running and only
rebuilds what changed. Without `{ set: true }`, fields keep their state, which
is what live coding wants. Problems are reported, never thrown, and a block with
an error keeps its last good version running.

### The state of the program

A program does not run or fail as a whole: each block has its own state.
`compile()` returns them at once. `await whenCompiled()` returns them when the GPU
is done too, and the `program.state` event brings them whenever something changed.

```js
u.onSystemEvent("program.state", ({ blocks }) => {
  for (const { id, state, messages } of blocks) {
    if (state === "previous") console.log(id, "still runs its last good version");
    for (const m of messages) console.log(`${m.severity}, line ${m.line}: ${m.message}`);
  }
});
```

| | |
|---|---|
| `blocks` | the blocks in the source, in order: see below |
| `removed` | ids of the blocks that the last `compile()` took out |
| `messages` | what belongs to no block, such as text outside of them |
| `settled` | false while a block is `compiling`: another event follows |
| `version` | counts the calls of `compile()` |

Each block:

| | |
|---|---|
| `id`, `kind`, `name` | `"#cells"`, `"field"`, `"cells"` |
| `state` | `current`: the latest version runs. `compiling`: the GPU is still working on it. `previous`: an older version runs. `none`: no version of it runs |
| `change` | what the last `compile()` found: `added`, `changed`, `removed` or `null`. Comments and layout don't count |
| `messages` | `{ severity, message, code?, property?, block, from, to, line, column, detail? }` |
| `from`, `to`, `line`, `column` | where it is in the source you gave. Lines and columns start at 1 |
| `size` | its length in characters, `written` and `pasted`, with all its macros in place |

The severity of a message is `error` (something is not as written), `warning` (it
runs, but not as you may expect) or `note` (worth knowing). It doesn't say what
runs, `state` does: a block with an unknown property is `current` and runs without
it. When the GPU refuses a block, `detail` has its own words.

Blocks are independent. A mistake in one, such as a missing `;` or `}`, holds back
only that one: it is `previous` until it is fixed, and changes to the others are
applied. While something is left of a block whose first line is damaged, as in
`cells { … }` without the `#`, it runs on with a note, and what is left has a
warning. It goes when all of its text is gone, or when its name is changed.

A macro that holds others several times grows fast. From a million characters a
block has a note, and a program of more than 10 million is an error.

For offline work, `runBatch({ ticks })` advances the simulation as fast as
possible with no rendering, and resolves when done. DSL `emit()`, `flush()`,
`end()` and `next()` run only in batch runs. Its steps don't follow real time, so
live input streams hold still: each batch reads one picture of `<webcam>`, the one
at its start. `stepOnce()` doesn't fetch a new one either.

## The clock

- `clock: "auto"` (the default with a canvas): `start()` runs a
  `requestAnimationFrame` loop that calls `tick(timeMs)`.
- `clock: "manual"` (the default without a canvas): `start()` only arms the
  scheduler; the host calls `u.tick(timeMs)` from its own loop, before drawing
  anything that samples a field.

`tick(timeMs)` runs every simulation step due by `timeMs` at the `setRate()`
rate, draws the canvas if there is one, and submits. `runBatch()` is
independent of both clocks.

### Triggers on cells

A trigger on a cell, such as `@t(#A[0, 0].x > 1)`, acts after the step whose
value it saw and before the next one. This holds for `runBatch()`, `stepOnce()`
and both clocks, so the same program gives the same steps in all of them. The
picture may show the step that met the condition; it is a step like any other.

To keep this, the engine waits for the GPU after each step while such a trigger
is enabled. The wait depends on the browser or runtime, not on the number of
triggers, and is added to the time of the step:

| Measured on an Apple M1 Max | Wait per step | Clock rate reached |
|---|---|---|
| Chromium | about 0.5 ms | 1000 steps per second |
| Deno | about 14 ms | 70 steps per second |

If the clock is set faster than this, it runs slower instead of skipping a
test. Two limits follow:

- With `clock: "manual"`, `tick()` runs at most one step. A host that needs more
  steps per frame uses `stepOnce()` or `runBatch()`.
- If a cell cannot be read, `runBatch()` ends with `ok: false` and an `error`.
  In realtime the step's triggers are skipped, with a warning in the console.

`disableTrigger()` lifts the wait. `step` conditions never need it.

### Viewports driven by expressions

A viewport property with an expression is evaluated as the picture is drawn, so
the picture shows the current values. Its result comes back to JavaScript a
little later: `getActiveCameraState()` and the `viewport.camera` event follow the
picture by a frame or more. The event fires only when the camera really moved.
`viewport.followsCode()` tells such moves from a person's. Moving the camera by
hand overrides `position`, `look` and `up` until the view is reset or the
viewport's code changes.

### Showing one viewport, moving another

The camera controls move the viewport on the canvas. When that one shows a
processed picture of a scene, as in `run = ^walk`, split the two:

```js
u.setCanvasViewport("photo");
u.setControlViewport("walk");   // see ^photo, fly ^walk
u.setControlViewport(null);     // linked again
```

`setCanvasViewport()` always links them, and so does deleting the viewport that
is controlled. The picture follows on the next step, since a field draws the
viewports it reads as part of its step: while the clock is paused it stays.

## Method reference

Methods marked † are mostly called by `compile()`; hosts rarely need them.

**Lifecycle**

| Method | |
|---|---|
| `init()` | async. Set up the device, canvas context, default viewport and renderer. Calling it again returns the first result |
| `start()` / `stop()` | run / stop both the simulation and the render loop |
| `kill()` | stop the clock and render loop, keep GPU resources |
| `destroy()` | release everything; see [Teardown](#teardown) |
| `destroyed`, `device`, `canvas` | getters |

**Program and clock**

| Method | |
|---|---|
| `compile(source, { set })` | compile DSL source and apply the diff. Returns [the state of the program](#the-state-of-the-program) |
| `whenCompiled()` | await the program last compiled: everything is built, and set with `{ set: true }`, so it can be read. Resolves with the state of the program |
| `getProgramState()` | the state of the program now |
| `globalRecompile(source?)` | rebuild everything from scratch, as if the source were pasted fresh |
| `play()` / `pause()` / `toggle()` | the simulation only; rendering continues |
| `halt(reason)` / `resume(reason)` | supervisory stop; also DSL `halt()` |
| `reset()` | re-run every field's `set` |
| `tick(timeMs)` | one frame (manual clock) |
| `stepOnce()` | async. Encode and submit one tick |
| `runBatch({ ticks })` | async. Headless batch run |
| `setRate(hz)` | simulation rate in ticks per second |
| `setSeed(seed)` / `getSeed()` | project seed for `rand()` and LATT noise: a number, a hex string, or a label |
| `getRuntimeState()` | snapshot for a status display |

**Rendering and camera**

| Method | |
|---|---|
| `enableLoop(flag)` / `isLoopEnabled()` | hold the engine's own loop while its canvas is out of sight: no steps, no pictures. It still counts as playing and goes on from the same step |
| `enableRendering(flag?)` / `isRenderingEnabled()` | master render switch; viewports that feed fields keep rendering |
| `setRenderSettings(opts)` | background, lights, … (merged) |
| `setCanvasViewport(name)` / `getCanvasViewport()` / `getActiveCanvasViewport()` | which viewport draws the canvas; `null` is the default one. Links the controls to it |
| `setControlViewport(name)` / `getControlViewport()` | which viewport the camera controls move; `null` links them to the canvas |
| `setActiveCamera(type)` | how the controls move: `"ORBIT"`, `"FLY"`, `"PAN"`. The wheel zooms from 2 × `near` to `far` of the viewport's `projection`; flying is faster the further the camera is from its target |
| `getViewport(name).setGridType(type)` / `.getGridType()` | a viewport's grid on the canvas: `"none"`, `"xy"`, `"xz"`, `"yz"`, or several, as in `"xy+xz"`; `null` is its default |
| `setOverlay(on)` | show or hide all grids; each keeps its type |
| `setGizmo(on)` / `getGizmo()` | axes in the corner of the canvas; off by default |
| `setCameraControlsEnabled(on)` / `getCameraControlsEnabled()` | pointer, wheel and key input |
| `getActiveCameraState()` / `syncActiveCameraFromViewport()` | read the controlled camera to save it: `{ viewport, position, target, mode }`; resync after moving the viewport |
| `setFormationLabelsEnabled(on)` / `getFormationLabelsEnabled()` | formation name labels |
| `captureThumbnail(viewport?, opts?)` | render once and return a PNG payload |

**Program objects**

Each kind has `set`†, `get`, `list`, `list…Names` and `delete`:
`setField` / `getField` / `listFields` / `listFieldNames` / `deleteField`, and
the same for `Formation`, `Viewport` (plus `ensureViewport`) and `Trigger`
(plus `enableTrigger` / `disableTrigger`).

| Method | |
|---|---|
| `setUniform(name, value)` | set a `$` uniform from the host; the value is a vec3 |
| `getUniform`, `hasUniform`, `listUniforms`, `listUniformNames`, `deleteUniform` | |
| `getUniformRecord`, `getUniformVec3`, `getUniformVec4`, `getUniformBinding(s)`, `getUniformCapacity` | lower-level access |

**Inputs, output, capsules, events, reports**: see the sections below.
`getStats()`, `getSystemReport()`, `emitSystemReport()`,
`getSchedulerReport()`, `getRendererReport()` and `getRuntimeInfo()` return
plain objects for status displays.

**Switches for exported scenes**: `setOutputEnabled`, `setInputEnabled` and
`setBatchEnabled` (each with a `get…`) turn off output, inputs and batch runs
where a scene has nothing to deliver them to. Off means a one-time warning and
a no-op.

## Live inputs

A sketch reads an input stream as `<name>`, in every way it can read a field.
Two are built in: `<webcam>` and `<mic>`. They read 0 until the page turns them
on, before or after compiling.

```js
u.compile(SOURCE, { set: true });
if (u.getUsedStreams().includes("webcam")) {
  button.onclick = () => u.openWebcam();   // permission prompt
}
u.closeWebcam();                           // camera off; <webcam> reads 0
```

- `openWebcam({ deviceId, width, height, facingMode })` resolves to
  `{ width, height, deviceId, video }`.
- `openMic({ deviceId })` resolves to `{ cells, sampleRate, deviceId }`. `<mic>`
  is a row of 512 cells: `x` is how strong each frequency is (0 to 1, low to
  high), `y` the waveform (−1 to 1), `z` how loud it is as a whole. Browsers keep
  it silent until the page was clicked once.
- Both reject with the browser's own error (`NotAllowedError`, `NotFoundError`,
  …), and need `https://` or `localhost`. A page in an iframe also needs
  `allow="camera; microphone"`.
- Both resolve when the device is open, a moment before its first data. The live
  clock picks that up by itself. A batch holds what it finds at its start, so wait
  before one:

  ```js
  const { video } = await u.openWebcam();
  if (video.readyState < 2) await new Promise((r) => video.addEventListener("loadeddata", r, { once: true }));
  await u.runBatch({ ticks: 100 });
  ```
- `closeWebcam()`, `closeMic()` and `destroy()` release the device.
- `getUsedStreams()` lists the streams the running program reads.

Under names of its own, a page can feed other streams:

- `setStreamSource(name, videoOrCanvas)` keeps any `<video>` or canvas you
  already have live. The engine uploads each new frame at the start of its own
  `tick()`, so the page runs no loop of its own. A `<video>` re-uploads only
  when its frame changes. `null` detaches it and keeps the last frame.
- `setStreamData(name, source)` feeds one frame (an `ImageBitmap` or a video
  source), a row of numbers (a `Float32Array`, four for each cell) or
  [a saved field](#fields-as-files): a `BIN` file or numbers from JSON;
  `loadStreamImage(name, url)` fetches and decodes an image.
- `getStream`, `hasStream`, `listStreams`, `getStreamNames`, `updateStream`,
  `deleteStream` manage the registry.

A name that nothing feeds reads 0, and `compile()` warns about it.

`setInputNextHandler(fn)` registers an awaitable handler for DSL `next()`, so
a host can swap inputs and recompile before the batch run continues.

## Handing a field to another library

`u.getFieldTexture(name)` returns `{ texture, view, format, scale, width,
height, step, epoch, alternates }`. It is only meaningful to code on the **same**
device.

A field that reads itself (`#`) keeps two textures and swaps them every step
(`alternates: true`). The host must follow the swap: read `getFieldTexture`
every frame, and keep one wrapper per texture (for example two
`THREE.ExternalTexture`s).

A texel divided by `scale` is the field's value. An I32 field shares its
integers (`rgba32sint`, `scale` 65536), which a shader loads but cannot filter;
every other mode has `scale` 1. For a float copy of an I32 field, share a field
that reads it, `#F { run = #A; }`; it is one step behind.

A field that reads a viewport (`run = ^cam;`) makes that viewport a
simulation input, so it renders whether or not the canvas is drawn, on a
canvas-less instance or after `enableRendering(false)`.

## Reading fields back

### The ways in

| Form | Reads | Goes to |
|---|---|---|
| `emit(#A, key)` | the whole field | output `key`'s `onData` |
| `emit(#A[x, y], key)` | one cell | output `key`'s `onData` |
| `emit(#A[x, y])` (no key) | one cell | an `output.text` event |
| `u.emit(key, "#A", opts)` | the whole field, or what `opts` say | output `key`'s `onData` |
| `u.emitText("#A", { x, y })` | one cell (no coords: a summary) | an `output.text` event; works in realtime too |

DSL `emit()` runs only in batch runs (`runBatch`), after the tick's GPU work
settles. In realtime it is ignored, with a one-time warning. Keyless `emit()`
needs no output, so it is the form that works anywhere.

An output is registered by the host:

```js
u.setOutput("frames", { format: "PNG", onData: async (payload) => { … } });
```

`format` is `PNG`, `BIN`, `JSONL` or `TXT`. The last two are the same payload: the host
writes its `value` into a line or a document. Any other option on it (`mapping`, `min`, `max`, `z`,
`coordSpace`, `filename`, …) is passed to every read through it; `u.emit`'s
`opts` override them per call. `getOutput`, `listOutputs` and
`deleteOutput` manage the registry.

### Coordinates

On every axis, **x, y and z are positions in the field's `coord_domain`** (UNIT:
0..1, SIGNED: -1..1), wrapped or clamped by its `bound`, exactly like
coordinates in the language. With `coordSpace: "texel"` (host option) they are
texel indices instead, clamped to the field.

| Field | `emit()` coordinates |
|---|---|
| 3D (depth > 1) | `[x, y, z]` |
| 2D | `[x, y]` |
| a single row (height 1) | `[x]` or `[x, y]` |

A host passing `z` for a field that is not 3D gets an error, never a silent
read of plane 0. A component, `emit(#A[x, y].x, key)`, needs a TXT or JSONL
output.

### Payloads

Every payload carries `field, width, height, depth, mode, scale, domain,
step`; `z` when it is one plane of a 3D field; and `key, format, source, globalStep`
when it comes through an output.

| Format | Adds | Load with `setStreamData` |
|---|---|---|
| `BIN` | `filename`, `bytes`: [a file](#fields-as-files) with the whole field; `values`: its numbers | `bytes` |
| `JSONL` / `TXT` | `value`: a number, a cell, or the field as lists. For cells also `samples` (`[{ x, y, z?, raw, value }]`) | `value` |
| `PNG` | `filename`, `blob`, `imageData`, `samples` | `await createImageBitmap(blob)` |

**Values are in field units in every format.** An I32 field stores
`value × scale` as integers; `values` and `value` divide the scale back out. `raw`
and the file keep the stored integers.

`values` has four numbers for each cell: x, y, z and one that is not used. x goes
first, then y from the bottom, then z. `value` holds the same without the fourth: a
list of rows, each a list of cells `[x, y, z]`, and for a 3D field a list of those.

### Volumes

`BIN`, `JSONL` and `TXT` give a 3D field as one payload. A picture is flat, so
`PNG` gives a payload for each **plane**, with `z` set: `onData` is called once per
plane, in z order, and `u.emit` returns the array. Default filenames carry the
plane: `A_000120_z003.png`.

With the option **`z`**, any format gives the one plane through that coordinate, as
a 2D field. `{ z: 0.5 }` is the middle plane (UNIT); `{ z: 3, coordSpace: "texel" }`
is plane 3.

A cell read of a 3D field (`[x, y, z]`) is one payload whose sample carries
`z`.

### Batching

A read is one buffer, its copies, one submit and one `mapAsync`.
**Consecutive `emit()`s in a trigger share one round trip**: every read in the
run happens first, then the payloads reach `onData` in source order, each
awaited before the next. So an `onData` cannot affect a later `emit()` in the
same run: all of them read the state the trigger fired on. Hosts batch their
own reads with `u.emitBatch([{ key, source, coords?, component?, options? }, …])`.

### Failures

- A copy that fails GPU validation throws (`readback failed: …`) instead of
  returning zeros. Readback buffers are freed either way.
- An `onData` that throws rejects the run.
- `u.read(source, encoding, opts)` and `u.reader` give direct access to the
  reader, without an output.

## Fields as files

What an output saves, `setStreamData` loads. As `BIN` it is the same bit by bit, for
every type (`U8`, `F16`, `F32`, `I32`) and shape, from a single cell to 3D.

```js
const { bytes } = await u.read("#A", "BIN", { print: false });   // { download: true } saves a file

u.setStreamData("saved", bytes);   // a Uint8Array or an ArrayBuffer
```

`<saved>` then reads as `#A` did, with its type, size, domains and bound, in fields,
formations and viewports. To go on from a saved state, give the field the same
`dim`, `mode` and `value_domain`, and `set = <saved>;`. What reads the stream compiles
again when the type or the size changes, so await `whenCompiled()` before a batch.

Numbers from JSON load the same way, and are as exact. They have a size, but no
type or domains, so the stream has those of a field that sets none:

```js
const { value } = await u.read("#A", "JSONL", { print: false });
u.setStreamData("saved", JSON.parse(JSON.stringify(value)));
u.setStreamData("weights", [[0.1], [0.5], [1]]);   // a row of three cells
```

Every innermost list is a cell of one to three numbers, `(a, b)` being `(a, b, b)`. Around
it come rows, columns and layers. A single number or cell is a field of one cell.
`null`, as JSON writes NaN and infinity, reads as NaN.

A sequence is one file after another: append the `bytes` of each step to the same
file. `decodeFields` gives its frames, all of one type and size:

```js
import { decodeFields } from "utomata";

const frames = decodeFields(bytes);      // [{ type, width, height, depth, step, data, … }]
u.setStreamData("saved", frames[3]);
```

Given a whole sequence, `setStreamData` takes its first frame. Both throw when a file
is damaged, cut off or not a saved field, and the stream stays as it was.

`encodeField` writes a file from your own numbers:

```js
const bytes = encodeField({ type: "F32", width: 64, height: 64, data });
```

`data` has four numbers for each cell (x, y, z and one that is not used), x first,
then y from the bottom, then z. For `I32` they are integers, the value times `scale`
(65536), and for `F16` a `Uint16Array` with the bits. The other properties of a frame are
`depth`, `step`, `scale`, `valueDomain`, `coordDomain` and `bound`.

## Sketch capsules

A capsule is a sketch (`{ source, settings }`) compressed into one URL-safe
base64url string. The format is versioned and stable: a capsule made today
keeps decoding.

```js
const blob = await u.encodeBlob({ seed: "42" });   // the last error-free program + settings
const { source, settings } = await u.decodeBlob(blob);
u.compile(source, { set: true });
```

`encodeBlob` returns `null` until something has compiled clean
(`hasExportableProgram()`), and encodes the last valid program if the live one
has errors. `encodeBlobBytes` returns bytes instead. `settings` is opaque to
the engine. Comments, tabs and layout are not kept: the program comes back in
its own order, laid out afresh. Without an instance, use the `encodeSketch` / `decodeSketch`
exports.

## Programs as JSON

For tools that read or edit a sketch without parsing the language.

```js
import { programToJSON, programFromJSON, patchProgram } from "utomata";

programToJSON(source);
// { v: 1, program: {
//     "&k":    "mlt(C,2)",
//     "#A":    { "dim": "(64,64,1)", "run": "add(#A,&k)" },
//     "@stop": { "when": "step==3", "do": "stop(#A);" } } }

programFromJSON(json);   // readable source

patchProgram(source, {
  "#A": { run: "add(#A, 0.1)", set: null },   // change run, remove set
  "&k": "3",
  "~old": null,                               // remove a definition
});
```

- Keys are names with their sigil; values are expressions as text. Comments and
  layout are not part of the JSON.
- Property names are spelled as in the source. `patchProgram` finds a property
  by either spelling (`position` or `pos`) and leaves the source's as it is.
- `patchProgram` returns the source with only those parts changed. The rest
  stays as written, comments included; a comment on the last line of something
  removed goes with it. New definitions go after the last of their kind.
- All three throw on input with the wrong shape, an unfinished definition, or
  text outside a definition. They don't check the language: `compile()` does.

## Events

```js
const off = u.onSystemEvent("program.state", (payload, ctx) => { … });
off();   // unsubscribe
```

Three channels, matched by **exact event name**:

| Method | Channel |
|---|---|
| `onSystemEvent(name, cb)` | compile, structure, diagnostics, output, scheduler, profiler |
| `onRendererEvent(name, cb)` | viewport and camera state |
| `onFrameEvent(name, cb)` | per-frame timing; `onFpsUpdate(cb)` is `onFrameEvent("frame.fps", cb)` |

Callbacks receive `(payload, ctx)`. Every `on*` returns an unsubscribe
function. The engine reports problems through events and leaves printing them
to the host.

### System channel

| Event | Payload | Notes |
|---|---|---|
| `program.state` | [the state of the program](#the-state-of-the-program) | with every `compile()`, and when the state of a block changes after it |
| `field.compile.result` | `{ field, status, mode, stateDom, scale, diagnostics, code }` | `status`: `accepted`, `accepted-with-warnings`, `rejected`, `superseded`. Not repeated for an identical result |
| `compile.result` | `{ kind: "field", target, status, … }` | the same, for one subscription across all fields. These three are about shaders, with their `code`; for what runs use `program.state` |
| `formation.compile.result` | `{ formation, status, type, … }` | the formation counterpart |
| `field.created` / `.updated` / `.removed` | `{ kind, name, fields, stats, field }` | followed by `fields.changed` and `system.stats` |
| `formation.*`, `viewport.*` | the same shape | with `formations.changed` / `viewports.changed` |
| `field.set.error` | `{ field, message, stack }` | a field's `set` failed during `compile(…, { set: true })` |
| `system.stats` | `{ fields, formations, viewports, triggers }` | after every structural change |
| `stream.set` / `.updated` / `.removed` | `{ name, kind? }` | a live input was added, changed or removed |
| `stream.data` | `{ name, dims }` | new data was written to an input |
| `stream.source` | `{ name, live }` | an input's media source was attached or detached |
| `system.report` / `system.changed` | the full report | from `emitSystemReport()` |
| `wgsl.diagnostic` | `{ field, source, kind, severity, phase, message, lineNum?, linePos?, offset?, length? }` | severities `error`, `warning`, `info`; identical messages throttled to one per second |
| `gpu.diagnostic` | `{ kind, severity, phase, label, message, errorType?, secondary? }` | `secondary` marks errors downstream of an earlier one |
| `gpu.uncapturedError` | the same shape | owned devices only |
| `gpu.deviceLost` | `{ reason, message, owned }` | the clock has stopped; the engine never recreates a device |
| `gpu.limitExceeded` | `{ kind, severity, label, message, requested, limit }` | a texture or buffer is larger than this GPU allows; expect it to fail |
| `blob.staleExport` / `blob.noProgram` | `{ message }` | exporting a capsule while the program has errors (the last valid one is exported) or before any valid program |
| `output.emit` | `{ key, format, field, step, z? }` | after an output's `onData` resolves; the bytes go to `onData`, not here |
| `output.text` | `{ text, field, coords, value, step, globalStep }` | keyless `emit()`; `text` is preformatted |
| `output.flush` / `output.end` | `{ tick }` | DSL `flush()` / `end()`; the scheduler awaits listeners. Batch only |
| `input.next` | `{ key, tick }` | DSL `next()` when no `setInputNextHandler` is set. Batch only |
| `scheduler.halted` / `.resumed` | `{ reason, tick }` | |
| `scheduler.set` | scheduler report | the global reset; the only event that zeroes the clock |
| `scheduler.stateChanged` | `{ running, tick, simHz, maxTicksPerFrame, offlineTimeStep }` | |
| `scheduler.rateChanged` | `{ previous, simHz, report }` | followed by `scheduler.settingsChanged` (scheduler report) |
| `profile.*` | see [Profiler](#profiler) | |

### Renderer channel

| Event | Payload |
|---|---|
| `viewport.camera` | `{ eye, target, up }` |
| `viewport.position` / `viewport.target` | `[x, y, z]` |
| `viewport.mode` / `viewport.projectionMode` / `viewport.gridType` | `string` |
| `viewport.projection` | FOV or ortho size |
| `viewport.canvasChanged` | `{ name, prev }` |
| `viewport.controlChanged` | `{ name, linked }`: the controls move another viewport, or were split or linked |

### Frame channel

| Event | Payload |
|---|---|
| `frame.ticks` | `{ ticksToRun, startTick, endTick, timeMs }` |
| `frame.render` | `{ timeMs, timeSeconds }` |
| `frame.fps` | rounded frames per second |

## Profiler

`u.profiler` is off by default; a disabled probe costs one boolean check.

```js
u.profiler.enable({ categories: ["*"], summaryIntervalMs: 1000 });
const off = u.profiler.subscribe((payload) => { /* { category, ts, ms?, … } */ });
const snap = u.profiler.snapshot();      // { enabled, sessionMs, categories, cacheHints }
const report = u.profiler.humanReport(); // { lines, sections: [{ title, rows: [{ label, value, hint? }] }] }
```

`enable(options)`:

| Option | Default | |
|---|---|---|
| `categories` | `["*"]` | `"*"`, an exact name, or a prefix like `"field.*"` |
| `fastThresholdMs` | 5 | a pipeline compile under this counts as fast |
| `summaryIntervalMs` | 1000 | emit `profile.summary` on a timer; 0 = off |
| `windowSize` | 128 | rolling samples per category for p50 and p95 |

`disable()`, `reset()` (clears stats and shader history), `mark(category,
payload)`, `start(category, payload).end(extra)` and `timeAsync(category,
payload, fn)` complete the API. Per category, `snapshot()` gives `{ count,
total, mean, min, max, p50, p95, windowSize }` in milliseconds.

Each probe emits `profile.<category>` and the broadcast `profile.event` (what
`subscribe` listens to), with `ts` (ms since `enable`) and, for spans, `ms`.

| Category | Kind | Measures |
|---|---|---|
| `utomata.compile` | span | one `compile()` call |
| `field.compileCycle` | span | one field's whole async compile |
| `field.wgslEmit` | span | WGSL generation |
| `field.shaderModule` | span | `createShaderModule` and its compilation info |
| `field.pipeline` | span | `createComputePipelineAsync`, usually the slow part |
| `field.superseded` | mark | a build dropped because a newer one arrived |
| `field.recompile.trailing` | mark | the follow-up compile after a superseded one |
| `scheduler.tick` | span | one simulation step |
| `frame.total`, `frame.render`, `frame.encoderFinish`, `frame.queueSubmit` | span | parts of one frame |
| `frame.gpuWallclock` | span | GPU completion, sampled every 30th frame |

**Shader cache hints.** Every `field.pipeline` event is classified against
the history of its shader:

| Label | Meaning |
|---|---|
| `fast-first` | first time this session and fast: probably the browser's on-disk pipeline cache |
| `fast-repeat` | seen before and fast |
| `cold` | first time and slow: a real compile |
| `repeat` | seen before, similar time |
| `anomaly` | slower than its first compile: possible cache eviction |

## Teardown

- `kill()` stops the clock and render loop and keeps all GPU resources.
- `destroy()` releases everything the instance owns: fields, formations,
  viewports, streams, input listeners, the canvas context if owned, and the
  device if owned. It is safe to call twice, and returns a promise that
  resolves once the GPU has finished in-flight work.

## Sharing a device

- **Uncaptured errors.** The `uncapturederror` listener (and the
  `gpu.uncapturedError` event) is installed only on an owned device. On a
  borrowed device those errors belong to the owner.
- **Error scopes.** Validation scopes are a per-device stack. The engine
  never `await`s between `pushErrorScope` and `popErrorScope`, so another
  library on the device cannot interleave with it; a host sharing the device
  should do the same.
- **Device loss.** `device.lost` is watched on owned and borrowed devices. On
  loss the instance stops its clock and emits `gpu.deviceLost`. It never
  recreates a device: recovery is the owner's job.

## Outside the browser

A canvas-less instance needs nothing but WebGPU: `new Utomata({})` or
`new Utomata({ device })`. Nothing on that path touches the DOM, so it runs in
a Web Worker, or in Deno or Node with a WebGPU implementation. PNG frames use
the platform encoder when there is one and a built-in encoder otherwise; the
auto clock falls back to a timer where there is no `requestAnimationFrame`;
`download: true` warns instead of failing where there is no document.
