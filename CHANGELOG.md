# Changelog

What changed in each version of Utomata: the language, the JavaScript API, and
anything that can change how an existing sketch looks. Newest first.

## Unreleased

**Changed**

- Messages name a property in full, whichever name the sketch has: `position` for
  `pos`. This goes for `property` in `program.messages` too. The short names work as
  before.
- In `feeder.json`, a constant has `meta.legacy`, as an operator does. It is true for
  `TWO_PI`; use `TAU`.

**Fixed**

- A block with a new mistake no longer repeats an older one that is not in its text
  any more. After `run = foo(1)`, an unfinished `run = add(#, 1` still had
  "Unknown function 'foo'".
- The limit of 32 `$` uniforms is for one program. It used to count every name since the
  engine started, so after a few sketches the next gave "Uniform capacity exceeded".
- A `$` uniform that was taken out and put back works again. A block that read it got 0
  until its own text was edited.
- A block that runs on in its last version keeps the value of a `$` uniform that is no
  longer there. It got 0. "Unknown uniform" shows at once, not one edit later.

## 0.3.0-beta.2 (2027-01-01)

**Can change how a sketch looks**

- `step(#A)` in a trigger acts at once, after the step that fired it. It used to
  wait for the next one, and several in one trigger made a single step. A field
  that also runs by itself now takes an extra step.
- `set`, `run`, `stop` and `step` take one field. `stop(#A, #B)` is an error:
  write `stop(#A); stop(#B);`. In `run(#A, #B)` the second part is a rule now, see
  below.
- A trigger on `#A.step` fires when `#A` steps. `@t(#A.step % 4 == 0)` used to
  fire on every tick while `#A` waited, stopped or between beats. When `#A` takes
  several steps in one tick, none is missed, and the trigger fires once.
- `crd` is called `xdi`: `idx(C)` is the number of a cell, `xdi(k)` the place of cell `k`.
  `crd` is an unknown function now.
- `mat` is called `arr`, a list of vectors: `light = arr((1, 0.9, 0.7), 0.2);`. `mat`
  is an unknown function now.
- `mod(a, b)` and `dom_phs(a, b)` are always smaller than `b`, and exact on whole
  numbers. Some multiples of `b` gave `b` instead of 0: `mod(step, 41)` never was
  0. `dom_idx` was one too low in the same places.
- `^cam[x, y]` in a field reads the cell that holds that place, as `#A[x, y]` does. It
  used to be the next one for some places.
- A 1D field sees the middle row of a square drawing of a viewport, and `^cam[x, y]`
  reaches the other rows. It used to be drawn one cell high, which showed next to
  nothing of the scene.
- Shaders are written without repeats (see Faster), which can change the last digits
  of a calculation. Most sketches give the same values to the bit. A chaotic one
  can take another path after many steps.

**JavaScript API**

- What an output saves can be loaded again with `setStreamData(name, …)`, and `<name>`
  reads as that field did:
  - `BIN` is a file with the whole field, bit by bit: every type, from one cell to 3D,
    with its size, domains and step. Files put one after another are a sequence.
    `decodeFields` gives its frames, `encodeField` writes a file from your own numbers.
  - `JSONL` and `TXT` have a `value`, ready for `JSON.stringify`: a number, a cell, or the
    whole field as lists, in one piece for 3D too. It replaces `field2D`.
- The format `RAW` is gone, use `BIN`: `values` are the same numbers, for the whole of a 3D
  field instead of plane by plane. The stored numbers are in `decodeFields(bytes)`.
- `u.emit(key, "#A")` and `u.read("#A")` without coordinates give the whole field in every
  format. As text it was the middle cell. The option `fullField` is gone.
- `compile()` returns the state of the program (see New) in place of `{ ok, error,
  errors, … }`. There is no `ok`: it was true with errors in the list. For the old list,
  take the `messages` of the result and of its `blocks`. Their `from` and `to` count
  from the start of your source now, not from defaults that the engine puts before it.
- The events `program.compile` and `program.globalRecompile` are gone: use
  `program.state`. `globalRecompile()` returns the same as `compile()`.
- A change is built at once, also while the simulation is paused, so its errors show.

**New**

- `xdi(k, #A.dim)` and `idx(p, #A.dim)` count the cells of another field, so
  `#A[xdi(k, #A.dim)]` reads cell `k` of `#A` from any field, formation or viewport.
- `/* … */` is a comment everywhere, over several lines too. It used to take the property
  after it on the same line along, without a message.
- 3D fields read viewports: `^cam`, `^cam.depth` and `^cam.normal`. It is the same as
  reading a 2D field with `bound = CLAMP`: every layer sees the same, and a third
  coordinate has no effect.
- `i_position = arr(a, b)` stretches an instance from one point to another, such as
  an edge between two nodes. `i_scale.x` and `.z` are its thickness, and
  `i_scale.y = 1` reaches both points.
- `run(#A, &other)` in a trigger puts another rule in place of a field's `run`,
  from the next step on. The field keeps its values and its step count. All rules
  are compiled with the program, so nothing compiles at the switch.
- `limit = 100;` lets a field take 100 steps, then it holds. With `loop = 1;` it
  starts again from `set` instead. With `limit = 0;` a field only moves through
  `step()`, so it needs no trigger to stop it first.
- Several passes within one step. `step(#A); step(#B);` runs one after the other,
  and `#B` reads the new `#A`, so a chain of fields has no lag. `step(#A, 20)`
  makes 20 steps, up to 1000. Each counts in `#A.step`, and sees viewports as they are by then.
- The state of the program: what version of each block runs (`current`, `compiling`,
  `previous` or `none`), whether the last edit changed it, and its errors, warnings
  and notes, with line and column. `compile()` returns it, `whenCompiled()` resolves
  with it once the GPU is done, `getProgramState()` gives it at any time, and the
  `program.state` event brings it when something changed.
- Macros that hold others many times: a block of over a million characters has a
  note, and a program of over 10 million is an error. It used to hang.

**Fixed**

- A field that changes between 2D and 3D no longer gives a GPU error while it compiles.
- Numbers from 1000000000000000000000 on work. The GPU used to refuse the field.
- Text in a block that is no property, such as the `3` in `dim = 4; 3 run = 2;`, is an
  error. It was skipped, and the property after it was lost.
- A mistake holds back only its own block. A missing `;` or `}`, or a mistake in a
  macro, used to hold back every change in the program until it was fixed.
- A block stays while its first line is being edited: without its `#` or its `{` it
  used to be deleted, and a field lost its cells and its steps. Now it runs on until
  its text is gone or its name is another. Text outside of a block has a warning.
- Definitions on one line, such as `$g = 1; $h = 2;`, no longer disappear while the
  one before them is edited.
- A missing `;` between two properties is reported as that, at its place.
- A trigger no longer fires again because something else was edited, when its
  condition was already true.
- A half typed rule in a trigger, such as `run(#A, mlt(#A, ))`, no longer makes
  `compile()` throw.
- `pick()` takes thousands of choices. From about 250 on, the field was rejected.
- `dom_phs`, `dom_idx`, `dom_del`, `wrp` and `fof` in an I32 field work with
  `step` and in coordinates. The field used to be rejected.

**Faster**

- Fields of one size that read the same viewport share its drawing. Each used to draw
  it again.
- A batch no longer waits for the GPU after a trigger that only does `set`,
  `run`, `stop` or `step`.
- `pick()` in a field's `set` or `run` computes a reducer or a `LATT` only for the
  cells that choose it. Three costly choices took half the time when neighbors
  chose the same, and no longer than before when they did not. The values are
  the same.
- Large macros compile much sooner. What an expression repeats is written once in the
  shader, in fields, reducers, `LATT`, formations and viewports. A macro that doubles
  14 times took 30 seconds, and takes 0.2.

## 0.3.0-beta.1 (2026-12-30)

**Can change how a sketch looks**

- A trigger on a cell, such as `@t(#A[0, 0].x > 1)`, acts right after the step
  whose value it saw and before the next, in the same way every run. It used to
  act a few steps late, and never within a batch.
- All conditions are tested before any trigger acts. On the live clock, a
  trigger that reset `#A` used to change what a later one saw in `#A.step`.
- A cell is compared with a threshold as a 32-bit number: a cell set to `0.1` is
  no longer `> 0.1`.
- `#A.step` read in another field is `#A`'s step. It used to be the step of the
  field reading it, which differs when `#A` has an `every`, is stopped or is
  reset.
- A picture drawn within a step, as in `run = ^cam`, shows `#A.step` as of the
  step before, like the values of `#A`. It used to depend on the order in which
  the fields were written.
- When several steps ran in one frame, each read the last one's `step`. Each now
  reads its own.
- Moving the camera by hand takes over from a `position`, `look` or `up` that has
  a uniform in it, as it does from written numbers. Resetting the view, or
  editing the viewport, gives it back to the code.
- The axes in the corner of the canvas are off by default. `setGizmo(true)`, or
  the option `gizmo: true`, shows them.
- `^cam.w` is now `^cam.depth`, and an error says so. It is the distance from the
  camera instead of a part of `near` to `far`: with `projection = (0.1, 5, 0.5)`,
  `^cam.w` was `div(sub(^cam.depth, 0.1), 4.9)`.
- The `dim` of a surface is `(x, y)`, as in fields and instances: `(16, 1)` has
  16 divisions along x. It had them along y. Only surfaces that are not square
  change.
- A field that reads a viewport sees the same picture whether or not the canvas
  is being drawn. While it was, `step` and `#A.step` in formations were one step
  ahead in that picture, which showed as jitter.
- `LATT` in a formation follows the project seed, as in a field. It always gave
  the pattern of seed 0.
- A viewport property with one number, as in `background = 0.5`, uses it for all
  three channels. It used to be ignored.

**One to three numbers mean the same everywhere**

A value is three numbers, and a shorter one repeats its last:

| Written | Means |
| --- | --- |
| `a`, `(a)`, `(a, a)` | `(a, a, a)` |
| `(a, b)` | `(a, b, b)` |

- In an expression, `(a, b)` used to be `(a, b, 0)`. This matters where z counts:
  for a distance in a flat field, where `C.z` is 0, write
  `dst(C, (0.5, 0.2, 0))`. The z of a flat field's coordinates is ignored, so
  `#(1, 0)` and `#.SUM((-1, -1), (1, 1))` read the same cells as before.
- In a 3D field, `#(1, 2)` and `#[x, y]` stayed in the cell's own layer. They are
  now `(1, 2, 2)` and `(x, y, y)`.
- A uniform can be a plain number: `$speed = 0.5;`. So can `i_geometry` and
  `i_resolution`, which take a missing number from the one before, as does `eps`.
- `emit(#A[0])` and a trigger's `#A[0].x` follow the rule too. The compile error
  `EMIT_COORDS` is gone.
- `dim` is the exception, because a missing axis there is 1 cell: `64` is
  `(64, 1, 1)`.

**Input streams: `<webcam>`, `<mic>`**

An input stream is written `<name>` and is read like a field, in fields,
formations and viewports:

| Written | Reads |
| --- | --- |
| `<webcam>` | the whole picture, spread over the field |
| `<webcam>(1, 0)` | one pixel to the right |
| `<webcam>[0, 0]` | the middle |
| `<webcam>.AVG[-1, 1]` | the average of it all |
| `<webcam>.x`, `<webcam>.dim` | a channel, its size in pixels |

- `<webcam>` and `<mic>` are built in. The page turns them on with
  `u.openWebcam()` and `u.openMic()`, before or after compiling, and off with
  `closeWebcam()` and `closeMic()`. `u.getUsedStreams()` tells what a sketch
  reads.
- `<mic>` is a row of cells: `x` is how strong each frequency is, `y` the
  waveform, `z` how loud it is as a whole.
- A stream that is off, or that nothing feeds, reads 0. It used to read
  `#default`, which is white.
- `<cam>` and `#cam` are two different things. A field could stand in for a
  stream of the same name.
- `openWebcam(name, options)` is now `openWebcam(options)`.
- `INPUT(name)` is gone; the error says to write `<name>`. For a text that is
  replaced before compiling, use a macro with a value of its own, `&size = 64;`,
  which `patchProgram(source, { "&size": "128" })` changes.

- Live streams hold still during a batch: `runBatch()` reads the picture of its
  start in every step. It used to change along the way while a canvas was being
  drawn, and to stay out of date otherwise.

**For pages and apps**

- `enableLoop(false)` holds the engine's own loop while a canvas is out of sight.
  The program still counts as playing, and `enableLoop(true)` goes on from the
  same step.
- `whenCompiled()` also waits for the first values of `compile(…, { set: true })`,
  so a field can be read right after it.

**Expressions in viewports**

Every viewport property takes an expression:
`look = mlt(#A[0, 0], 0.02);`, `background = #A.AVG[(-1, -1), (1, 1)]{ V };`.
It is evaluated on the GPU as the viewport is drawn, so a cell shows its current
value; it used to lag a few steps, and anything but numbers, uniforms and single
cells gave the default without a word. What needs a cell of its own, such as `C`
or `#A` without coordinates, is an error.

**The camera controls can move another viewport than the one you see**

`setControlViewport("walk")` lets you fly `^walk` while the canvas shows a
picture made from it. `setControlViewport(null)` links them again, as does every
`setCanvasViewport()`. The event is `viewport.controlChanged`, and
`getActiveCameraState()` has a `viewport`, whose camera it is.

**Camera controls for scenes of any size**

The wheel goes as far as the viewport draws, from 2 × `near` to `far` of its
`projection`: `(1, 5000, 0.5)` zooms from 2 to 5000. It was 0.2 to 100 for all,
which is still what the default projection gives; `"PAN"` went down to 0.05. A
camera that the code puts further away stays there when touched, instead of
jumping to 100. The speed of `"FLY"` follows the distance to the target, and is
the same as before at the default distance.

**Where the camera is**

Fields and formations can read `^cam.position`, `^cam.look`, `^cam.up` and
`^cam.projection`, by the names of the properties. They follow a camera that is
moved by hand, by an expression or by a uniform:
`i_scale = lrg(3, dst(#A, ^cam.position));` hides what is far away. A field that
moves the camera and reads it gets the place of the step before, in the same way
every run.

**A picture on each instance**

`i_texture = #A;` (short: `i_tex`, experimental) shows a field, or `<webcam>`, on every
instance. It is laid flat over the shape from the front: exact on a `QUAD`, and
drawn out along the sides of a solid. `color` tints it. Of a 3D field, each
instance shows a layer of its own.

**A grid on any viewport**

`getViewport("cam").setGridType("xz")` works for the viewports of a program too,
which start with `"none"`. `null` gives a viewport its default. An app that
stored `"xy"` for such a viewport, where it had no effect, now gets a grid when it
sets that again.

**Depth and normals of a viewport**

A field can read `^cam.depth`, the distance from the camera, and `^cam.normal`,
the direction the surface faces: for haze, outlines, focus or light of your own.
Depth is a 32-bit number; `^cam.w` had 256 levels. They are drawn together with
the colour, and only if a field reads them; a field that reads depth alone draws
no colour.

`^cam`, `^cam.depth` and `^cam.normal` take coordinates: `^cam.depth(1, 0)` is
the next cell, `^cam.depth[0, 0]` the middle of the picture.

**Capsules unpack to code you can read**

A program from a capsule, or from JSON, is laid out over lines of up to 80
columns, with one argument per line where an expression is long, and blank lines
around blocks. The body of a `LATT` or a reducer in a macro used to be broken up
as if it were a block. Capsules themselves are the same, byte for byte.

**Up to four lights**

`mat` lists the lights of a viewport, one row for each:
`light = mat((1, 0.9, 0.7), (0.1, 0.2, 0.5));` and
`light_direction = mat((1, -1, -0.5), (-1, 0, -1));`. A single value in either
one is used for all. The lights add up, and each row takes any expression.
Sketches with one light look the same.

**Fixes**

- `rand` and `srand` work in formations, as in `i_scale = rand(1);`, which used
  to stop the formation from drawing. They give the value a field with the same
  `dim` has in that cell. `position`, `rotation` and `scale`, which move the
  formation as a whole, get one value. They also work in the body of a `LATT` or
  a reducer in a 2D field.
- `idx` and `crd` in an instanced formation use its `dim`. They took it as a
  single cell, so `idx(C)` was always 0.
- `getActiveCameraState()` gives the camera's place when the code moves it, by an
  expression or a uniform, and `viewport.camera`, `viewport.position` and
  `viewport.target` fire for such moves. Both only knew moves by hand.
- `destroy()` while a step was being submitted could leave an unhandled
  "pushErrorScope of null" error.
- In a trigger, an `emit()` after a `set()` reads the field as set. It used to
  read it as it was before.
- `emit(#A[0, 0].x, key)` works for a field that is one cell high, as a field of
  one cell is. It stopped the batch with an error.
- `compile()` reports mistakes inside a trigger's body: an unknown action or
  field, a wrong `emit`, a trigger that still says `log(#A)`. The action was
  skipped without a word. The trigger's other actions still run.
- `eps`, `i_geometry` and `i_resolution` take plain numbers only, and now give a
  warning for anything else. The default was used without a word.
- `V`, `U` and `I` outside a reducer, and `P`, `D` and `R` outside a `LATT`, are
  errors, as are words such as `SUM` or `CUBE` used as a value. They compiled, and
  the field stayed black.
- Comments work inside a trigger. An action after a `;` in a comment, as in
  `// stop(#A); set(#A);`, used to run.

## 0.3.0-beta.0 (2026-12-29)

**Can change how a sketch looks** (the last four items in any mode, the others
in `mode = I32` fields only)

- `step`, `#A.step` and `#A.dim` now have their real value in I32 fields, as in
  F32. They were read as almost 0, so `mlt(step, 0.1)` did nothing. `rand(step)`
  gives the same pattern as before; a seed computed from `step`, such as
  `rand(add(step, 1))`, gives a new one.
- `AVG` in I32 is correct over 32768 cells or more, and over large sums. `SUM`
  stops at the end of the I32 range (about ±32768) instead of wrapping around.
- Numbers above 32767 in an I32 field stop at the end of the range. They used to
  stop the field from compiling.
- 3D fields can be I32. They used to run as F32, with a warning. `rand` gives a
  different pattern than in F32, as in 2D.
- A surface that reads `#default` gets that field's colour (magenta), as
  instances and fields do. It used to get white.
- The default viewport's grid is drawn behind a surface that lies in its plane.
  Its lines used to show through, broken up at an angle.
- A field that reads a viewport sees the scene from its first step. It could get
  empty frames until the formations had compiled.
- `LATT.RECT` is a 2D lattice and ignores its coordinate's z, so `D.z` is 0. The
  z used to reach `D`, so `dot(R, D)` could grow without limit. `LATT.CUBE` is
  the 3D one.

**Renamed: `log` is now `emit`, `read` and `output`**

`log(a)` in an expression is still the logarithm. The rest has no old spelling:

| Was | Is |
| --- | --- |
| `log(#A, key)` in a trigger | `emit(#A, key)` |
| `u.log()` | `u.read()` |
| `u.emitLog()`, `emitLogText()`, `emitLogBatch()` | `u.emit()`, `emitText()`, `emitBatch()` |
| `u.setLogBinding()`, `getLogBinding()`, `listLogBindings()`, `deleteLogBinding()` | `u.setOutput()`, `getOutput()`, `listOutputs()`, `deleteOutput()` |
| `u.setLoggingEnabled()`, `getLoggingEnabled()` | `u.setOutputEnabled()`, `getOutputEnabled()` |
| `u.logger` | `u.reader` |
| events `log.text`, `log.emit`, `log.flush`, `log.end` | `output.text`, `output.emit`, `output.flush`, `output.end` |
| compile error `LOG_COORDS` | `EMIT_COORDS` |

A trigger that still says `log(#A)` gets an error that names `emit`.

**Full property names**

Properties have their full name, which the docs now use. The short one works as
before, so no sketch changes.

| Where | Full name (short) |
| --- | --- |
| field | `value_domain` (`val_dom`), `coord_domain` (`coord_dom`) |
| formation | `color` (`col`), `position` (`pos`), `rotation` (`rot`), `scale` (`scl`), `displace` (`disp`), `rotation_unit` (`rot_unit`), `coord_domain` (`coord_dom`) |
| formation, per instance | `i_position` (`i_pos`), `i_rotation` (`i_rot`), `i_scale` (`i_scl`), `i_pivot` (`i_piv`), `i_geometry` (`i_geo`), `i_resolution` (`i_res`) |
| viewport | `position` (`pos`), `projection` (`proj`), `background` (`bg`), `light_direction` (`light_dir`) |

- Both names in one block count as the same property set twice: the last one is
  used, with a warning.
- `patchProgram()` finds a property by either name and keeps the one the source
  uses. JSON that has both in one block is refused.
- Messages about a property use the name in the source.
- Two sketches that differ only in these names have different hashes.

**Language**

- A bare number works in every formation property: `scl = 0.5;` is `(0.5)`. It
  used to stop the formation from drawing.
- LATT is precise at any distance from the origin, up to two billion lattice
  cells, so noise can cover very large worlds. It used to turn into blocks from
  about a million. Values near the origin change by a tiny amount (far less
  than a colour step). `LATT.LOCAL` gives the old values and is a little faster.
  The coordinate's own `add`, `sub`, `mlt` and `div` are exact; other functions
  in it, and `P`, are still F32.
- New LATT lattices: `LINE` (1D, along x) and `TRI` (2D, equilateral triangles).
  `TRI` noise is finer than `RECT` and less aligned with the axes, and
  `LATT.TRI.MIN` gives hexagonal cells. They take every tag.
- New LATT tags `MIN`, `MAX` and `SUM` combine the lattice points around the
  coordinate without interpolating: 3 points on `LINE`, 9 on `RECT`, 13 on `TRI`,
  27 on `CUBE`. Cellular (Worley) noise is
  `LATT.MIN[mlt(C, 8)]{ len(sub(D, mlt(R, (0.5, 0.5, 0)))) }`.
- The words after `LATT` are tags: any order, each one optional. `LATT.LINEAR`
  and `LATT.LINEAR.CUBE` work, as does a macro that holds a few of them. Two
  tags of the same kind, such as `LATT.RECT.CUBE`, are an error. The compile
  errors are `UNKNOWN_LATTICE_TAG`, `CONFLICTING_LATTICE_TAGS` and
  `EXPECTED_LATTICE_TAG` (were `UNKNOWN_LATTICE_GEOMETRY` and `_BLEND`).
- A LATT inside another LATT or a reducer can use the outer `P`, `D`, `R`, `V`,
  `U` and `I` in fields, as it could in formations. So can a reducer inside a
  LATT or another reducer. The field used to be rejected.
- A bare number works as a LATT coordinate: `LATT[0.5]{ R }`.
- Several definitions can share a line: `&a = 1; &b = 2;`.
- `compile()` reports a wrong number of arguments, a `dim` that is negative, zero
  or larger than the GPU allows, and a name or property defined twice (a warning;
  the last one is used).
- `compile()` reports a `^` with no name after it, and an expression nested more
  than 256 levels deep. Both used to throw.
- `&name` is a macro everywhere. In the language feed its construct is `macro`
  (was `alias`); the compile errors are `UNKNOWN_MACRO` and `MALFORMED_MACRO`.

**Performance**

- I32 fields take a third less GPU memory and step as fast as F32. Fields and
  formations read their integers directly; the float copy made every step is gone.
- A 3D or I32 field that nothing reads uses one texture instead of two.
- A viewport drawn at several sizes (the canvas and a field, or two fields) keeps
  its depth buffers instead of making new ones every frame.

**Fixes**

- A field or formation that reads another one always ends up compiled for it as
  it is now, when that field is declared later, deleted, or changed mid-compile.
- An edit to a formation that is still compiling is no longer lost.
- A field edited while an earlier edit is still compiling always runs its `set`.
  It could stay at zero after a change of `mode`, or keep the old `set`.
- A formation keeps drawing its last good version while an edit compiles. It used
  to disappear for a few frames.
- `setOverlay()` and `overlay: false` hide the grid and axes whatever the grid
  type, and showing them again restores the type that was set.
- Reading a field or viewport as a PNG works in Deno. It used to throw.
- A missing field or viewport is reported once per compile, not every frame.

**JavaScript API**

- `getFieldTexture()` returns `scale`: a texel divided by it is the value. For an
  I32 field `view` is now a view of `texture`, which holds integers. It used to
  be the float copy.
- Programs as JSON: `programToJSON`, `programFromJSON`, and `patchProgram`, which
  edits part of a source and keeps the rest as written, comments included. Also
  as `utomata/json`.
- `whenCompiled()` waits for formations as well as fields.
- `init()` can be called more than once and returns the same result.
- `destroy()` during `init()` releases the GPU device, and `init()` rejects.
- `destroy()` during `runBatch()` ends the batch with `{ ok: false, destroyed: true }`.
- `compile()` before `init()` or after `destroy()` throws a clear error.
- The fly camera ignores keys typed into a text field or editor, and shortcuts.
- `emitGridState()` no longer throws.
- Viewport render passes have GPU labels, `Viewport <name> render` and
  `Viewport <name> axes`, as field passes do.

## 0.2.0-beta.0 (2026-12-22)

First public release.
