# Utomata Language Reference

> Generated from the Utomata lexicon, the same source the engine is built from, so it lists the language exactly as implemented. This is a dictionary rather than a tutorial: the manual at [utomata.net](https://utomata.net) explains the same vocabulary in prose.

The complete formal vocabulary of Utomata, organised by the construct each symbol belongs to. Syntax and usage are covered in the prose guides.

A value is three numbers. A shorter one repeats its last: `a`, `(a)` and `(a, a)` are `(a, a, a)`, and `(a, b)` is `(a, b, b)`. This holds for every value and coordinate. `dim` is the exception: a missing axis is 1 cell.

## Constructs

Top-level named forms. Each is written as its marker followed by a name you choose — `#heat`, `~mesh`, `$speed`.

| Construct | Description |
| --- | --- |
| `&macro` | reusable expression, expanded before compiling |
| `#field` | GPU-computed field |
| `~formation` | renderable geometry formation |
| `^viewport` | named camera / scene viewport |
| `$uniform` | runtime-controlled uniform parameter |
| `@trigger` | trigger block (in an expression, a legacy absolute-lookup token) |
| `<stream>` | input stream: pictures or signals from outside the program, read like a field |

## Fields

Declared inside a `#field { … }` block.

### Field values

Fixed values, set once in the `#field { … }` block. Not re-evaluated as the program runs.

| Property | Default | Description |
| --- | --- | --- |
| `dim` | `(256, 256, 1)` | grid dimensions (x, y, z) |
| `every` | `1` | advance the field once every N runtime ticks |
| `limit` |  | steps the field takes by itself, then it holds; 0 = only through step(). Default: no limit |
| `loop` | `0` | 1 = start again from set after `limit` steps |
| `scale` | `65536` | fixed-point scale (int mode); harmless for float |
| `eps` | `(0.0001, 0.0001, 0.0001)` | per-channel comparison tolerance for eql/lrg/sml (default 0.0001); plain numbers only |

### Field expressions

Evaluated for every element, on every step.

| Property | Default | Description |
| --- | --- | --- |
| `set` | `(0.0, 0.0, 0.0)` | initial value; evaluated once when the field is (re)seeded |
| `run` |  | per-step update expression |

### Field modes

Each of these takes one of a fixed set of values. The default applies when the property is omitted.

#### `mode`

field numeric type: F32 (default), I32 (deterministic fixed-point), F16 / U8 (narrower storage)

| Value | Description |
| --- | --- |
| `F32` *(default)* | 32-bit float — full precision (default) |
| `I32` | 32-bit fixed-point int — cross-device deterministic |
| `F16` | half-precision storage — half memory; float arithmetic |
| `U8` | unorm8 storage — quarter memory; UNIT domain only; 0 and 1 exact (binary CA) |

#### `value_domain`

interpretation domain of stored values

| Value | Description |
| --- | --- |
| `UNIT` | values normalized to 0..1 |
| `SIGNED` *(default)* | values normalized to −1..1 |
| `REAL` | unbounded real values |

#### `coord_domain`

interpretation domain of coordinates

| Value | Description |
| --- | --- |
| `UNIT` | coordinates mapped over 0..1 |
| `SIGNED` *(default)* | coordinates mapped over −1..1 |

#### `sample`

coordinate frame used for cross-field lookups

| Value | Description |
| --- | --- |
| `SOURCE` *(default)* | lookup offsets count cells of the field being read |
| `DEST` | lookup offsets count cells of the field being computed |

#### `bound`

out-of-bounds addressing policy

| Value | Description |
| --- | --- |
| `WRAP` *(default)* | wrap around to the opposite edge |
| `CLAMP` | clamp to the nearest edge |
| `ZERO` | out-of-bounds reads return 0 (absorbing/zero-padded edges) |

### Field built-ins

Identifiers available inside a field's `set` / `run` expressions, and metadata read from any field reference.

| Name | Role | Description |
| --- | --- | --- |
| `C` | coord | current cell coordinate of the containing field |
| `step` | value | global simulation step counter (scheduler tick); available in any expression |
| `#field.dim` | read | the field's grid dimensions (x, y, z); swizzleable, e.g. #A.dim.x |
| `#field.step` | read | the field's own advancement step (its run count), distinct from the global step; read in another field, the step #A is on at that moment, in whatever order the fields are written |

### Reducers

Traverse a region of a field and accumulate an expression at each visited cell: `#field.OP(lo, hi){ … }`.

#### Operators

| Name | Description |
| --- | --- |
| `SUM` | sum of the visited values |
| `AVG` | mean of the visited values |
| `MIN` | per-channel minimum of the visited values |
| `MAX` | per-channel maximum of the visited values |

#### Region shapes

| Name | Description |
| --- | --- |
| `BOX` *(default)* | axis-aligned region between two corners; an axis with zero extent is not iterated (1D/2D/3D) |
| `RAD` | radial region from a per-axis radius — disc, sphere or ellipsoid; a zero axis is not iterated (1D/2D/3D) |

#### Body identifiers

| Name | Type | Description |
| --- | --- | --- |
| `V` | value | value currently visited in the reduced field (ref: V) |
| `U` | coord | the visited cell, in the reduced field's coordinates (ref: U) |
| `I` | coord | the visited cell, in the computing field's coordinates (ref: I) |

### Lattice

Evaluate an expression at regular lattice points and blend the results: `LATT[coord]{ … }`.

Tags change how it works: `LATT.CUBE[coord]{ … }`, `LATT.LINEAR.CUBE[coord]{ … }`. They go in any order, at most one from each group below; a group's default applies when none is given.

#### Families

| Name | Description |
| --- | --- |
| `LATT` | evaluates its body at the lattice points around a coordinate and blends the results |

#### Geometries

| Name | Description |
| --- | --- |
| `LINE` | 1D lattice along x — linear over the 2 neighbouring points |
| `RECT` *(default)* | 2D rectangular lattice — bilinear over the cell's 4 corners |
| `TRI` | 2D lattice of equilateral triangles, points one unit apart — over the triangle's 3 corners; hexagonal cells with MIN |
| `CUBE` | 3D cubic lattice — trilinear over the cell's 8 corners |

#### Blend modes

| Name | Description |
| --- | --- |
| `LINEAR` | linear interpolation between lattice points |
| `CUBIC` | cubic (smoothstep) interpolation |
| `QUINTIC` *(default)* | quintic interpolation (smoothest) |
| `MIN` | per-channel minimum over the nearest point and those around it, not interpolated (cellular noise) |
| `MAX` | per-channel maximum over the same points |
| `SUM` | sum over the same points; seamless when the body fades to 0 within 1.5 cells of the point |

`MIN`, `MAX` and `SUM` visit more points than a blend: 3 on `LINE`, 9 on `RECT`, 13 on `TRI`, 27 on `CUBE`. They return the combined value only. To use the nearest point itself, for its colour or position, visit the points again with `SUM` and count only the one whose distance equals the `MIN`.

#### Precision

| Name | Description |
| --- | --- |
| `GLOBAL` *(default)* | equally precise at any distance from the origin, up to two billion lattice cells |
| `LOCAL` | a little faster; precise within a few thousand lattice cells of the origin |

#### Body identifiers

| Name | Type | Description |
| --- | --- | --- |
| `P` | coord | current lattice-point position |
| `D` | coord | offset from the lattice point to the evaluated coordinate |
| `R` | value | deterministic random value at the lattice point |

## Formations

Declared inside a `~formation { … }` block.

### Formation values

Fixed values, set once in the `~formation { … }` block. Not re-evaluated as the program runs.

| Property | Default | Description |
| --- | --- | --- |
| `dim` | `(1, 1, 1)` | formation-domain dimensions |
| `i_geometry` | `(1, 0, -0.4615385)` | custom instance geometry form [profile, bias, silhouette], plain numbers only; overrides shape |
| `i_resolution` | `(0, 2, 0)` | custom instance geometry resolution [rings, segments, twist], plain numbers only; overrides shape |

### Formation expressions

Evaluated for every element, on every step.

| Property | Default | Description |
| --- | --- | --- |
| `color` | `(1.0, 1.0, 1.0)` | per-element colour expression |
| `displace` | `C` | surface displacement expression |
| `position` | `(0.0, 0.0, 0.0)` | whole-formation position offset |
| `rotation` | `(0.0, 0.0, 0.0)` | whole-formation rotation |
| `scale` | `(1.0, 1.0, 1.0)` | whole-formation scale |
| `i_position` | `C` | per-instance position expression; arr(a, b) stretches the instance from a to b |
| `i_rotation` | `(0.0, 0.0, 0.0)` | per-instance rotation expression |
| `i_scale` | `(1.0, 1.0, 1.0)` | per-instance scale expression |
| `i_pivot` | `(0.0, 0.0, 0.0)` | per-instance pivot point (rotation/scale centre, in primitive-local space) |
| `i_texture` |  | a field or input stream shown on each instance as a picture, laid flat over it from the front and multiplied by color; its name only, e.g. #A |

### Formation modes

Each of these takes one of a fixed set of values. The default applies when the property is omitted.

#### `type`

formation topology (surface vs instances)

| Value | Description |
| --- | --- |
| `SURFACE` *(default)* | connected quad-grid surface over the domain |
| `INSTANCE` | one primitive per domain element |

#### `shape`

instance primitive shape (lazy default QUAD downstream)

| Value | Description |
| --- | --- |
| `CUBE` | unit cube |
| `QUAD` *(default)* | flat quad (default; tiles to the surface span) |
| `CONE` | cone |
| `ICO` | icosphere (subdivided sphere) |
| `SPHERE` | sphere |

#### `rotation_unit`

how rotation values are interpreted

| Value | Description |
| --- | --- |
| `TAU` *(default)* | raw radians; TAU radians is one full turn |
| `SIGNED` | normalized signed turn; -1.0..1.0 maps to -PI..PI radians |
| `UNIT` | normalized turn; 0.0..1.0 maps to 0..TAU radians |

#### `coord_domain`

how the C/UV projection coordinate maps (UNIT 0..1 vs SIGNED −1..1)

| Value | Description |
| --- | --- |
| `UNIT` | coordinates mapped over 0..1 |
| `SIGNED` *(default)* | coordinates mapped over −1..1 |

#### `shade`

surface normal shading: FACE (faceted) or SMOOTH (interpolated)

| Value | Description |
| --- | --- |
| `FACE` *(default)* | faceted: per-face geometric normal (screen-space derivatives) |
| `SMOOTH` | interpolated per-vertex normals from the displaced surface |

#### `filter`

field-sampling filter for rendering: NEAREST or INTERP (bilinear)

| Value | Description |
| --- | --- |
| `NEAREST` *(default)* | read the nearest texel (no filtering) |
| `INTERP` | bilinear-filter the sampled field (smooth low-res rendering) |

#### `sample`

coordinate frame used for cross-field lookups

| Value | Description |
| --- | --- |
| `SOURCE` *(default)* | lookup offsets count cells of the field being read |
| `DEST` | lookup offsets count cells of the field being computed |

#### `cull`

backface culling for instance primitives: AUTO (closed solids cull back, QUAD/custom both sides), or force NONE/BACK/FRONT

| Value | Description |
| --- | --- |
| `AUTO` *(default)* | derive from primitive: closed solids cull back, flat/custom render both sides |
| `NONE` | render both faces (no culling) |
| `BACK` | cull back faces |
| `FRONT` | cull front faces |

### Formation built-ins

Identifiers available inside a formation's expressions.

| Name | Role | Description |
| --- | --- | --- |
| `C` | coord | formation surface UV coordinate |
| `step` | value | global simulation step counter (scheduler tick); available in any expression |

## Viewports

Declared inside a `^viewport { … }` block. `projection` is `(near, far, fov)`; a fov of `0` selects orthographic projection, nonzero selects perspective.

### Viewport expressions

One value for the whole viewport, evaluated each time it is drawn, e.g. `look = mlt(#A[0, 0], 0.02)`. There is no cell to compute for, so `C` is not available, a lookup names its cell in `[ ]`, and a reducer its region. A viewport cannot read another viewport.

Moving the camera by hand takes over from `position`, `look` and `up` until the view is reset.

| Property | Default | Description |
| --- | --- | --- |
| `position` | `(0, 0, 2.4142)` | camera position |
| `look` | `(0, 0, 0)` | camera look-at point |
| `up` | `(0, 1, 0)` | camera up vector |
| `projection` | `(0.1, 100, 0.5)` | (near, far, fov); fov 0 = orthographic |
| `background` | `(0.05, 0.05, 0.15)` | background colour |
| `light` | `(0, 0, 0)` | key/diffuse light colour; several lights: arr(a, b, …) |
| `fill` | `(1, 1, 1)` | ambient/fill light colour |
| `light_direction` | `(1, -1, -0.5)` | directional light direction; one for each light: arr(a, b, …) |

### Reading a viewport

A field reads a viewport as a picture of the field's own size.

| Form | Gives |
| --- | --- |
| `^cam` | colour |
| `^cam.depth` | distance from the camera along its view, in world units; the far plane where nothing is drawn |
| `^cam.normal` | direction the surface faces, in the world, on the side that is lit; 0 where nothing is drawn |

Each takes coordinates like a field: `^cam.depth(1, 0)` is one cell to the right, `^cam.depth[0, 0]` a fixed place. The picture ends at its edge, whatever the field's `bound`. Depth has the same value in `x`, `y` and `z`. A field keeps values within its `value_domain`: store distances with `REAL` and normals with `SIGNED` or `REAL`.

```uto
#photo { run = mix(^cam, (0.8, 0.8, 0.9), clp(div(^cam.depth, 5), 0, 1)); }   // haze
```

Fields and formations also read where its camera is, one value for the whole viewport:

| Form | Gives |
| --- | --- |
| `^cam.position` | where the camera is, also after it was moved by hand |
| `^cam.look` | the point the camera looks at, also after it was moved by hand |
| `^cam.up` | the camera's up direction, of length 1 |
| `^cam.projection` | the camera's (near, far, fov) |

In a field it is the camera of the picture `^cam` has in the same step, so a field that moves the camera reads the place of the step before. In a formation it is the camera as the picture is drawn. A viewport cannot read another viewport.

### Lights

A viewport has up to four directional lights, which add up. List them with `arr`, one row for each: `light` takes the colours and `light_direction` the directions, in the same order. A single value in either one is used for all.

```uto
^main {
  light = arr((1, 0.9, 0.7), (0.1, 0.2, 0.5));
  light_direction = arr((1, -1, -0.5), (-1, 0, -1));
}
```

Each row is an expression. `arr` can only be the whole value of these two properties, or of `i_position` in a formation, where `arr(a, b)` stretches an instance from one point to the other.

## Short names

These properties also have a short name, which works the same:

| Property | Short |
| --- | --- |
| `value_domain` | `val_dom` |
| `coord_domain` | `coord_dom` |
| `color` | `col` |
| `displace` | `disp` |
| `position` | `pos` |
| `rotation` | `rot` |
| `scale` | `scl` |
| `i_position` | `i_pos` |
| `i_rotation` | `i_rot` |
| `i_scale` | `i_scl` |
| `i_pivot` | `i_piv` |
| `i_texture` | `i_tex` |
| `i_geometry` | `i_geo` |
| `i_resolution` | `i_res` |
| `rotation_unit` | `rot_unit` |
| `projection` | `proj` |
| `background` | `bg` |
| `light_direction` | `light_dir` |

## Triggers

### Conditions

A `@on(…)` predicate compares runtime state. The accepted vocabulary:

| Predicate | Tokens | Operators |
| --- | --- | --- |
| Field step property | `step` | `==` |
| Global clock identifiers | `step`, `tick` | `==` |
| Single cell, `#A[x, y].x > 0.5` | `x`, `y`, `z` | `<`, `>` |

### Timing

Conditions are tested once per step, after the step has finished and all of them on the same state. The actions then run in source order, before the next step begins. So the delay is always the same, whatever the condition, the speed or the kind of run: a condition that becomes true on step `N` has its effect on step `N + 1`. After `set(#A)`, step `N + 1` shows the seed, other fields read the seed on it too, and `run` starts from the step after it.

- A condition on a cell or `step == N` fires once, when it becomes true, and again only after it has been false. `step % N == P` fires on every matching step.
- A cell is compared as the 32-bit number it holds. A field with a coarser format rounds first: `0.5` in a `U8` field is `0.50196`, which is `> 0.5`. Put the threshold between two values the field can hold, as in `> 9.5` for a count that should reach 10.
- Testing a cell makes the program wait for the GPU after each step. This costs time, never accuracy.

### Actions

Actions a trigger may dispatch when its condition is met.

| Action | Phase | Description |
| --- | --- | --- |
| `set(#field)` | immediate | re-apply a field's set (seed) expression |
| `run(#field)` | immediate | resume a stopped field (clears its pause; does not itself advance it). run(#A, &other) also puts another rule in place of its run, from the next step on |
| `stop(#field)` | immediate | stop a field from advancing |
| `step(#field)` | immediate | advance a field one step at once, even while stopped or off its rate beat; does not resume it. step(#A, 20) makes 20 steps, one after the other |
| `emit(…)` | drain | emit a field read to an output channel: the whole field, or one cell at [x], [x,y] or [x,y,z]; with the key omitted (emit(#A[0,0])) emits a plain text output.text event instead |
| `flush(…)` | drain | commit pending output rows and await writes; continue the run |
| `end(…)` | drain | await output finalization and finish the batch; later actions do not run |
| `next(…)` | drain | advance the next host-defined input configuration; next(name) advances only that binding |
| `halt(…)` | drain | stop the clock until an external resume() |

## Operators

All operators take and return three-channel values; mathematically scalar results are splatted to all channels. Short spellings are canonical.

### Arithmetic

| Signature | Description |
| --- | --- |
| `add(a, b, …)` | sum of one or more values, per channel; one arg is identity |
| `sub(a, b)` | a − b, per channel; one arg is identity |
| `mlt(a, b, …)` | product of one or more values, per channel; one arg is identity |
| `div(a, b)` | a ÷ b, per channel; one arg is identity |
| `pow(a, b)` | a raised to the power b |
| `sqt(a)` | square root |
| `log(a)` | natural logarithm |
| `mod(a, b)` | a modulo b |
| `frc(a)` | fractional part (a − floor(a)) |
| `flr(a)` | floor (round down) |
| `cil(a)` | ceiling (round up) |
| `rnd(a)` | round to nearest integer |
| `abs(a)` | absolute value |
| `sgn(a)` | sign: −1, 0, or 1 |

### Comparison

| Signature | Description |
| --- | --- |
| `eql(a, b)` | equal → 1, else 0 (per channel) |
| `lrg(a, b)` | a > b → 1, else 0 (per channel) |
| `sml(a, b)` | a < b → 1, else 0 (per channel) |
| `min(a, b, …)` | one arg: minimum vector component splatted; multiple args: per-channel minimum |
| `max(a, b, …)` | one arg: maximum vector component splatted; multiple args: per-channel maximum |

### Trigonometry

| Signature | Description |
| --- | --- |
| `sin(a)` | sine (radians) |
| `cos(a)` | cosine (radians) |
| `tan(a)` | tangent (radians) |
| `asn(a)` | arcsine (radians) |
| `acs(a)` | arccosine (radians) |
| `atn(a, b)` | arctangent; atn(y, x) for two args |

### Vector

| Signature | Description |
| --- | --- |
| `dot(a, b)` | dot product (splat to all channels) |
| `dst(a, b)` | distance between a and b |
| `len(a)` | vector length |
| `nrm(a)` | normalize to unit length |
| `aim(a)` | rotation that aims along a direction |
| `x(a)` | select the x component and splat it to all channels |
| `y(a)` | select the y component and splat it to all channels |
| `z(a)` | select the z component and splat it to all channels |
| `sum(a)` | sum vector components, splatted to all channels |
| `avg(a, b, …)` | one arg: average vector components splatted; multiple args: per-channel average |

### Domain

| Signature | Description |
| --- | --- |
| `dom_idx(a, b)` | domain partition index: floor(P ÷ span) |
| `dom_phs(a, b)` | domain phase: positive offset of P inside span, in [0, span) *(alias: `wrp`)* |
| `dom_del(a, b, c)` | shortest signed displacement from A to B across periodic spans |
| `fof(a, b)` | linear falloff: 1 at distance 0, 0 at radius and beyond |
| `idx(a, b)` | place → cell number: which cell of this field (or formation) a place falls in, per axis, in whole steps from 0; idx(C) is the current cell. idx(p, #A.dim) counts the cells of #A |
| `xdi(a, b)` | cell number → place: the center of that cell, in this field's (or formation's) coord_domain; the inverse of idx. xdi(k, #A.dim) is the place of cell k of #A, as in #A[xdi(k, #A.dim)] |
| `pick(a, b, …)` | pick(i, e0, e1, …): the expression numbered round(i.x), clamped to the choices; pick(idx(C).z, …) chooses by layer. A field computes a costly choice only where it is chosen |
| `clp(a, b, c)` | clamp into a range (lo,hi — or 0..hi) |
| `mix(a, b, c)` | linear interpolate a→b by t |
| `rmp(a, b, c, …)` | linear ramp: rmp(p, stop, stop, ...) samples evenly spaced stops by normalized p |
| `hsl(a, b, c)` | convert RGB → HSL; accepts one RGB vector or r,g,b |
| `rgb(a, b, c)` | convert HSL → RGB; accepts one HSL vector or h,s,l |

### Random

| Signature | Description |
| --- | --- |
| `rand(a, b, c)` | deterministic per-cell random from a seed, [0,1) |
| `srand(a, b, c)` | signed deterministic per-cell random from a seed, [−1,1) |

## Constants

Reserved value identifiers, available as bare names in any expression.

| Name | Description |
| --- | --- |
| `PI` | π ≈ 3.14159 |
| `TAU` | τ = 2π ≈ 6.28319 (one full turn) |
| `TWO_PI` | synonym of TAU *(legacy)* |
| `HALF_PI` | π/2 ≈ 1.5708 |

## Input streams

Read like a field: `<webcam>`, `<webcam>(1, 0)`, `<webcam>[0, 0]`, `<webcam>.AVG[-1, 1]`, `<webcam>.dim`. These are built in, and are 0 while they are off. A page can feed others under names of its own.

| Name | Description |
| --- | --- |
| `<webcam>` | the camera |
| `<mic>` | the microphone, as a row of cells: `x`, how strong each frequency is (0 to 1, low to high); `y`, the waveform (−1 to 1); `z`, how loud it is as a whole (0 to 1) |
