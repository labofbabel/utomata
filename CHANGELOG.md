# Changelog

What changed in each version of Utomata: the language, the JavaScript API, and
anything that can change how an existing sketch looks. Newest first.

## Unreleased

**Can change how a sketch looks** (`mode = I32` fields only)

- `step`, `#A.step` and `#A.dim` now have their real value in I32 fields, as in
  F32. They were read as almost 0, so `mlt(step, 0.1)` did nothing. `rand(step)`
  gives the same pattern as before; a seed computed from `step`, such as
  `rand(add(step, 1))`, gives a new one.
- `AVG` in I32 is correct over 32768 cells or more, and over large sums. `SUM`
  stops at the end of the I32 range (about ±32768) instead of wrapping around.
- Numbers above 32767 in an I32 field stop at the end of the range. They used to
  stop the field from compiling.

**Language**

- Several definitions can share a line: `&a = 1; &b = 2;`.
- `compile()` reports a wrong number of arguments, a `dim` that is negative, zero
  or larger than the GPU allows, and a name or property defined twice (a warning;
  the last one is used).

**JavaScript API**

- Programs as JSON: `programToJSON`, `programFromJSON`, and `patchProgram`, which
  edits part of a source and keeps the rest as written, comments included. Also
  as `utomata/json`.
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
