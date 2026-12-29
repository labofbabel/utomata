# Utomata

A GPU engine and a small language for building and exploring generative
systems: cellular automata, procedural fields, emergent formations.

You write a sketch in a few lines of UtoLang. Utomata compiles it to WGSL and
runs it on the GPU with WebGPU. It has no dependencies.

**Status: beta.** The API and the language can still change between versions.
Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Install

```bash
npm install utomata
```

Or, without a bundler, import the single-file build from a CDN:

```js
import { Utomata } from "https://cdn.jsdelivr.net/npm/utomata@0.2.0-beta.0/dist/utomata.min.js";
```

It is one ES module with no dependencies; you can also download it and serve
it next to your page.

## A first sketch

Conway's Game of Life, on a page with a `<canvas>`:

```html
<canvas id="view" width="512" height="512"></canvas>

<script type="module">
import { Utomata } from "utomata";   // or the CDN URL above

const u = new Utomata({ canvas: document.getElementById("view"), overlay: false });
await u.init();

u.compile(`
/////////////////////////////////////////
// Conway’s Game of Life
// wikipedia.org/wiki/Conway%27s_Game_of_Life
////////////////////////////////////////

// Moore Neighborhood
&V9 = #.SUM((-1, -1), (1, 1));
&V8 = sub(&V9, #); // without self

#GOL{
  dim = (256, 256);
  // config - 10% alive
  set = sml(rand(1), 0.1);
  // algorithm
  run = max(eql(&V8, 3), eql(&V9, 3));
}

~vis{ color = #GOL;}

`, { set: true });

await u.whenCompiled();
u.start();
</script>
```

- `&V9` and `&V8` are macros: `#.SUM` adds up the 3×3 block around a cell,
  and subtracting `#`, the cell itself, leaves its eight neighbours.
- `#GOL` is a **field**, a grid of cells on the GPU. `set` is how it starts,
  `run` is how each cell changes on every step.
- `~vis` is a **formation**, a surface coloured by the field.

Drag to orbit, scroll to zoom.

## Requirements

A browser with WebGPU: Chrome or Edge 113+, or Safari 26+. The page must be
served from `https://` or `localhost`. The engine also runs in Web Workers and
in Deno.

## Documentation

- [utomata.net](https://utomata.net): the language, guides and examples
  ([llms.txt](https://utomata.net/llms.txt) for coding agents)
- [API](docs/API.md): constructing, compiling, live inputs, reading data
  back, events, sharing a GPU device with three.js
- [Language reference](docs/LANGUAGE.md): every construct, operator and
  built-in, generated from the lexicon
- [`examples/`](examples/): small single-file pages, from one canvas to
  three.js scenes, workers and webcam input

## Working on the engine

```bash
npm install       # build tooling only
npm test          # the test suite, no GPU needed
npm run build     # dist/ (engine and feeder.json) and docs/LANGUAGE.md
npm run check     # is the feed current, does the library import
npm run test:gpu  # the GPU suites; needs Deno and a GPU
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) is the map of the source. Bug
reports are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), and
[SECURITY.md](SECURITY.md) for anything security-related.

## License

The engine is [MPL 2.0](LICENSE). You can use Utomata in any project, open or
closed. If you distribute changes to Utomata's own files, publish those files
under the same license.

The code in [`examples/`](examples/) is [public domain (CC0)](examples/LICENSE):
copy it into your own work freely.

Formation labels use the Dogica font by Roberto Mocci, under the
[SIL Open Font License 1.1](src/assets/Dogica-OFL.txt).
