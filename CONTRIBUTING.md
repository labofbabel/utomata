# Contributing

Thanks for your interest in utomata.

## Issues

Bug reports, questions and ideas are welcome as
[GitHub issues](https://github.com/labofbabel/utomata/issues). A good bug
report has:

- the smallest sketch (or page) that shows the problem;
- what you expected, and what happened instead, including any
  `compile.result` or `wgsl.diagnostic` messages;
- the utomata version (`UTOMATA_VERSION`), the browser or runtime, and the
  operating system and GPU.

## Pull requests

utomata is developed by one person, and pull requests are not being accepted
for now. If you have a fix, open an issue describing it; a small patch or
diff in the issue is welcome. This may change as the project grows.

## Working on the engine

```bash
npm install       # build tooling only; the engine has no dependencies
npm test          # the Node test suite, no GPU needed
npm run build     # dist/ (engine and feeder.json) and docs/LANGUAGE.md
npm run check     # are the generated files current, does the library import
npm run test:gpu  # the GPU suites; needs Deno and a GPU
```

The GPU suites also run in a browser: serve the repository root and open
`tests/gpu/`. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) is the map of the
source.

Conventions:

- Every source file starts with the MPL 2.0 notice. Files in `examples/` are
  public domain (CC0).
- `dist/` and `docs/LANGUAGE.md` are generated: change the
  lexicon or the source, then run `npm run build`.
- User-facing problems leave the engine as events (`compile.result`,
  `wgsl.diagnostic`); the host decides how to show them.

## License

By contributing, you agree that your contribution is licensed under the
[Mozilla Public License 2.0](LICENSE), the license of the engine.
