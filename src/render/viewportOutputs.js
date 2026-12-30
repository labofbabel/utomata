/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// viewportOutputs.js: what a drawing of a viewport writes besides, or instead
// of, its colour. A field that reads ^cam.depth or ^cam.normal gets them from
// the same pass, each into a texture that exists only if it is read.
//
// A set of outputs is a string such as "color", "depth" or "color+normal": it
// is the key of the pipelines that write it.

export const COLOR = "color";

/** Colour takes the format of the canvas. */
export const OUTPUT_FORMATS = { depth: "r32float", normal: "rgba16float" };

const ORDER = [COLOR, ...Object.keys(OUTPUT_FORMATS)];

export const outputsOf = (names) => ORDER.filter((o) => names.includes(o)).join("+");

export const hasOutput = (outputs, name) => outputs.split("+").includes(name);

/** One entry per output, at its @location; null where nothing is written. */
export function perOutput(outputs, make) {
   const list = ORDER.map((name) => (hasOutput(outputs, name) ? make(name) : null));
   while (list.at(-1) === null) list.pop();
   return list;
}

export const outputTargets = (outputs, colorFormat) =>
   perOutput(outputs, (name) => ({ format: OUTPUT_FORMATS[name] ?? colorFormat }));

/** The entry point that writes them. "fs" is colour alone. */
export const fragmentEntry = (outputs) => (outputs === COLOR ? "fs" : "fsOutputs");

/**
 * What fields read, by viewport: ["cam", "cam.depth"] → cam → "color+depth".
 * @returns {Map<string, string>}
 */
export function outputsByViewport(reads) {
   const byName = new Map();
   for (const read of reads) {
      const [name, output = COLOR] = read.split(".");
      if (!byName.has(name)) byName.set(name, []);
      byName.get(name).push(output);
   }
   return new Map([...byName].map(([name, outputs]) => [name, outputsOf(outputs)]));
}
