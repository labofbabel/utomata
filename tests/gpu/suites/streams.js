/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/streams.js — <name>, an input stream in a field.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, near } from "../harness.js";

export const title = "input streams";

export default async function streamsSuite({ check }) {
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   const row = (...values) => new Float32Array(values.flatMap((v) => [v, 0, 0, 1]));
   u.setStream("one", { kind: "osc" });
   u.setStream("two", { kind: "osc" });
   u.setStreamData("one", row(0.1, 0.2, 0.3, 0.4));
   u.setStreamData("two", row(0.5));

   u.compile(`
      &both = add(<one>, < two >);
      #A { dim = (4, 1); value_domain = REAL; run = <one>; }
      #B { dim = (4, 1); value_domain = REAL; run = &both; }
      #C { dim = (2, 2); value_domain = REAL; run = <two>.xxx; }
   `, { set: true });
   await u.whenCompiled();
   await u.runBatch({ ticks: 2 });

   const read = async (name) => {
      u.setOutput(name, { format: "RAW", onData: () => {} });
      const got = await u.emit(name, `#${name}`, {});
      return Array.from((Array.isArray(got) ? got[0] : got).values).filter((_, i) => i % 4 === 0);
   };
   const same = (got, want) => got.length === want.length && got.every((v, i) => near(v, want[i]));
   const expect = async (name, want, what) => {
      const got = await read(name);
      check(same(got, want), what, got.join(", "));
   };
   await expect("A", [0.1, 0.2, 0.3, 0.4], "a stream spreads over the field");
   await expect("B", [0.6, 0.7, 0.8, 0.9], "two streams, in a macro");
   await expect("C", [0.5, 0.5, 0.5, 0.5], "at another size, with a swizzle");

   u.setStreamData("one", row(0.9, 0.8, 0.7, 0.6));
   await u.runBatch({ ticks: 1 });
   await expect("A", [0.9, 0.8, 0.7, 0.6], "new data without a compile");
}
