/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/streams.js — <name>, an input stream: read like a field,
// 0 while nothing feeds it, and at whatever size its source has.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, near, problems } from "../harness.js";

export const title = "input streams";

const F = "value_domain = REAL;";

export default async function streamsSuite({ check }) {
   const u = new Utomata({ device: await gpuDevice() });
   await u.init();
   const row = (...values) => new Float32Array(values.flatMap((v) => [v, 0, 0, 1]));

   const read = async (name, channel = 0) => {
      u.setOutput(name, { format: "BIN", onData: () => {} });
      const got = await u.emit(name, `#${name}`, {});
      return Array.from((Array.isArray(got) ? got[0] : got).values).filter((_, i) => i % 4 === channel);
   };
   const expect = async (what, name, want, channel) => {
      const got = await read(name, channel);
      check(got.length === want.length && got.every((v, i) => near(v, want[i])), what, got.join(", "));
   };
   const sketch = async (source) => {
      const errors = problems(u.compile(source, { set: true }));
      await u.whenCompiled();
      await u.runBatch({ ticks: 2 });
      return errors.map((e) => `${e.code} ${e.message}`);
   };

   // Compiled before anything feeds it.
   const READS = `
      &both = add(<row>, < two >);
      #row { dim = (4, 1); ${F} run = 9; }
      #A { dim = (4, 1); ${F} run = <row>; }
      #B { dim = (4, 1); ${F} run = &both; }
      #C { dim = (2, 2); ${F} run = <two>.xxx; }
      #D { dim = (4, 1); ${F} run = <row>(1, 0); }
      #E { dim = (4, 1); ${F} run = <row>[mlt(C, -1)]; }
      #F { dim = (2, 1); ${F} run = <row>[-0.75, 0].x; }
      #G { dim = (4, 1); ${F} run = <row>.SUM[-1, 1]; }
      #H { dim = (4, 1); ${F} run = <row>.SUM((-1, -1), (1, 1)); }
      #I { dim = (4, 1); ${F} run = <row>.MAX.RAD(1.5); }
      #J { dim = (4, 1); ${F} run = <row>.SUM.RAD[0, 9]{ mlt(V, 2) }; }
      #K { dim = (2, 1); ${F} run = <row>.dim; }
      #L { dim = (4, 1); mode = I32; value_domain = UNIT; run = <row>; }
      #M { dim = (4, 1); ${F} sample = DEST; run = <row>.SUM((-1, 0), (1, 0)); }`;
   const said = await sketch(READS);
   check(said.length > 0 && said.every((m) => /MISSING_STREAM .*nothing feeds <(row|two)>, so it reads 0/.test(m)), "says that nothing feeds it", said[0]);
   check(String(u.getUsedStreams().sort()) === "row,two", "lists the streams in use", u.getUsedStreams().join());
   check(u.getStreamNames().length === 0, "and has none of its own");
   await expect("an unfed stream is 0", "A", [0, 0, 0, 0]);
   await expect("its reducer too", "G", [0, 0, 0, 0]);

   const feed = async (values, what) => {
      u.setStreamData("row", row(...values));
      u.setStreamData("two", row(0.5));
      await u.runBatch({ ticks: 1 });
      const at = (i) => values[Math.min(values.length - 1, Math.max(0, i))];
      const wrap = (i) => values[(i + values.length) % values.length];
      const sum = values.reduce((a, b) => a + b, 0);
      const each = (f) => values.map((_, i) => f(i));
      await expect(`${what}: bare`, "A", values);
      await expect(`${what}: two in a macro`, "B", values.map((v) => v + 0.5));
      await expect(`${what}: at another size`, "C", [0.5, 0.5, 0.5, 0.5]);
      await expect(`${what}: an offset`, "D", each((i) => wrap(i + 1)));
      await expect(`${what}: a position for each cell`, "E", [...values].reverse());
      await expect(`${what}: one position`, "F", [at(0), at(0)]);
      await expect(`${what}: a sum of it all`, "G", [sum, sum, sum, sum]);
      await expect(`${what}: a window, on its one row once`, "H", each((i) => wrap(i - 1) + at(i) + wrap(i + 1)));
      await expect(`${what}: a round window`, "I", each((i) => Math.max(wrap(i - 1), at(i), wrap(i + 1))));
      await expect(`${what}: a round region`, "J", [2 * sum, 2 * sum, 2 * sum, 2 * sum]);
      await expect(`${what}: its size`, "K", [values.length, values.length]);
      await expect(`${what}: in I32`, "L", values);
      await expect(`${what}: a window in cells of the field`, "M", each((i) => wrap(i - 1) + at(i) + wrap(i + 1)));
   };
   await feed([0.1, 0.2, 0.3, 0.4], "fed after compiling");
   await feed([0.4, 0.1, 0.25, 0.3], "new data");
   check((await read("row")).every((v) => v === 9), "#row stays a field beside <row>");
   check((await sketch(READS)).length === 0, "fed, there is nothing to say");
   await feed([0.1, 0.2, 0.3, 0.4], "compiled again");

   // Another size while it runs, with no compile.
   u.setStreamData("row", row(1, 2, 3, 4, 5, 6, 7, 8));
   await u.runBatch({ ticks: 1 });
   await expect("a longer row: its size", "K", [8, 8]);
   await expect("a longer row: all of it", "G", [36, 36, 36, 36]);

   u.deleteStream("row");
   await u.runBatch({ ticks: 1 });
   await expect("0 again once it is gone", "A", [0, 0, 0, 0]);

   // The clock is not a stream's, and a viewport has no cell of its own.
   const errors = async (source) => problems(u.compile(source)).map((e) => e.message).join();
   check(/<mic> has no step/.test(await errors(`#A { run = <mic>.step; }`)), "no step");
   check(/give <mic> the cell to read, e.g. <mic>\[0, 0\]/.test(await errors("^v { background = <mic>; } ~s { color = 1; }")), "a viewport names the cell");

   // Built-in names: quiet, not warned about; and off without a camera.
   check(await errors(`#A { run = add(<webcam>, <mic>); }`) === "", "<webcam> and <mic> are known");
   for (const open of ["openWebcam", "openMic"]) {
      const why = await u[open]().then(() => "", (e) => e.message);
      check(new RegExp(`${open}: no camera or microphone here`).test(why), `${open}() says why it cannot`, why);
      const old = await u[open]("cam").then(() => "", (e) => e.message);
      check(/takes options/.test(old), `${open}("cam") is not a name`, old);
   }
   check(u.closeWebcam() === false && u.closeMic() === false, "closing what is off");

   // In a formation and a viewport.
   u.setStreamData("one", row(0.25, 0.5, 0.75, 1));
   const seen = await errors(`
      ~s { dim = (4, 1); color = <one>; }
      ~t { type = INSTANCE; dim = 4; i_scale = <one>.MAX[-1, 1]; color = <one>(1, 0); }
      ^v { background = <one>[-0.75, 0]; zoom = 1; }
      #P { dim = (4, 4); run = ^v; }`);
   check(!/stream|<one>/.test(seen), "compiles in formations and viewports", seen);
   u.compile("^v { background = <one>[-0.25, 0]; } #P { dim = (4, 4); value_domain = REAL; run = ^v; }", { set: true });
   await u.whenCompiled();
   await u.runBatch({ ticks: 4 });
   const seenBy = await read("P");
   check(seenBy.every((v) => near(v, 0.5, 0.01)), "a viewport's background", seenBy.slice(0, 4).join(", "));

   await holding({ check });
}

// A batch reads one frame of a live stream, the one at its start, whether or
// not the engine's loop runs; and the loop can be held.
async function holding({ check }) {
   const wait = (ms) => new Promise((done) => setTimeout(done, ms));
   const u = new Utomata({ device: await gpuDevice(), clock: "auto" });
   await u.init();
   let frames = 0;
   u.setStreamData("live", new Float32Array([0, 0, 0, 1]));
   u.getStream("live").setSource({ read: () => new Float32Array([++frames, 0, 0, 1]) });
   // #lo and #hi: the smallest and the largest value since the set.
   u.compile(`
      #lo { dim = 1; value_domain = REAL; set = 1e6; run = min(#, <live>.x); }
      #hi { dim = 1; value_domain = REAL; set = -1; run = max(#, <live>.x); }`, { set: true });
   const read = async (name) => {
      u.setOutput(name, { format: "BIN", onData: () => {} });
      const got = await u.emit(name, `#${name}`, {});
      return (Array.isArray(got) ? got[0] : got).values[0];
   };
   await u.whenCompiled();
   const first = [await read("lo"), await read("hi")];
   check(near(first[0], 1e6) && near(first[1], -1), "whenCompiled(): the first values can be read", first.join(", "));

   for (let batch = 1; batch <= 2; batch++) {
      u.reset();
      await u.runBatch({ ticks: 20, awaitEvery: 4 });
      const [lo, hi] = [await read("lo"), await read("hi")];
      check(frames === batch && lo === batch && hi === batch, `batch ${batch} without a loop: one frame, a new one`, `${lo}..${hi}, ${frames} frames`);
   }

   u.setRate(60);
   u.start();
   await wait(200);
   check(frames > 4, "the loop feeds the stream", `${frames} frames`);
   u.reset();
   await u.runBatch({ ticks: 60, awaitEvery: 1 });
   u.pause();
   const [lo, hi] = [await read("lo"), await read("hi")];
   check(lo > 0 && lo === hi, "a batch beside a running loop: one frame", `${lo}..${hi}`);
   u.play();

   check(u.isLoopEnabled() && u.enableLoop(false) === false && !u.isLoopEnabled(), "enableLoop(false)");
   await wait(50);
   const { step, playing } = u.getRuntimeState(), held = frames;
   await wait(300);
   check(frames === held && u.getRuntimeState().step === step, "held: no frames, no steps", `${frames - held} frames`);
   check(playing === true, "and it still counts as playing", JSON.stringify(playing));
   u.start();
   await wait(50);
   check(frames === held, "start() leaves it held");
   await u.stepOnce();
   check(u.getRuntimeState().step === step + 1, "stepOnce() still works");
   u.enableLoop(true);
   await wait(60);
   const now = u.getRuntimeState().step;
   check(now <= step + 1 + 8, "on again: from the same step, without catching up", `${now - step - 1} steps`);
   await wait(200);
   check(u.getRuntimeState().step > now, "and it runs");
   u.destroy();
   check(u.enableLoop(true) === true, "after destroy() nothing starts");
}
