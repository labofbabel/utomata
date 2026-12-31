/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/program-state.js: what compile(), whenCompiled(),
// getProgramState() and `program.state` say of each block, through edits.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, readWhole } from "../harness.js";

export const title = "The state of the program: what runs, and why";

const GOOD = `&k = 0.5;
$gain = 1;
#a { dim = 4; value_domain = REAL; run = &k; }
#b { dim = 4; value_domain = REAL; run = mlt(#a, 2); }
~f { color = #a; }
^v { background = #a[0, 0]; }
@t(step == 100) { stop(#b); }
`;
const edit = (from, to, text = GOOD) => {
   if (!text.includes(from)) throw new Error(`no "${from}" in the sketch`);
   return text.replace(from, to);
};
const TOO_LONG = `add(${Array(400).fill("#a[0, 0]").join(", ")})`;
const MISSING = edit("mlt(#a, 2); }", "mlt(#a, 2) }");   // no ; in #b

/** "#a:previous!" for each block that is not simply current; ! changed, + added, - removed. */
const short = (state) => state.blocks
   .map((b) => `${b.id}:${b.state}${{ added: "+", changed: "!", removed: "-" }[b.change] ?? ""}`)
   .filter((text) => !text.endsWith(":current")).join(" ");
const codes = (state) => [...state.messages, ...state.blocks.flatMap((b) => b.messages)]
   .map((m) => `${m.block ?? "-"} ${m.severity} ${m.code ?? ""}`.trim()).join(", ");

// [label, the edit, blocks, messages]: each after GOOD, once the GPU is done
const EDITS = [
   ["no change", GOOD, "", ""],
   ["only layout and comments", GOOD.replace("run = &k;", "// more\n   run  =  &k;"), "", ""],
   ["a new rule", edit("mlt(#a, 2)", "mlt(#a, 3)"), "#b:current!", ""],
   ["a macro, and the block that holds it", edit("&k = 0.5", "&k = 0.6"), "&k:current! #a:current!", ""],
   ["a uniform", edit("$gain = 1", "$gain = 2"), "$gain:current!", ""],
   ["a trigger", edit("step == 1", "step == 2"), "@t:current!", ""],
   ["a new block", `${GOOD}#c { dim = 4; run = #b; }`, "#c:current+", ""],
   ["a block taken out", edit("~f { color = #a; }", ""), "", ""],
   ["an unknown function, a field", edit("mlt(#a, 2)", "foo(#a)"), "#b:previous!", "#b error UNKNOWN_FUNCTION"],
   ["an unknown function, a formation", edit("color = #a", "color = foo(#a)"), "~f:previous!", "~f error UNKNOWN_FUNCTION"],
   ["an unknown function, a viewport", edit("background = #a[0, 0]", "background = foo(1)"), "^v:previous!", "^v error UNKNOWN_FUNCTION"],
   ["an unknown macro", edit("mlt(#a, 2)", "&no"), "#b:previous!", "#b error UNKNOWN_MACRO"],
   ["an unknown property is left out", edit("color = #a;", "color = #a; colour = 1;"), "~f:current!", "~f error UNKNOWN_PROPERTY"],
   ["an unknown field", edit("color = #a", "color = #no"), "~f:current!", "~f warning MISSING_FIELD_REFERENCE"],
   ["I32 that becomes F32", edit("run = mlt(#a, 2)", "mode = I32; run = LATT[C]{ R }").replace("value_domain = REAL; mode", "mode"), "#b:current!", "#b warning CHANGED"],
   ["too long for the GPU, a field", edit("mlt(#a, 2)", TOO_LONG), "#b:previous!", "#b error GPU_REFUSED"],
   ["too long for the GPU, a formation", edit("color = #a", `color = ${TOO_LONG}`), "~f:previous!", "~f error GPU_REFUSED"],
   ["too long for the GPU, a viewport", edit("background = #a[0, 0]", `background = ${TOO_LONG}`), "^v:previous!", "^v error GPU_REFUSED"],
   ["a new block that is wrong", `${GOOD}#c { dim = 4; run = foo(1); }`, "#c:none+", "#c error UNKNOWN_FUNCTION"],
   ["a new size and a wrong rule", edit("#b { dim = 4; value_domain = REAL; run = mlt(#a, 2)", "#b { dim = 8; value_domain = REAL; run = foo(1)"), null, "#b error UNKNOWN_FUNCTION"],
   ["defined twice", `${GOOD}#b { dim = 4; run = 1; }`, "#b:current!", "#b warning DUPLICATE_DEFINITION"],
   ["a missing ; holds back only its block", MISSING.replace("color = #a", "color = 1"), "#b:previous! ~f:current!", "#b error"],
   ["a missing ; and a new block", `${MISSING}#c { dim = 4; run = 1; }`, "#b:previous! #c:current+", "#b error"],
   ["a missing ; and a block taken out", MISSING.replace("~f { color = #a; }\n", ""), "#b:previous!", "#b error"],
   ["a missing }", edit("mlt(#a, 2); }", "mlt(#a, 2);"), "#b:previous!", "#b error"],
   ["a missing {", edit("#b {", "#b "), "#b:previous-", "- warning STRAY_TEXT, #b note UNFINISHED"],
   ["a missing ; in a macro", edit("&k = 0.5;", "&k = 0.5"), "&k:previous!", "&k error missing-semicolon"],
   ["a new macro without a ;", `${GOOD}&n = 2\n#c { dim = 4; run = 1; }`, "&n:none+ #c:current+", "&n error missing-semicolon"],
];

export default async function programState({ check }) {
   const start = async () => {
      const u = new Utomata({ device: await gpuDevice() });
      await u.init();
      u.compile(GOOD, { set: true });
      await u.whenCompiled();
      return u;
   };

   for (const [label, text, blocks, messages] of EDITS) {
      const u = await start();
      try {
         const events = [];
         u.onSystemEvent("program.state", (e) => events.push(e));
         const now = u.compile(text);
         const then = await u.whenCompiled();
         check(blocks === null || short(then) === blocks, `${label}: states`, `got "${short(then)}"`);
         check(codes(then) === messages, `${label}: messages`, `got "${codes(then)}"`);
         check(then.settled && now.version === then.version && now.version === 2, `${label}: settles`, `${now.version} ${then.version}`);
         await new Promise((done) => setTimeout(done, 0));
         check(events.length > 0 && JSON.stringify(events.at(-1)) === JSON.stringify(then), `${label}: the last event is the same report`, `${events.length} events`);
         check(JSON.stringify(u.getProgramState()) === JSON.stringify(then), `${label}: and so is getProgramState()`);
         const all = [...then.messages, ...then.blocks.flatMap((b) => b.messages)];
         const lines = text.split("\n");
         const misplaced = [...then.blocks, ...all].filter((m) => m.line !== undefined && (
            text.slice(0, m.from).split("\n").length !== m.line || lines[m.line - 1].slice(m.column - 1, m.column) !== text[m.from].replace("\n", "")));
         check(!misplaced.length, `${label}: positions are those of the text`, JSON.stringify(misplaced[0]));
         const wrong = then.blocks.filter((b) => b.line !== undefined && !text.slice(b.from).startsWith(b.id));
         check(!wrong.length, `${label}: blocks are where they say`, JSON.stringify(wrong[0]));
      } finally { u.destroy(); }
   }

   // ---- through several edits ---------------------------------------------------
   {
      const u = await start();
      const after = async (text) => { u.compile(text); return u.whenCompiled(); };
      const broken = edit("mlt(#a, 2)", TOO_LONG);
      let s = await after(broken);
      s = await after(broken.replace("color = #a", "color = 1"));
      check(short(s) === "#b:previous ~f:current!" && codes(s) === "#b error GPU_REFUSED", "a refused block stays so while another is edited", `${short(s)} | ${codes(s)}`);
      s = await after(edit("mlt(#a, 2)", "foo(1)", GOOD.replace("color = #a", "color = 1")));
      s = await after(edit("mlt(#a, 2)", "foo(1)", GOOD.replace("color = #a", "color = 0.5")));
      check(short(s) === "#b:previous ~f:current!" && codes(s) === "#b error UNKNOWN_FUNCTION", "the same for one with an error in the text", `${short(s)} | ${codes(s)}`);
      s = await after(GOOD);
      check(short(s) === "#b:current! ~f:current!" && codes(s) === "", "fixed", `${short(s)} | ${codes(s)}`);
      s = await after(MISSING.replace("color = #a", "color = 1"));
      s = await after(MISSING);
      check(short(s) === "#b:previous ~f:current!", "back to what ran, while another is broken", short(s));
      s = await after(edit("~f { color = #a; }", ""));
      check(s.removed.join() === "~f" && !s.blocks.some((b) => b.id === "~f"), "removed names what is gone", s.removed.join());
      s = await after(edit("~f { color = #a; }", "") + " ");
      check(!s.removed.length, "and only once");
      s = await after("");
      check(s.settled && s.blocks.length === 0 && s.removed.length === 6, "an empty program", JSON.stringify(s).slice(0, 200));
      s = await after("hello\n#a { dim = 4; run = 1; }");
      check(s.messages.length + s.blocks.length > 0, "text outside of a block", JSON.stringify(s).slice(0, 300));
      u.destroy();
   }

   // ---- what it says is what runs --------------------------------------------------
   {
      const u = await start();
      u.compile(edit("mlt(#a, 2)", "foo(#a)"));
      await u.whenCompiled();
      await u.runBatch({ ticks: 3 });
      const value = (await readWhole(u, "b")).at(0, 0)[0];
      check(Math.abs(value - 1) < 1e-4, "previous: the old rule still runs", `got ${value}`);
      u.destroy();
   }

   // ---- typing in one block leaves the others running -------------------------------
   {
      const u = new Utomata({ device: await gpuDevice() });
      await u.init();
      const text = `&k = 1;
#count { dim = 4; value_domain = REAL; set = 0; run = add(#, 1); }
#twice { dim = 4; value_domain = REAL; set = 0; run = add(#, 2); }
#high { dim = 1; value_domain = REAL; set = 1; run = 1; }
#hits { dim = 1; value_domain = REAL; set = 0; run = add(#, 1); }
@hit(#high[0, 0].x > 0.5) { step(#hits); }
~f { color = #count; }
`;
      u.compile(text, { set: true });
      await u.whenCompiled();
      await u.runBatch({ ticks: 5 });
      const line = "#twice { dim = 4; value_domain = REAL; set = 0; run = add(#, 2); }";
      const at = text.indexOf(line);
      let ticks = 5;
      const fields = ["count", "twice", "hits"].map((name) => u.getField(name));
      for (const k of [0, 1, 5, 7, 8, 12, 20, line.length - 3, line.length - 1]) {
         u.compile(text.slice(0, at) + line.slice(0, k) + line.slice(k + 1) + text.slice(at + line.length));
         await u.whenCompiled();
         await u.runBatch({ ticks: 1 });
         ticks++;
         const same = u.getField("count") === fields[0] && u.getField("hits") === fields[2];
         check(same && (await readWhole(u, "count")).at(0, 0)[0] === ticks - 1, `without "${line[k]}" at ${k}: another field runs on`);
      }
      // It steps on its own, and the trigger adds one step: when the cell became > 0.5.
      const hits = (await readWhole(u, "hits")).at(0, 0)[0];
      check(hits === ticks, "a trigger does not fire again because of an edit elsewhere", `${hits - ticks} times more`);
      u.destroy();
   }

   // ---- the event alone, with nothing running and nobody waiting ----------------------
   {
      const u = await start();
      const last = new Promise((done) => u.onSystemEvent("program.state", (e) => { if (e.settled && e.version === 2) done(e); }));
      u.compile(edit("mlt(#a, 2)", TOO_LONG));
      const s = await Promise.race([last, new Promise((done) => setTimeout(done, 5000))]);
      check(s && codes(s) === "#b error GPU_REFUSED", "the event comes by itself", s ? codes(s) : "no event");
      const report = u.getProgramState();
      report.blocks[0].messages.push("mine");
      check(u.getProgramState().blocks[0].messages.length === 0, "a report is the caller's own");
      u.destroy();
   }
}
