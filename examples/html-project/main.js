// Public domain (CC0 1.0): copy, change and use freely.
//
// main.js — runs the sketch in index.html. Edit freely: this is plain
// JavaScript on top of the utomata engine, nothing is generated at runtime.
import { Utomata } from "./utomata.min.js";

const canvas = document.getElementById("view");
const message = document.getElementById("message");
const source = document.getElementById("sketch").textContent;
const settings = JSON.parse(document.getElementById("settings").textContent || "{}");

// Match the canvas's pixel size to its size on screen (sharp on hi-dpi).
const fit = () => {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
};
fit();
addEventListener("resize", fit);

const u = new Utomata({ canvas, overlay: false });
await u.init();

// Show compile errors on the page instead of only in the console.
u.onSystemEvent("compile.result", (r) => {
  message.textContent = r.status === "rejected"
    ? r.diagnostics.map((d) => d.message).join("\n")
    : "";
});

if (settings.seed != null) u.setSeed(settings.seed);
u.compile(source, { set: true });
for (const { name, value } of settings.uniforms || []) {
  try { u.setUniform(name, value); } catch { /* the sketch no longer declares it */ }
}
if (settings.targetFps) u.setRate(settings.targetFps);
applyView(settings);

await u.whenCompiled();
u.reset();   // one ordered SET once every kernel is ready
u.start();

// Keys. (W A S D Q E and Shift belong to the camera.)
addEventListener("keydown", (e) => {
  if (e.target !== document.body) return;
  if (e.code === "Space") { u.toggle(); e.preventDefault(); }
  if (e.code === "KeyR") u.reset();
  if (e.code === "Period") u.stepOnce();
});

// The camera and viewport the sketch was saved with.
function applyView({ activeViewport, camera }) {
  if (activeViewport) u.setCanvasViewport(activeViewport);
  const vp = u.getActiveCanvasViewport?.();
  if (camera?.mode) u.setActiveCamera(camera.mode);
  if (vp && camera) {
    if (camera.position) vp.setPosition?.(camera.position);
    if (camera.target) vp.setTarget?.(camera.target);
    u.syncActiveCameraFromViewport?.();
  }
}

// Poke at it from the browser console: u.setUniform("speed", 2), u.pause(), …
window.u = u;
