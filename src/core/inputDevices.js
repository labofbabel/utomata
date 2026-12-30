/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// The devices behind <webcam> and <mic>. A page opens them with
// u.openWebcam() and u.openMic(); see DataStream for how their data arrives.

/** Cells in <mic>. */
export const MIC_CELLS = 512;

// The loudness that shows as 0 and as 1, in decibels.
const QUIET = -100;
const LOUD = -30;

function mediaDevices(call) {
   const devices = globalThis.navigator?.mediaDevices;
   if (typeof devices?.getUserMedia === "function" && typeof document !== "undefined") return devices;
   throw new Error(`${call}: no camera or microphone here. It needs a page (not a worker or Node) served over https:// or from localhost.`);
}

/** Open a camera. Rejects with the browser's own error. @returns {{ media: MediaStream, source: HTMLVideoElement, info: object }} */
export async function openCamera({ deviceId, facingMode, width, height } = {}) {
   const video = {
      ...(deviceId && { deviceId: { exact: deviceId } }),
      ...(facingMode && { facingMode }),
      ...(width && { width: { ideal: width } }),
      ...(height && { height: { ideal: height } }),
   };
   const media = await mediaDevices("openWebcam").getUserMedia({ audio: false, video: Object.keys(video).length ? video : true });

   const source = document.createElement("video");
   source.muted = true;
   source.playsInline = true;
   source.setAttribute("playsinline", "");
   source.srcObject = media;
   // Not awaited: it settles only once a frame arrives, and a slow camera must
   // not hold up the page.
   source.play()?.catch?.(() => { });

   const s = media.getVideoTracks()[0]?.getSettings?.() ?? {};
   return { media, source, info: { width: s.width || 0, height: s.height || 0, deviceId: s.deviceId ?? null, video: source } };
}

/** Open a microphone. Rejects with the browser's own error. @returns {{ media: MediaStream, source: { read(): Float32Array, close(): void }, info: object }} */
export async function openMicrophone({ deviceId } = {}) {
   const media = await mediaDevices("openMic").getUserMedia({
      video: false,
      // The sound as it is: these are made for calls, and flatten music.
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...(deviceId && { deviceId: { exact: deviceId } }) },
   });
   const context = new AudioContext();
   const analyser = new AnalyserNode(context, { fftSize: MIC_CELLS * 2, minDecibels: QUIET, maxDecibels: LOUD, smoothingTimeConstant: 0.6 });
   context.createMediaStreamSource(media).connect(analyser);

   // A page may only listen once it was clicked. Until then all is silent.
   const resume = () => { context.resume().catch(() => { }); };
   if (context.state !== "running") {
      resume();
      for (const event of ["pointerdown", "keydown"]) document.addEventListener(event, resume);
      context.addEventListener("statechange", () => {
         if (context.state === "suspended") return;
         for (const event of ["pointerdown", "keydown"]) document.removeEventListener(event, resume);
      });
   }

   const levels = new Float32Array(MIC_CELLS);
   const wave = new Float32Array(MIC_CELLS * 2);
   const read = () => {
      analyser.getFloatFrequencyData(levels);
      analyser.getFloatTimeDomainData(wave);
      return micCells(levels, wave);
   };
   const s = media.getAudioTracks()[0]?.getSettings?.() ?? {};
   return { media, source: { read, close: () => { context.close().catch(() => { }); } }, info: { cells: MIC_CELLS, sampleRate: context.sampleRate, deviceId: s.deviceId ?? null } };
}

/**
 * The cells of <mic>: x, how strong each frequency is (0 to 1, low to high);
 * y, the waveform (-1 to 1); z, how loud it is as a whole (0 to 1).
 * @param {Float32Array} levels decibels per frequency
 * @param {Float32Array} wave samples, at least as many as there are levels; the latest are shown
 */
export function micCells(levels, wave) {
   const loudness = Math.sqrt(wave.reduce((sum, v) => sum + v * v, 0) / wave.length);
   const cells = new Float32Array(levels.length * 4);
   const latest = wave.length - levels.length;
   levels.forEach((level, i) => {
      const strength = Math.min(1, Math.max(0, (level - QUIET) / (LOUD - QUIET)));
      cells.set([strength, wave[latest + i], loudness, 1], i * 4);
   });
   return cells;
}
