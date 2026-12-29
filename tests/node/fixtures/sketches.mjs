/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Real-world-shaped sketches for the codec tests: comments, editor tab
// markers, macros, uniforms, reducers, LATT, formations and triggers.

export const SKETCHES = {
  life: `
// Conway's Game of Life
&n = add(#(-1,-1), #(0,-1), #(1,-1), #(-1,0), #(1,0), #(-1,1), #(0,1), #(1,1));
#A {
  dim = (128, 128, 1);
  set = lrg(rand(1), 0.82);
  run = add(eql(&n, 3), mlt(eql(&n, 2), #));   // survive on 2, born on 3
}
~screen { dim = (128, 128, 1); col = #A; }
`,

  tabs: `<!-- tab: rules -->
$rate = (0.5, 0.0, 0.0);
&n4 = div(add(#(-1,0), #(1,0), #(0,-1), #(0,1)), 4.0);
<!-- tab: fields -->
#A {
  dim = (64, 64, 1);
  set = (C.x, C.y, 0.0);
  run = frc(add(mix(#, &n4, 0.5), mlt($rate, 0.01)));
}
`,

  reducers: `
#A { dim = (32, 32, 1); set = rand(1); run = #.SUM((-1),(1)){V}; }
#B { dim = (32, 32, 1); set = (0); run = #A.SUM((-1),(1)){0.5}; }
`,

  lattice: `
&coord = mlt(C, 8);
#N {
  dim = (128, 128, 1);
  set = LATT.RECT[&coord]{ R };
  run = #;
}
~surface { dim = (64, 64, 1); col = #N; }
`,

  trigger: `
#A { dim = (16, 16, 1); set = (0); run = add(#, (0.01)); }
@save(#A.step % 10 == 0){ emit(#A, frames); }
`,
};
