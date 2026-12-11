/* Interactive walkthrough of the alignment step: 2D–2D matching, 2D–3D lifting, PnP-RANSAC, re-render.
   A toy room is ray-traced in the browser. Matches are simulated from its geometry; P3P, RANSAC and the
   Levenberg–Marquardt refinement are solved for real. */
(function () {
  "use strict";

  // ---------- Camera and small linear algebra ----------
  // Pinhole camera in OpenCV convention (x right, y down, z forward); x_cam = R x_world + t.
  var W = 640, H = 360, F = 440, CX = W / 2, CY = H / 2;

  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { return scale(a, 1 / norm(a)); }
  // 3×3 matrices are row-major arrays of 9.
  function mv(R, v) { return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]; }
  function mtv(R, v) { return [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]]; }
  function mm(A, B) {
    var C = new Array(9);
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    return C;
  }
  function mt(A) { return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]; }
  function rodrigues(w) {
    var th = norm(w);
    if (th < 1e-15) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    var k = scale(w, 1 / th), s = Math.sin(th), c = 1 - Math.cos(th), x = k[0], y = k[1], z = k[2];
    return [1 - c * (y * y + z * z), -s * z + c * x * y, s * y + c * x * z,
      s * z + c * x * y, 1 - c * (x * x + z * z), -s * x + c * y * z,
      -s * y + c * x * z, s * x + c * y * z, 1 - c * (x * x + y * y)];
  }
  function rotAngle(R) { return Math.acos(Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) / 2))); }

  function lookAt(eye, target) {
    var f = unit(sub(target, eye)), r = unit(cross(f, [0, 1, 0])), d = cross(f, r);
    var R = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]];
    return { R: R, t: scale(mv(R, eye), -1) };
  }
  function centre(cam) { return scale(mtv(cam.R, cam.t), -1); }
  function project(cam, X) {
    var p = add(mv(cam.R, X), cam.t);
    return [F * p[0] / p[2] + CX, F * p[1] / p[2] + CY, p[2]];
  }
  function unproject(cam, u, v, z) { return mtv(cam.R, sub([(u - CX) / F * z, (v - CY) / F * z, z], cam.t)); }
  function bearing(p) { return unit([(p[0] - CX) / F, (p[1] - CY) / F, 1]); }

  function rng32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), a | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }

  // ---------- Toy scene: a furnished room, ray-traced ----------
  var ROOM = [-3, 0, -1.5, 3, 2.8, 6];
  var M_ROOM = 0, M_RUG = 1, M_SHELF = 2, M_WOOD = 3, M_SOFA = 4, M_PILLOW = 5, M_CARTON = 6, M_POT = 7, M_METAL = 8,
    M_VASE = 9, M_BALL = 10, M_SHADE = 11, M_LEAVES = 12;
  var BX = new Float64Array([
    -1.8, 0, 1.6, 1.4, 0.012, 3.8, M_RUG,
    -3, 0, 2.5, -2.6, 2.0, 4.5, M_SHELF,
    -0.5, 0.72, 2.4, 0.9, 0.77, 3.3, M_WOOD,
    -0.46, 0, 2.44, -0.41, 0.72, 2.49, M_WOOD,
    0.81, 0, 2.44, 0.86, 0.72, 2.49, M_WOOD,
    -0.46, 0, 3.21, -0.41, 0.72, 3.26, M_WOOD,
    0.81, 0, 3.21, 0.86, 0.72, 3.26, M_WOOD,
    2.1, 0, 1.8, 2.9, 0.45, 4.2, M_SOFA,
    2.72, 0.45, 1.8, 2.95, 0.98, 4.2, M_SOFA,
    2.1, 0.45, 1.8, 2.72, 0.66, 1.98, M_SOFA,
    2.1, 0.45, 4.02, 2.72, 0.66, 4.2, M_SOFA,
    2.5, 0.45, 2.2, 2.7, 0.85, 2.62, M_PILLOW,
    1.6, 0, 5.0, 2.3, 0.5, 5.7, M_CARTON,
    1.75, 0.5, 5.15, 2.2, 0.85, 5.6, M_CARTON,
    -2.6, 0, 1.2, -2.2, 0.4, 1.6, M_POT,
    -2.35, 0, 5.2, -2.31, 1.5, 5.24, M_METAL
  ]);
  var SP = new Float64Array([
    0.35, 0.88, 2.8, 0.11, M_VASE,
    -1.1, 0.19, 2.0, 0.18, M_BALL,
    -2.33, 1.62, 5.22, 0.2, M_SHADE,
    -2.4, 0.78, 1.4, 0.36, M_LEAVES
  ]);
  var NB = BX.length / 7, NS = SP.length / 5, LIGHT = [0.1, 2.45, 2.8];
  var BOOKS = [[0.55, 0.16, 0.14], [0.16, 0.3, 0.5], [0.85, 0.72, 0.3], [0.2, 0.45, 0.33], [0.88, 0.85, 0.78], [0.42, 0.22, 0.4], [0.75, 0.42, 0.2], [0.12, 0.13, 0.16]];
  var ART = [[0.78, 0.3, 0.2], [0.95, 0.8, 0.3], [0.2, 0.35, 0.6], [0.92, 0.9, 0.85], [0.15, 0.15, 0.18], [0.3, 0.55, 0.5]];

  var hit = { t: 0, nx: 0, ny: 0, nz: 0, m: -1 };
  // Nearest hit along o + t·d with t in (0, tmax). solidOnly skips the room shell (used for shadow rays).
  function intersect(ox, oy, oz, dx, dy, dz, tmax, solidOnly) {
    if (dx === 0) dx = 1e-12;
    if (dy === 0) dy = 1e-12;
    if (dz === 0) dz = 1e-12;
    var ix = 1 / dx, iy = 1 / dy, iz = 1 / dz, best = tmax, m = -1, nx = 0, ny = 0, nz = 0, i, o, t1, t2, lo, hi, lo2, hi2, ax;
    if (!solidOnly) {
      var tx = ((dx > 0 ? ROOM[3] : ROOM[0]) - ox) * ix, ty = ((dy > 0 ? ROOM[4] : ROOM[1]) - oy) * iy, tz = ((dz > 0 ? ROOM[5] : ROOM[2]) - oz) * iz;
      if (tx < ty && tx < tz) { best = tx; nx = dx > 0 ? -1 : 1; } else if (ty < tz) { best = ty; ny = dy > 0 ? -1 : 1; } else { best = tz; nz = dz > 0 ? -1 : 1; }
      m = M_ROOM;
    }
    for (i = 0; i < NB; i++) {
      o = i * 7;
      t1 = (BX[o] - ox) * ix; t2 = (BX[o + 3] - ox) * ix;
      lo = t1 < t2 ? t1 : t2; hi = t1 < t2 ? t2 : t1; ax = 0;
      t1 = (BX[o + 1] - oy) * iy; t2 = (BX[o + 4] - oy) * iy;
      lo2 = t1 < t2 ? t1 : t2; hi2 = t1 < t2 ? t2 : t1;
      if (lo2 > lo) { lo = lo2; ax = 1; }
      if (hi2 < hi) hi = hi2;
      t1 = (BX[o + 2] - oz) * iz; t2 = (BX[o + 5] - oz) * iz;
      lo2 = t1 < t2 ? t1 : t2; hi2 = t1 < t2 ? t2 : t1;
      if (lo2 > lo) { lo = lo2; ax = 2; }
      if (hi2 < hi) hi = hi2;
      if (lo <= hi && lo > 1e-4 && lo < best) {
        best = lo; m = BX[o + 6]; nx = ny = nz = 0;
        if (ax === 0) nx = dx > 0 ? -1 : 1; else if (ax === 1) ny = dy > 0 ? -1 : 1; else nz = dz > 0 ? -1 : 1;
      }
    }
    for (i = 0; i < NS; i++) {
      o = i * 5;
      var px = ox - SP[o], py = oy - SP[o + 1], pz = oz - SP[o + 2], r = SP[o + 3];
      var a = dx * dx + dy * dy + dz * dz, b = px * dx + py * dy + pz * dz, disc = b * b - a * (px * px + py * py + pz * pz - r * r);
      if (disc > 0) {
        var t = (-b - Math.sqrt(disc)) / a;
        if (t > 1e-4 && t < best) { best = t; m = SP[o + 4]; nx = (px + t * dx) / r; ny = (py + t * dy) / r; nz = (pz + t * dz) / r; }
      }
    }
    hit.t = best; hit.nx = nx; hit.ny = ny; hit.nz = nz; hit.m = m;
    return m >= 0;
  }

  function hash(a, b) { var h = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return h - Math.floor(h); }
  function frac(x) { return x - Math.floor(x); }
  function set(out, c, k) { out[0] = c[0] * k; out[1] = c[1] * k; out[2] = c[2] * k; }
  function setRGB(out, r, g, b) { out[0] = r; out[1] = g; out[2] = b; }
  function inRect(a, b, a0, b0, a1, b1) { return a >= a0 && a <= a1 && b >= b0 && b <= b1; }

  // Albedo of a surface point; returns true when the point is emissive (window glass, ceiling light).
  function albedo(m, x, y, z, nx, ny, nz, out) {
    var u, v, i, j, k;
    switch (m) {
      case M_ROOM:
        if (ny > 0.5) { // floor: wooden planks
          i = Math.floor((x + 3) / 0.2); u = (x + 3) / 0.2 - i;
          var off = hash(i, 7) * 1.3; j = Math.floor((z + off) / 1.3); v = (z + off) / 1.3 - j;
          k = 0.78 + 0.32 * hash(i, j) + 0.06 * Math.sin(z * 9 + hash(i, j) * 20 + 3 * Math.sin(x * 25 + z * 2));
          if (u < 0.03 || u > 0.97 || v < 0.01) k *= 0.55;
          setRGB(out, 0.62 * k, 0.43 * k, 0.27 * k); return false;
        }
        if (ny < -0.5) { // ceiling with a light panel
          if (Math.abs(x - LIGHT[0]) < 0.35 && Math.abs(z - LIGHT[2]) < 0.35) { if (Math.abs(x - LIGHT[0]) < 0.31 && Math.abs(z - LIGHT[2]) < 0.31) { setRGB(out, 1, 0.98, 0.92); return true; } setRGB(out, 0.7, 0.7, 0.7); return false; }
          setRGB(out, 0.93, 0.93, 0.91); return false;
        }
        if (y < 0.1) { k = y > 0.09 ? 0.75 : 1; setRGB(out, 0.93 * k, 0.92 * k, 0.9 * k); return false; }
        if (nz < -0.5) { // back wall: window, painting, light switch
          if (inRect(x, y, 0.5, 0.9, 2.1, 2.3)) {
            if (!inRect(x, y, 0.57, 0.97, 2.03, 2.23) || Math.abs(x - 1.3) < 0.02 || Math.abs(y - 1.6) < 0.02) { setRGB(out, 0.95, 0.95, 0.93); return false; }
            if (y < 1.2 + 0.09 * Math.sin(x * 7) + 0.05 * Math.sin(x * 23)) { k = 0.85 + 0.15 * Math.sin(x * 60) * Math.sin(y * 50); setRGB(out, 0.32 * k, 0.52 * k, 0.33 * k); return true; }
            u = (y - 0.97) / 1.26; setRGB(out, 0.82 - 0.25 * u, 0.88 - 0.14 * u, 0.94); return true;
          }
          if (inRect(x, y, -2.3, 1.0, -0.7, 2.0)) {
            if (!inRect(x, y, -2.24, 1.06, -0.76, 1.94)) { setRGB(out, 0.27, 0.18, 0.11); return false; }
            if (!inRect(x, y, -2.18, 1.12, -0.82, 1.88)) { setRGB(out, 0.95, 0.94, 0.9); return false; }
            u = (x + 2.18) / 0.34; v = (y - 1.12) / 0.25; i = Math.floor(u); j = Math.floor(v);
            if (frac(u) < 0.05 || frac(v) < 0.07) { setRGB(out, 0.1, 0.1, 0.12); return false; }
            set(out, ART[Math.floor(hash(i, j) * ART.length)], 1); return false;
          }
          if (inRect(x, y, -0.25, 1.15, -0.15, 1.28)) { k = inRect(x, y, -0.235, 1.165, -0.165, 1.265) ? 0.97 : 0.8; setRGB(out, k, k, 0.95 * k); return false; }
          setRGB(out, 0.85, 0.82, 0.76); return false;
        }
        if (nx < -0.5) { // x = +3 wall: framed landscape above the sofa
          if (inRect(z, y, 2.3, 1.25, 3.7, 1.9)) {
            if (!inRect(z, y, 2.35, 1.3, 3.65, 1.85)) { setRGB(out, 0.12, 0.12, 0.12); return false; }
            var ridge = 1.5 + 0.12 * Math.sin(z * 5) + 0.05 * Math.sin(z * 17 + 1);
            if (y < 1.42) { k = 0.8 + 0.2 * Math.sin(z * 90); setRGB(out, 0.25 * k, 0.42 * k, 0.55 * k); return false; }
            if (y < ridge) { k = y > ridge - 0.04 ? 0.95 : 0.6; setRGB(out, 0.35 * k + 0.3 * (k > 0.9), 0.38 * k + 0.3 * (k > 0.9), 0.45 * k + 0.3 * (k > 0.9)); return false; }
            u = (y - 1.42) / 0.43; setRGB(out, 0.95 - 0.2 * u, 0.75 - 0.05 * u, 0.6 + 0.25 * u); return false;
          }
          setRGB(out, 0.8, 0.84, 0.84); return false;
        }
        if (nx > 0.5) { // x = -3 wall: a calendar grid
          if (inRect(z, y, 4.8, 1.2, 5.6, 2.0)) {
            if (y > 1.8) { setRGB(out, 0.7, 0.2, 0.18); return false; }
            u = (z - 4.8) / 0.8 * 7; v = (y - 1.2) / 0.6 * 5;
            if (frac(u) < 0.08 || frac(v) < 0.1) { setRGB(out, 0.3, 0.3, 0.32); return false; }
            k = hash(Math.floor(u), Math.floor(v)) < 0.2 ? 0.8 : 0.97; setRGB(out, k, k, 0.95 * k); return false;
          }
          setRGB(out, 0.86, 0.83, 0.78); return false;
        }
        setRGB(out, 0.86, 0.85, 0.82); return false;
      case M_RUG:
        if (ny < 0.5) { setRGB(out, 0.5, 0.14, 0.14); return false; }
        u = Math.min(x + 1.8, 1.4 - x); v = Math.min(z - 1.6, 3.8 - z);
        if (u < 0.16 || v < 0.16) { setRGB(out, (u < 0.04 || v < 0.04 || (u > 0.1 && u < 0.12) || (v > 0.1 && v < 0.12)) && Math.min(u, v) < 0.12 ? 0.88 : 0.55, 0.16, 0.15); if (out[0] > 0.8) setRGB(out, 0.88, 0.82, 0.68); return false; }
        var dc = Math.hypot(x + 0.2, (z - 2.7) * 1.2);
        if (dc < 0.42) { setRGB(out, dc < 0.3 ? 0.18 : 0.6, dc < 0.3 ? 0.24 : 0.2, dc < 0.3 ? 0.4 : 0.18); if (dc < 0.12) setRGB(out, 0.88, 0.7, 0.3); return false; }
        if (Math.abs(frac((x + z) * 2.4) - 0.5) < 0.07 || Math.abs(frac((x - z) * 2.4) - 0.5) < 0.07) { setRGB(out, 0.18, 0.24, 0.4); return false; }
        setRGB(out, 0.88, 0.82, 0.68); return false;
      case M_SHELF:
        if (nx > 0.5 && inRect(z, y, 2.54, 0.04, 4.46, 1.96)) {
          i = Math.floor((y - 0.04) / 0.48); v = y - 0.04 - i * 0.48;
          if (v < 0.03) { setRGB(out, 0.5, 0.33, 0.2); return false; }
          j = Math.floor(z / 0.05); u = frac(z / 0.05);
          var hgt = 0.27 + 0.15 * hash(i, j);
          if (hash(j, i + 9) < 0.12 || v > hgt) { setRGB(out, 0.16, 0.11, 0.08); return false; }
          var bc = BOOKS[Math.floor(hash(j * 3, i) * BOOKS.length)];
          k = u < 0.08 ? 0.55 : 1; if (Math.abs(v - hgt + 0.05) < 0.008) k *= 1.35;
          set(out, bc, k); return false;
        }
        setRGB(out, 0.5, 0.33, 0.2); return false;
      case M_WOOD:
        k = 0.9 + 0.1 * Math.sin(x * 30 + 2 * Math.sin(z * 15)); setRGB(out, 0.45 * k, 0.29 * k, 0.17 * k); return false;
      case M_SOFA:
        k = 0.92 + 0.08 * hash(Math.floor(x * 80), Math.floor(z * 80) + Math.floor(y * 80));
        if (ny > 0.5 && y < 0.5 && Math.abs(frac((z - 1.98) / 0.68) - 0.5) > 0.485) k *= 0.6;
        setRGB(out, 0.36 * k, 0.46 * k, 0.52 * k); return false;
      case M_PILLOW:
        if (Math.sin(y * 60) > 0.55) setRGB(out, 0.95, 0.9, 0.78); else setRGB(out, 0.86, 0.64, 0.24); return false;
      case M_CARTON:
        if (ny > 0.5 && (Math.abs(x - 1.95) < 0.04 || Math.abs(x - 1.975) < 0.035)) { setRGB(out, 0.8, 0.68, 0.48); return false; }
        if (nz < -0.5 && inRect(x, y, 1.72, 0.18, 2.08, 0.38)) {
          v = (y - 0.18) / 0.2;
          k = (v > 0.2 && v < 0.3 && x < 2.02) || (v > 0.45 && v < 0.55 && x < 1.95) || (v > 0.7 && v < 0.8) ? 0.15 : 0.96;
          setRGB(out, k, k, k); return false;
        }
        setRGB(out, 0.7, 0.53, 0.33); return false;
      case M_POT:
        k = y > 0.34 ? 0.75 : 1; setRGB(out, 0.72 * k, 0.38 * k, 0.24 * k); return false;
      case M_METAL:
        setRGB(out, 0.2, 0.2, 0.22); return false;
      case M_VASE:
        if (Math.sin((y - 0.88) * 70) > 0.4) setRGB(out, 0.93, 0.92, 0.88); else setRGB(out, 0.18, 0.33, 0.6); return false;
      case M_BALL:
        if (ny > 0.92 || ny < -0.92) { setRGB(out, 0.95, 0.95, 0.95); return false; }
        set(out, [[0.85, 0.2, 0.18], [0.95, 0.85, 0.3], [0.2, 0.4, 0.75], [0.95, 0.95, 0.95]][Math.floor((Math.atan2(nz, nx) / Math.PI + 1) * 3) % 4], 1); return false;
      case M_SHADE:
        setRGB(out, 0.98, 0.93, 0.8); return true;
      case M_LEAVES:
        i = Math.floor((Math.atan2(nz, nx) + Math.PI) * 4); j = Math.floor((ny + 1) * 7);
        k = 0.55 + 0.6 * hash(i, j); setRGB(out, 0.22 * k, 0.48 * k, 0.22 * k); return false;
    }
    setRGB(out, 1, 0, 1); return false;
  }

  var shadeCol = [0, 0, 0];
  function shade(x, y, z, nx, ny, nz, m) {
    if (albedo(m, x, y, z, nx, ny, nz, shadeCol)) return;
    var lx = LIGHT[0] - x, ly = LIGHT[1] - y, lz = LIGHT[2] - z, d2 = lx * lx + ly * ly + lz * lz, ndl = (nx * lx + ny * ly + nz * lz) / Math.sqrt(d2);
    var light = 0.4 + 0.08 * ny + (m === M_ROOM && ny < -0.5 ? 0.3 : 0);
    if (ndl > 0 && !intersect(x + nx * 1e-3, y + ny * 1e-3, z + nz * 1e-3, lx, ly, lz, 1, true)) light += ndl * 2.6 / (1 + 0.22 * d2);
    shadeCol[0] *= light; shadeCol[1] *= light; shadeCol[2] *= light;
  }

  // Renders colour, z-depth and (optionally) normals at W×H.
  function render(cam, withNormals) {
    var C = centre(cam), R = cam.R, n = W * H;
    var rgb = new Uint8ClampedArray(n * 4), depth = new Float32Array(n), nrm = withNormals ? new Float32Array(n * 3) : null;
    for (var v = 0; v < H; v++) {
      var b = (v + 0.5 - CY) / F;
      for (var u = 0; u < W; u++) {
        var a = (u + 0.5 - CX) / F;
        // z_cam of the ray direction is 1, so the hit parameter t is the depth.
        var dx = R[0] * a + R[3] * b + R[6], dy = R[1] * a + R[4] * b + R[7], dz = R[2] * a + R[5] * b + R[8];
        intersect(C[0], C[1], C[2], dx, dy, dz, Infinity, false);
        var t = hit.t, nx = hit.nx, ny = hit.ny, nz = hit.nz, k = v * W + u;
        shade(C[0] + t * dx, C[1] + t * dy, C[2] + t * dz, nx, ny, nz, hit.m);
        rgb[4 * k] = shadeCol[0] * 255; rgb[4 * k + 1] = shadeCol[1] * 255; rgb[4 * k + 2] = shadeCol[2] * 255; rgb[4 * k + 3] = 255;
        depth[k] = t;
        if (nrm) { nrm[3 * k] = nx; nrm[3 * k + 1] = ny; nrm[3 * k + 2] = nz; }
      }
    }
    return { rgb: rgb, depth: depth, normal: nrm };
  }

  // A reconstruction never renders as sharply as the photo it came from: soften it with a [1 2 1] blur.
  function soften(rgb) {
    var tmp = new Float32Array(W * H * 3), out = new Uint8ClampedArray(rgb.length), x, y, c, k;
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) for (c = 0; c < 3; c++) {
      k = y * W + x;
      tmp[3 * k + c] = (rgb[4 * (k - (x > 0)) + c] + 2 * rgb[4 * k + c] + rgb[4 * (k + (x < W - 1)) + c]) / 4;
    }
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      k = y * W + x;
      for (c = 0; c < 3; c++) out[4 * k + c] = (tmp[3 * (k - (y > 0) * W) + c] + 2 * tmp[3 * k + c] + tmp[3 * (k + (y < H - 1) * W) + c]) / 4;
      out[4 * k + 3] = 255;
    }
    return out;
  }

  // ---------- Keypoints and simulated matches ----------
  // Harris corners, strongest first, at least `minDist` pixels apart.
  function harris(rgb, maxN, minDist) {
    var n = W * H, g = new Float32Array(n), xx = new Float32Array(n), yy = new Float32Array(n), xy = new Float32Array(n), x, y, k, i;
    for (k = 0; k < n; k++) g[k] = (0.299 * rgb[4 * k] + 0.587 * rgb[4 * k + 1] + 0.114 * rgb[4 * k + 2]) / 255;
    for (y = 1; y < H - 1; y++) for (x = 1; x < W - 1; x++) {
      k = y * W + x;
      var gx = g[k - W + 1] + 2 * g[k + 1] + g[k + W + 1] - g[k - W - 1] - 2 * g[k - 1] - g[k + W - 1];
      var gy = g[k + W - 1] + 2 * g[k + W] + g[k + W + 1] - g[k - W - 1] - 2 * g[k - W] - g[k - W + 1];
      xx[k] = gx * gx; yy[k] = gy * gy; xy[k] = gx * gy;
    }
    function box(a) { // 5×5 box filter, separable
      var t = new Float32Array(n), o = new Float32Array(n);
      for (y = 0; y < H; y++) for (x = 2; x < W - 2; x++) { k = y * W + x; t[k] = a[k - 2] + a[k - 1] + a[k] + a[k + 1] + a[k + 2]; }
      for (y = 2; y < H - 2; y++) for (x = 0; x < W; x++) { k = y * W + x; o[k] = t[k - 2 * W] + t[k - W] + t[k] + t[k + W] + t[k + 2 * W]; }
      return o;
    }
    xx = box(xx); yy = box(yy); xy = box(xy);
    var resp = new Float32Array(n), max = 0;
    for (k = 0; k < n; k++) { var tr = xx[k] + yy[k]; resp[k] = xx[k] * yy[k] - xy[k] * xy[k] - 0.05 * tr * tr; if (resp[k] > max) max = resp[k]; }
    var cands = [], B = 10;
    for (y = B; y < H - B; y++) for (x = B; x < W - B; x++) {
      k = y * W + x;
      var r = resp[k];
      if (r < 0.01 * max) continue;
      var isMax = true;
      for (var dy = -2; dy <= 2 && isMax; dy++) for (var dx = -2; dx <= 2; dx++) if ((dx || dy) && resp[k + dy * W + dx] > r) { isMax = false; break; }
      if (isMax) cands.push([x, y, r]);
    }
    cands.sort(function (a, b) { return b[2] - a[2]; });
    var out = [], d2 = minDist * minDist;
    for (i = 0; i < cands.length && out.length < maxN; i++) {
      var c = cands[i], ok = true;
      for (var j = 0; j < out.length; j++) { var ex = out[j][0] - c[0], ey = out[j][1] - c[1]; if (ex * ex + ey * ey < d2) { ok = false; break; } }
      if (ok) out.push(c);
    }
    return out;
  }

  // Lift each keypoint of the render with the render's depth; keep those the target camera also sees.
  function liftKeypoints(kps, given, givenCam, target, targetCam) {
    var out = [];
    for (var i = 0; i < kps.length; i++) {
      var u = kps[i][0] + 0.5, v = kps[i][1] + 0.5, z = given.depth[kps[i][1] * W + kps[i][0]];
      var X = unproject(givenCam, u, v, z), p = project(targetCam, X);
      if (p[2] <= 0.1 || p[0] < 6 || p[0] > W - 6 || p[1] < 6 || p[1] > H - 6) continue;
      var zt = target.depth[Math.floor(p[1]) * W + Math.floor(p[0])];
      if (Math.abs(zt - p[2]) > 0.03 * p[2]) continue; // occluded in the target view
      out.push({ a: [u, v], z: z, X: X, bTrue: [p[0], p[1]] });
    }
    return out;
  }

  // Stand-in for SuperPoint + LightGlue: true correspondences plus pixel noise and a share of wrong matches.
  function simulateMatches(cands, maxN, outlierRate, noise, seed) {
    var r = rng32(seed), list = cands.slice(0, maxN), n = list.length, order = [], i;
    for (i = 0; i < n; i++) order.push(i);
    for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), s = order[i]; order[i] = order[j]; order[j] = s; }
    var nOut = Math.round(outlierRate * n), out = [];
    for (i = 0; i < n; i++) {
      var c = list[i], m = { a: c.a, z: c.z, X: c.X, bTrue: c.bTrue, outlier: false }, e1 = gauss(r), e2 = gauss(r);
      if (order.indexOf(i) < nOut) {
        var b;
        do { b = [8 + r() * (W - 16), 8 + r() * (H - 16)]; } while (Math.hypot(b[0] - c.bTrue[0], b[1] - c.bTrue[1]) < 30);
        m.b = b; m.outlier = true;
      } else {
        m.b = [Math.min(W - 1, Math.max(0, c.bTrue[0] + noise * e1)), Math.min(H - 1, Math.max(0, c.bTrue[1] + noise * e2))];
      }
      out.push(m);
    }
    return out;
  }

  // ---------- PnP: P3P (Grunert), RANSAC, Levenberg–Marquardt ----------
  // Real roots of c[0] + c[1] x + ... + c[n] x^n, by bracketing between the roots of the derivative.
  function polyRoots(c) {
    var n = c.length - 1, maxc = 0, i;
    for (i = 0; i <= n; i++) maxc = Math.max(maxc, Math.abs(c[i]));
    while (n > 0 && Math.abs(c[n]) <= 1e-12 * maxc) n--;
    if (n < 1) return [];
    if (n === 1) return [-c[0] / c[1]];
    var d = [];
    for (i = 1; i <= n; i++) d.push(i * c[i]);
    var bound = 1;
    for (i = 0; i < n; i++) bound = Math.max(bound, 1 + Math.abs(c[i] / c[n]));
    function f(x) { var s = 0; for (var k = n; k >= 0; k--) s = s * x + c[k]; return s; }
    var pts = [-bound].concat(polyRoots(d).filter(function (x) { return x > -bound && x < bound; }).sort(function (a, b) { return a - b; }), [bound]);
    var roots = [];
    for (i = 0; i + 1 < pts.length; i++) {
      var a = pts[i], b = pts[i + 1], fa = f(a), fb = f(b);
      if (fa === 0) { roots.push(a); continue; }
      if (fa * fb > 0) continue;
      for (var it = 0; it < 80; it++) { var mid = (a + b) / 2, fm = f(mid); if (fa * fm <= 0) { b = mid; } else { a = mid; fa = fm; } }
      roots.push((a + b) / 2);
    }
    return roots;
  }

  // Eigen-decomposition of a symmetric 4×4 matrix (cyclic Jacobi). Returns eigenvalues and column eigenvectors.
  function eig4(A) {
    var a = A.map(function (r) { return r.slice(); }), V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], k;
    for (var sweep = 0; sweep < 40; sweep++) {
      var off = 0;
      for (var p = 0; p < 4; p++) for (var q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
      if (off < 1e-24) break;
      for (p = 0; p < 4; p++) for (q = p + 1; q < 4; q++) {
        if (Math.abs(a[p][q]) < 1e-18) continue;
        var th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (k = 0; k < 4; k++) { var akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
        for (k = 0; k < 4; k++) { var apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
        for (k = 0; k < 4; k++) { var vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    return { vals: [a[0][0], a[1][1], a[2][2], a[3][3]], V: V };
  }

  // Horn's closed-form absolute orientation: R, t minimising Σ |Q_i - (R P_i + t)|².
  function absoluteOrientation(P, Q) {
    var n = P.length, pc = [0, 0, 0], qc = [0, 0, 0], i;
    for (i = 0; i < n; i++) { pc = add(pc, P[i]); qc = add(qc, Q[i]); }
    pc = scale(pc, 1 / n); qc = scale(qc, 1 / n);
    var S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (i = 0; i < n; i++) {
      var p = sub(P[i], pc), q = sub(Q[i], qc);
      for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) S[3 * r + c] += p[r] * q[c];
    }
    var xx = S[0], xy = S[1], xz = S[2], yx = S[3], yy = S[4], yz = S[5], zx = S[6], zy = S[7], zz = S[8];
    var e = eig4([
      [xx + yy + zz, yz - zy, zx - xz, xy - yx],
      [yz - zy, xx - yy - zz, xy + yx, zx + xz],
      [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
      [xy - yx, zx + xz, yz + zy, -xx - yy + zz]]);
    var bi = 0;
    for (i = 1; i < 4; i++) if (e.vals[i] > e.vals[bi]) bi = i;
    var w = e.V[0][bi], x = e.V[1][bi], y = e.V[2][bi], z = e.V[3][bi];
    var R = [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
      2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z];
    return { R: R, t: sub(qc, mv(R, pc)) };
  }

  // Grunert's P3P (as in Haralick et al., 1994): up to four camera poses from three 2D–3D correspondences.
  function p3p(X, j) {
    var a2 = dot(sub(X[1], X[2]), sub(X[1], X[2])), b2 = dot(sub(X[0], X[2]), sub(X[0], X[2])), c2 = dot(sub(X[0], X[1]), sub(X[0], X[1]));
    if (b2 < 1e-12) return [];
    var ca = dot(j[1], j[2]), cb = dot(j[0], j[2]), cg = dot(j[0], j[1]);
    var amc = (a2 - c2) / b2, apc = (a2 + c2) / b2, ab = a2 / b2, cbb = c2 / b2;
    var A4 = (amc - 1) * (amc - 1) - 4 * cbb * ca * ca;
    var A3 = 4 * (amc * (1 - amc) * cb - (1 - apc) * ca * cg + 2 * cbb * ca * ca * cb);
    var A2 = 2 * (amc * amc - 1 + 2 * amc * amc * cb * cb + 2 * (1 - cbb) * ca * ca - 4 * apc * ca * cb * cg + 2 * (1 - ab) * cg * cg);
    var A1 = 4 * (-amc * (1 + amc) * cb + 2 * ab * cg * cg * cb - (1 - apc) * ca * cg);
    var A0 = (1 + amc) * (1 + amc) - 4 * ab * cg * cg;
    var roots = polyRoots([A0, A1, A2, A3, A4]), out = [];
    for (var i = 0; i < roots.length; i++) {
      var v = roots[i];
      if (v <= 0) continue;
      var den = 2 * (cg - v * ca);
      if (Math.abs(den) < 1e-12) continue;
      var u = ((amc - 1) * v * v - 2 * amc * cb * v + 1 + amc) / den;
      var q = 1 + v * v - 2 * v * cb;
      if (u <= 0 || q <= 0) continue;
      var s1 = Math.sqrt(b2 / q);
      var pose = absoluteOrientation(X, [scale(j[0], s1), scale(j[1], u * s1), scale(j[2], v * s1)]);
      if (pose.R.every(isFinite) && pose.t.every(isFinite)) out.push(pose);
    }
    return out;
  }

  function reprojError(pose, X, b) {
    var p = project(pose, X);
    return p[2] <= 0 ? Infinity : Math.hypot(p[0] - b[0], p[1] - b[1]);
  }

  function solve6(A, g) { // Gaussian elimination with partial pivoting
    var n = 6, M = A.map(function (r, i) { return r.concat([g[i]]); }), i, j, k;
    for (i = 0; i < n; i++) {
      var p = i;
      for (j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j;
      var tmp = M[i]; M[i] = M[p]; M[p] = tmp;
      if (Math.abs(M[i][i]) < 1e-18) return null;
      for (j = i + 1; j < n; j++) { var f = M[j][i] / M[i][i]; for (k = i; k <= n; k++) M[j][k] -= f * M[i][k]; }
    }
    var x = new Array(n);
    for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }

  // Levenberg–Marquardt on reprojection error over the given correspondences; R is updated as exp(ω)·R.
  function refinePose(pose, matches, idx) {
    var R = pose.R.slice(), t = pose.t.slice(), lambda = 1e-3, h = 1e-6;
    function resid(R, t) {
      var r = [];
      for (var i = 0; i < idx.length; i++) { var m = matches[idx[i]], p = project({ R: R, t: t }, m.X); r.push(p[0] - m.b[0], p[1] - m.b[1]); }
      return r;
    }
    function step(R, t, d) { return { R: mm(rodrigues([d[0], d[1], d[2]]), R), t: [t[0] + d[3], t[1] + d[4], t[2] + d[5]] }; }
    function cost(r) { var s = 0; for (var i = 0; i < r.length; i++) s += r[i] * r[i]; return s; }
    var r = resid(R, t), c = cost(r);
    for (var it = 0; it < 30; it++) {
      var J = [];
      for (var k = 0; k < 6; k++) {
        var d = [0, 0, 0, 0, 0, 0]; d[k] = h;
        var q = step(R, t, d), rk = resid(q.R, q.t);
        J.push(rk.map(function (v, i) { return (v - r[i]) / h; }));
      }
      var A = [], g = [];
      for (var a = 0; a < 6; a++) {
        A.push([]);
        var ga = 0;
        for (var i = 0; i < r.length; i++) ga += J[a][i] * r[i];
        g.push(-ga);
        for (var b = 0; b < 6; b++) { var s = 0; for (i = 0; i < r.length; i++) s += J[a][i] * J[b][i]; A[a].push(s); }
      }
      var improved = false;
      for (var tries = 0; tries < 10; tries++) {
        var Ad = A.map(function (row, i) { return row.map(function (v, j) { return i === j ? v * (1 + lambda) : v; }); });
        var dlt = solve6(Ad, g);
        if (!dlt) { lambda *= 10; continue; }
        var nq = step(R, t, dlt), nr = resid(nq.R, nq.t), nc = cost(nr);
        if (nc < c) { improved = c - nc > 1e-10 * c; R = nq.R; t = nq.t; r = nr; c = nc; lambda = Math.max(1e-7, lambda * 0.3); break; }
        lambda *= 10;
      }
      if (!improved) break;
    }
    return { R: R, t: t };
  }

  // P3P-RANSAC with a fourth point to pick among the P3P solutions. Every iteration is logged for the animation.
  function pnpRansac(matches, thr, seed) {
    var n = matches.length, r = rng32(seed), log = [], best = null, bestCount = -1, needed = 500, maxIter = 500;
    var rays = matches.map(function (m) { return bearing(m.b); });
    function countInliers(pose) { var c = 0; for (var i = 0; i < n; i++) if (reprojError(pose, matches[i].X, matches[i].b) < thr) c++; return c; }
    if (n < 4) return null;
    for (var it = 0; it < Math.min(maxIter, needed); it++) {
      var s = [];
      while (s.length < 4) { var k = Math.floor(r() * n); if (s.indexOf(k) < 0) s.push(k); }
      var sols = p3p([matches[s[0]].X, matches[s[1]].X, matches[s[2]].X], [rays[s[0]], rays[s[1]], rays[s[2]]]), pose = null, err = Infinity;
      for (var i = 0; i < sols.length; i++) {
        var e = reprojError(sols[i], matches[s[3]].X, matches[s[3]].b);
        if (e < err) { err = e; pose = sols[i]; }
      }
      var count = pose ? countInliers(pose) : 0;
      log.push({ sample: s, pose: pose, count: count });
      if (pose && count > bestCount) {
        bestCount = count; best = pose;
        var w = count / n;
        needed = w >= 1 ? 0 : Math.ceil(Math.log(1 - 0.999) / Math.log(1 - Math.pow(w, 4)));
      }
    }
    if (!best) return { log: log, pose: null, inliers: [], count: 0 };
    var pose2 = best, inl;
    for (var round = 0; round < 3; round++) {
      inl = [];
      for (i = 0; i < n; i++) if (reprojError(pose2, matches[i].X, matches[i].b) < thr) inl.push(i);
      if (inl.length < 4) break;
      pose2 = refinePose(pose2, matches, inl);
    }
    var inliers = matches.map(function (m) { return reprojError(pose2, m.X, m.b) < thr; }), se = 0, cnt = 0;
    matches.forEach(function (m, i) { if (inliers[i]) { var e = reprojError(pose2, m.X, m.b); se += e * e; cnt++; } });
    return { log: log, pose: pose2, ransacPose: best, inliers: inliers, count: cnt, rmse: cnt ? Math.sqrt(se / cnt) : 0 };
  }

  function poseError(est, truth) {
    return { rot: rotAngle(mm(est.R, mt(truth.R))) * 180 / Math.PI, pos: norm(sub(centre(est), centre(truth))) };
  }

  // ---------- Colour maps ----------
  function turbo(t) {
    t = Math.max(0, Math.min(1, t));
    return [0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))),
      0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))),
      0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))];
  }
  var DEPTH_RAMP = [[0.93, 0.96, 0.97], [0.22, 0.7, 0.67], [0.1, 0.23, 0.29], [0.04, 0.1, 0.13]];
  function depthColour(t) {
    t = Math.max(0, Math.min(1, t)) * (DEPTH_RAMP.length - 1);
    var i = Math.min(DEPTH_RAMP.length - 2, Math.floor(t)), f = t - i, a = DEPTH_RAMP[i], b = DEPTH_RAMP[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  var core = {
    W: W, H: H, F: F, lookAt: lookAt, centre: centre, project: project, unproject: unproject, bearing: bearing, rodrigues: rodrigues, mm: mm,
    render: render, soften: soften, harris: harris, liftKeypoints: liftKeypoints, simulateMatches: simulateMatches,
    polyRoots: polyRoots, absoluteOrientation: absoluteOrientation, p3p: p3p, refinePose: refinePose, pnpRansac: pnpRansac, poseError: poseError, rng32: rng32
  };
  if (typeof module === "object" && module.exports) module.exports = core;
  if (typeof document === "undefined") return;

  // ---------- Page ----------
  var TRUE_EYE = [0.35, 1.5, -0.4], TRUE_AT = [-0.15, 1.05, 5.0], MAX_ROT = 10, MAX_POS = 0.5, MAX_MATCHES = 100;
  var STEPS = {
    1: {
      explain: "We render the reconstruction at the pose the benchmark gives for the target view. The reconstruction lives in its own frame, so the render does not line up with the target. We match keypoints between the two images in 2D (SuperPoint + LightGlue in the paper; simulated here). Hover a match to follow it.",
      a: "Render at the given pose", b: "Target view", next: "Next: lift to 3D"
    },
    2: {
      explain: "Each keypoint in the render takes its depth from the render and back-projects into the reconstruction’s frame, so every 2D–2D match becomes a 2D–3D correspondence. Hover a keypoint on the depth map to follow its ray; drag the 3D view to orbit.",
      a: "Depth of the render", b: "Reconstruction frame · drag to orbit", next: "Next: solve PnP"
    },
    3: {
      explain: "RANSAC samples four correspondences, solves P3P on three, keeps the solution the fourth agrees with, and counts the matches that reproject within the threshold. The best pose is refined on all of its inliers: this is the target camera in the reconstruction’s frame.",
      a: "Target view · reprojected points", b: "Reconstruction frame · drag to orbit", next: "Next: re-render"
    },
    4: {
      explain: "At the solved pose, the render lines up with the target view, and what remains in the error map is content, not pose. Switch to the given pose to compare. Our protocol then refines this pose with test-time optimization over the co-visible region.",
      a: "Render ↔ target view", b: "Error · |render − target|", next: "Start over"
    }
  };

  function boot(root) {
    var q = function (s) { return root.querySelector(s); };
    var tabs = [].slice.call(root.querySelectorAll('[role="tab"]')), panel = q("[role=tabpanel]");
    var stage = q("[data-stage]"), canA = q("[data-canvas-a]"), canB = q("[data-canvas-b]"), links = q("[data-links]");
    var mediaA = canA.parentNode, mediaB = canB.parentNode, wipe = q("[data-wipe]");
    var wipeRender = q("[data-wipe-render]"), wipeTarget = q("[data-wipe-target]"), wipeChip = q("[data-wipe-chip]");
    var legend = q("[data-legend]"), runBtn = q("[data-run]"), toggle = q("[data-toggle]"), nextBtn = q("[data-next]");
    var nextLabel = q("[data-next-label]"), nextIcon = nextBtn.querySelector(".i-next"), restartIcon = nextBtn.querySelector(".i-restart");
    var OFFSET = 0.5, OUTLIERS = 0.3, NOISE = 1;
    var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

    var S = {
      step: 1, seed: 7, runSeed: 1, hover: -1, poseView: "solved", yaw: 0.8, pitch: 0.42,
      trueCam: lookAt(TRUE_EYE, TRUE_AT), target: null, given: null, givenCam: null, cands: [], matches: [],
      solve: null, anim: null, view: null, solved: null, images: {}
    };

    function offscreen(rgba) {
      var c = document.createElement("canvas"); c.width = W; c.height = H;
      var ctx = c.getContext("2d"), im = ctx.createImageData(W, H); im.data.set(rgba); ctx.putImageData(im, 0, 0);
      return c;
    }
    function depthImage(depth) {
      var lo = Infinity, hi = 0, k, rgba = new Uint8ClampedArray(W * H * 4);
      for (k = 0; k < depth.length; k++) { lo = Math.min(lo, depth[k]); hi = Math.max(hi, depth[k]); }
      for (k = 0; k < depth.length; k++) {
        var c = depthColour((depth[k] - lo) / (hi - lo));
        rgba[4 * k] = c[0] * 255; rgba[4 * k + 1] = c[1] * 255; rgba[4 * k + 2] = c[2] * 255; rgba[4 * k + 3] = 255;
      }
      return offscreen(rgba);
    }
    function errorImage(a, b) {
      var rgba = new Uint8ClampedArray(W * H * 4);
      for (var k = 0; k < W * H; k++) {
        var e = (Math.abs(a[4 * k] - b[4 * k]) + Math.abs(a[4 * k + 1] - b[4 * k + 1]) + Math.abs(a[4 * k + 2] - b[4 * k + 2])) / (3 * 255);
        var c = turbo(e / 0.35);
        rgba[4 * k] = c[0] * 255; rgba[4 * k + 1] = c[1] * 255; rgba[4 * k + 2] = c[2] * 255; rgba[4 * k + 3] = 255;
      }
      return offscreen(rgba);
    }

    // ----- Pipeline state -----
    function offsetPose() {
      var s = OFFSET, r = rng32(S.seed * 9973 + 11);
      var axis = unit([gauss(r), gauss(r), gauss(r)]), dir = unit([gauss(r), 0.6 * gauss(r), 0.6 * gauss(r)]);
      var R = mm(rodrigues(scale(axis, s * MAX_ROT * Math.PI / 180)), S.trueCam.R), C = add(centre(S.trueCam), scale(dir, s * MAX_POS));
      return { R: R, t: scale(mv(R, C), -1) };
    }
    function setGiven() {
      S.givenCam = offsetPose();
      var g = render(S.givenCam, true);
      g.rgb = soften(g.rgb);
      S.given = g;
      S.images.given = offscreen(g.rgb);
      S.images.depth = depthImage(g.depth);
      S.images.errGiven = errorImage(g.rgb, S.target.rgb);
      // Lift the whole depth map (every second pixel) as the reconstruction's point cloud for the 3D view.
      var pts = [], C = centre(S.givenCam);
      for (var v = 0; v < H; v += 2) for (var u = 0; u < W; u += 2) {
        var k = v * W + u, z = g.depth[k], X = unproject(S.givenCam, u + 0.5, v + 0.5, z);
        pts.push(X[0], X[1], X[2], g.normal[3 * k], g.normal[3 * k + 1], g.normal[3 * k + 2], g.rgb[4 * k], g.rgb[4 * k + 1], g.rgb[4 * k + 2], 2.6 * z / F);
      }
      S.cloud = new Float32Array(pts);
      S.cloudCentre = C;
      S.cands = liftKeypoints(harris(g.rgb, 320, 12), g, S.givenCam, S.target, S.trueCam);
      setMatches();
    }
    function setMatches() {
      S.matches = simulateMatches(S.cands, MAX_MATCHES, OUTLIERS, NOISE, S.seed * 31 + 5);
      invalidate();
    }
    function threshold() { return Math.max(3, 3 * NOISE); }
    function invalidate() {
      if (S.anim) cancelAnimationFrame(S.anim.raf);
      S.anim = null; S.solve = null; S.view = null; S.solved = null; S.hover = -1;
      if (S.step === 3) startRun();
      else if (S.step === 4) solveNow();
      redraw();
    }
    function solveNow() {
      S.solve = pnpRansac(S.matches, threshold(), S.runSeed);
      S.view = S.solve && S.solve.pose ? { pose: S.solve.pose, sample: null, inliersOf: S.solve.inliers, final: true, k: S.solve.log.length - 1 } : null;
      ensureSolvedRender();
    }
    function ensureSolvedRender() {
      if (S.solved || !S.solve || !S.solve.pose) return;
      var r = render(S.solve.pose, false);
      r.rgb = soften(r.rgb);
      S.solved = r;
      S.images.solved = offscreen(r.rgb);
      S.images.errSolved = errorImage(r.rgb, S.target.rgb);
    }
    function inliersFor(pose) {
      var thr = threshold();
      return S.matches.map(function (m) { return reprojError(pose, m.X, m.b) < thr; });
    }

    // RANSAC playback: slow for the first iterations, then fast-forward, then the refined pose.
    function startRun() {
      if (S.anim) cancelAnimationFrame(S.anim.raf);
      S.solved = null;
      var res = pnpRansac(S.matches, threshold(), ++S.runSeed);
      if (!res || reduceMotion.matches) { S.solve = res; S.anim = null; S.view = res && res.pose ? { pose: res.pose, inliersOf: res.inliers, final: true, k: res.log.length - 1 } : null; redraw(); return; }
      S.solve = null;
      var n = res.log.length, times = [], t = 0, k;
      for (k = 0; k < n; k++) { times.push(t); t += Math.max(60, 420 * Math.pow(0.86, k)); }
      if (t > 4200) { var head = Math.min(n, 18), tHead = times[head - 1] || 0; for (k = head; k < n; k++) times[k] = tHead + (k - head + 1) * (4200 - tHead) / (n - head); t = 4200; }
      var tEnd = t + 700, t0 = performance.now(), best = -1, bestK = -1;
      S.anim = { raf: 0 };
      (function frame(now) {
        var el = now - t0;
        if (el >= tEnd) { S.anim = null; S.solve = res; S.view = { pose: res.pose, inliersOf: res.inliers, final: true, k: n - 1 }; redraw(); return; }
        k = 0;
        while (k + 1 < n && times[k + 1] <= el) k++;
        for (var i = 0; i <= k; i++) if (res.log[i].count > best) { best = res.log[i].count; bestK = i; }
        var e = res.log[k];
        S.view = el > t ? { pose: res.ransacPose, inliersOf: inliersFor(res.ransacPose), best: best, k: k, refining: true }
          : { pose: e.pose, sample: e.sample, inliersOf: e.pose ? inliersFor(e.pose) : null, best: best, bestPose: bestK >= 0 ? res.log[bestK].pose : null, k: k };
        redraw();
        S.anim.raf = requestAnimationFrame(frame);
      })(t0);
    }

    // ----- Drawing -----
    var dpr = 1, css = {};
    function readTheme() {
      var cs = getComputedStyle(document.documentElement);
      ["deep", "on-deep", "misaligned", "teal"].forEach(function (k) { css[k] = cs.getPropertyValue("--" + k).trim(); });
    }
    function fit(c) {
      var w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      var ctx = c.getContext("2d");
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      return ctx;
    }
    function dot2(ctx, x, y, r, fill, stroke) {
      ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = dpr; ctx.stroke(); }
    }
    function line(ctx, a, b, colour, width, dash) {
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
      ctx.strokeStyle = colour; ctx.lineWidth = width * dpr; ctx.setLineDash(dash ? [dash * dpr, dash * dpr] : []); ctx.stroke(); ctx.setLineDash([]);
    }
    var TEAL = "#38b2ac", DARK = "#0b1a22", GREY = "#9aa7b1", AMBER_ON_DEEP = "#f6ad55", WHITE = "#ffffff";

    function drawImage(c, img) {
      var ctx = fit(c);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(img, 0, 0, c.width, c.height);
      return ctx;
    }

    function drawLinks() {
      var ctx = fit(links);
      ctx.clearRect(0, 0, links.width, links.height);
      if (S.step !== 1) return;
      var rs = stage.getBoundingClientRect(), ra = mediaA.getBoundingClientRect(), rb = mediaB.getBoundingClientRect();
      function pa(p) { return [(ra.left - rs.left + p[0] / W * ra.width) * dpr, (ra.top - rs.top + p[1] / H * ra.height) * dpr]; }
      function pb(p) { return [(rb.left - rs.left + p[0] / W * rb.width) * dpr, (rb.top - rs.top + p[1] / H * rb.height) * dpr]; }
      var inl = S.solve && S.solve.pose ? S.solve.inliers : null;
      ctx.globalAlpha = S.hover >= 0 ? 0.3 : 0.65;
      S.matches.forEach(function (m, i) {
        var bad = inl && !inl[i];
        line(ctx, pa(m.a), pb(m.b), bad ? GREY : TEAL, 1.1, bad ? 3 : 0);
      });
      S.matches.forEach(function (m, i) {
        var bad = inl && !inl[i];
        dot2(ctx, pa(m.a)[0], pa(m.a)[1], 2.6 * dpr, bad ? GREY : TEAL, DARK);
        dot2(ctx, pb(m.b)[0], pb(m.b)[1], 2.6 * dpr, bad ? GREY : TEAL, DARK);
      });
      ctx.globalAlpha = 1;
      if (S.hover >= 0) {
        var m = S.matches[S.hover];
        line(ctx, pa(m.a), pb(m.b), DARK, 4);
        line(ctx, pa(m.a), pb(m.b), WHITE, 2);
        dot2(ctx, pa(m.a)[0], pa(m.a)[1], 5 * dpr, TEAL, WHITE);
        dot2(ctx, pb(m.b)[0], pb(m.b)[1], 5 * dpr, TEAL, WHITE);
      }
    }

    function label(ctx, x, y, text) {
      ctx.font = 600 * 1 + " " + 12 * dpr + "px 'Noto Sans', system-ui, sans-serif";
      var w = ctx.measureText(text).width + 12 * dpr, h = 20 * dpr;
      x = Math.min(Math.max(x, 0), ctx.canvas.width - w); y = Math.min(Math.max(y, 0), ctx.canvas.height - h);
      ctx.fillStyle = "rgba(11,26,34,0.85)"; ctx.fillRect(x, y, w, h);
      ctx.fillStyle = WHITE; ctx.textBaseline = "middle"; ctx.fillText(text, x + 6 * dpr, y + h / 2);
    }

    function drawDepth() {
      var ctx = drawImage(canA, S.images.depth), sx = canA.width / W, sy = canA.height / H;
      S.matches.forEach(function (m, i) { if (i !== S.hover) dot2(ctx, m.a[0] * sx, m.a[1] * sy, 2.8 * dpr, TEAL, WHITE); });
      if (S.hover >= 0) {
        var m = S.matches[S.hover];
        dot2(ctx, m.a[0] * sx, m.a[1] * sy, 6 * dpr, TEAL, WHITE);
        label(ctx, m.a[0] * sx + 10 * dpr, m.a[1] * sy - 26 * dpr, "z = " + m.z.toFixed(2) + " m");
      }
    }

    function drawReprojections() {
      var ctx = drawImage(canA, S.images.target), sx = canA.width / W, sy = canA.height / H, v = S.view;
      function P(p) { return [p[0] * sx, p[1] * sy]; }
      S.matches.forEach(function (m, i) {
        var b = P(m.b);
        if (!v || !v.pose) { dot2(ctx, b[0], b[1], 2.6 * dpr, GREY, DARK); return; }
        var p = project(v.pose, m.X), q = P(p), ok = v.inliersOf[i];
        if (p[2] > 0) { line(ctx, b, q, ok ? TEAL : GREY, ok ? 1.4 : 1, ok ? 0 : 3); }
        if (ok) { dot2(ctx, b[0], b[1], 2.6 * dpr, TEAL, DARK); if (p[2] > 0) dot2(ctx, q[0], q[1], 3.4 * dpr, null, WHITE); }
        else dot2(ctx, b[0], b[1], 3 * dpr, null, GREY);
      });
      if (v && v.sample) v.sample.forEach(function (i) { var b = P(S.matches[i].b); dot2(ctx, b[0], b[1], 8 * dpr, null, DARK); dot2(ctx, b[0], b[1], 7 * dpr, null, WHITE); });
      if (S.hover >= 0 && v && v.pose) {
        var m = S.matches[S.hover], b = P(m.b), e = reprojError(v.pose, m.X, m.b);
        dot2(ctx, b[0], b[1], 6 * dpr, null, WHITE);
        label(ctx, b[0] + 10 * dpr, b[1] - 26 * dpr, v.inliersOf[S.hover] ? "residual " + e.toFixed(1) + " px" : "outlier · " + (isFinite(e) ? e.toFixed(0) + " px" : "behind camera"));
      }
    }

    // Software point splatting of the lifted depth map, seen from an orbiting viewer; cameras drawn on top.
    var zbuf = null, imgBuf = null;
    function orbitCam(w, h) {
      var target = [0.4, 1.25, 2.2], r = 7.2, cp = Math.cos(S.pitch);
      var eye = add(target, [r * Math.sin(S.yaw) * cp, r * Math.sin(S.pitch), -r * Math.cos(S.yaw) * cp]);
      var cam = lookAt(eye, target);
      cam.eye = eye; cam.f = 0.8 * w; cam.cx = w / 2; cam.cy = h / 2;
      return cam;
    }
    function oproj(cam, X) {
      var p = add(mv(cam.R, X), cam.t);
      return p[2] > 0.05 ? [cam.f * p[0] / p[2] + cam.cx, cam.f * p[1] / p[2] + cam.cy, p[2]] : null;
    }
    function frustum(ctx, oc, pose, colour, width, dash) {
      var C = centre(pose), d = 0.55, corners = [[0, 0], [W, 0], [W, H], [0, H]].map(function (c) { return unproject(pose, c[0], c[1], d); });
      var c0 = oproj(oc, C), cs = corners.map(function (X) { return oproj(oc, X); });
      if (!c0 || cs.some(function (p) { return !p; })) return;
      ctx.lineJoin = "round";
      for (var i = 0; i < 4; i++) { line(ctx, c0, cs[i], colour, width, dash); line(ctx, cs[i], cs[(i + 1) % 4], colour, width, dash); }
      // a small tab on the top edge marks "up"
      var top = unproject(pose, W / 2, -0.12 * H, d), tp = oproj(oc, top);
      if (tp) { line(ctx, cs[0], tp, colour, width, dash); line(ctx, tp, cs[1], colour, width, dash); }
    }
    function draw3D() {
      var ctx = fit(canB), w = canB.width, h = canB.height, oc = orbitCam(w, h), n = w * h;
      if (!imgBuf || imgBuf.width !== w || imgBuf.height !== h) { imgBuf = ctx.createImageData(w, h); zbuf = new Float32Array(n); }
      var data = imgBuf.data, bg = hexRGB(css.deep || "#1b3a4b"), i, k;
      for (k = 0; k < n; k++) { data[4 * k] = bg[0]; data[4 * k + 1] = bg[1]; data[4 * k + 2] = bg[2]; data[4 * k + 3] = 255; zbuf[k] = Infinity; }
      var P = S.cloud, R = oc.R, t = oc.t, e = oc.eye, f = oc.f, cx = oc.cx, cy = oc.cy;
      for (i = 0; i < P.length; i += 10) {
        var x = P[i], y = P[i + 1], z = P[i + 2];
        if (P[i + 3] * (e[0] - x) + P[i + 4] * (e[1] - y) + P[i + 5] * (e[2] - z) <= 0) continue; // back-facing: cut away
        var zc = R[6] * x + R[7] * y + R[8] * z + t[2];
        if (zc < 0.1) continue;
        var u = (f * (R[0] * x + R[1] * y + R[2] * z + t[0]) / zc + cx) | 0, v = (f * (R[3] * x + R[4] * y + R[5] * z + t[1]) / zc + cy) | 0;
        var s = Math.max(1, Math.min(6, Math.ceil(P[i + 9] * f / zc))), u0 = u - (s >> 1), v0 = v - (s >> 1);
        for (var yy = v0; yy < v0 + s; yy++) {
          if (yy < 0 || yy >= h) continue;
          for (var xx = u0; xx < u0 + s; xx++) {
            if (xx < 0 || xx >= w) continue;
            k = yy * w + xx;
            if (zc < zbuf[k]) { zbuf[k] = zc; data[4 * k] = P[i + 6]; data[4 * k + 1] = P[i + 7]; data[4 * k + 2] = P[i + 8]; }
          }
        }
      }
      ctx.putImageData(imgBuf, 0, 0);

      var Cg = oproj(oc, centre(S.givenCam)), v = S.view;
      if (S.step === 2) {
        ctx.globalAlpha = S.hover >= 0 ? 0.2 : 0.45;
        S.matches.forEach(function (m) { var p = oproj(oc, m.X); if (Cg && p) line(ctx, Cg, p, TEAL, 1); });
        ctx.globalAlpha = 1;
        S.matches.forEach(function (m) { var p = oproj(oc, m.X); if (p) dot2(ctx, p[0], p[1], 2.8 * dpr, TEAL, DARK); });
        frustum(ctx, oc, S.givenCam, AMBER_ON_DEEP, 2);
        if (S.hover >= 0) {
          var hp = oproj(oc, S.matches[S.hover].X);
          if (Cg && hp) { line(ctx, Cg, hp, DARK, 4); line(ctx, Cg, hp, WHITE, 2); dot2(ctx, hp[0], hp[1], 6 * dpr, TEAL, WHITE); }
        }
      } else {
        S.matches.forEach(function (m, i) {
          var p = oproj(oc, m.X);
          if (p) dot2(ctx, p[0], p[1], 2.6 * dpr, v && v.inliersOf ? (v.inliersOf[i] ? TEAL : GREY) : GREY, DARK);
        });
        frustum(ctx, oc, S.trueCam, css["on-deep"] || "#eef4f8", 1.5, 4);
        frustum(ctx, oc, S.givenCam, AMBER_ON_DEEP, 2);
        if (v && v.bestPose && !v.final) frustum(ctx, oc, v.bestPose, TEAL, 1.2);
        if (v && v.pose) frustum(ctx, oc, v.pose, TEAL, v.final ? 2.5 : 1.8);
      }
    }
    function hexRGB(s) {
      var m = /^#?([0-9a-f]{6})$/i.exec(s);
      if (!m) return [27, 58, 75];
      var n = parseInt(m[1], 16);
      return [n >> 16, (n >> 8) & 255, n & 255];
    }

    function drawWipe() {
      var given = S.poseView === "given" || !S.images.solved, img = given ? S.images.given : S.images.solved;
      wipeRender.getContext("2d").drawImage(img, 0, 0);
      wipeChip.textContent = given ? "GIVEN POSE" : "SOLVED POSE";
      wipeChip.classList.toggle("aligned", !given);
      drawImage(canB, given ? S.images.errGiven : S.images.errSolved);
      toggle.querySelectorAll("button").forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-pose") === (given ? "given" : "solved")));
        if (b.getAttribute("data-pose") === "solved") b.disabled = !S.images.solved;
      });
    }

    function redraw() {
      if (!S.target) return;
      dpr = Math.min(2, window.devicePixelRatio || 1);
      readTheme();
      var st = STEPS[S.step];
      wipe.hidden = S.step !== 4; canA.hidden = S.step === 4;
      legend.hidden = S.step !== 2 && S.step !== 3;
      legend.querySelectorAll("[data-show]").forEach(function (li) { li.hidden = li.getAttribute("data-show").indexOf(String(S.step)) < 0; });
      runBtn.hidden = S.step !== 3; runBtn.disabled = !!S.anim;
      toggle.hidden = S.step !== 4;
      canB.tabIndex = S.step === 2 || S.step === 3 ? 0 : -1;
      canB.classList.toggle("orbit", S.step === 2 || S.step === 3);
      if (S.step === 1) { drawImage(canA, S.images.given); drawImage(canB, S.images.target); }
      else if (S.step === 2) { drawDepth(); draw3D(); }
      else if (S.step === 3) { drawReprojections(); draw3D(); }
      else drawWipe();
      drawLinks();
      canA.setAttribute("aria-label", st.a); canB.setAttribute("aria-label", st.b);
    }

    // Slide the new step in from the side it comes from.
    var explain = q("[data-explain]");
    function slide(dir) {
      if (!dir || reduceMotion.matches) return;
      [explain, stage].forEach(function (el) {
        el.classList.remove("slide-next", "slide-prev"); void el.offsetWidth;
        el.classList.add(dir > 0 ? "slide-next" : "slide-prev");
      });
    }

    function setStep(n, focus) {
      var dir = S.target ? n - S.step : 0;
      S.step = n; S.hover = -1;
      tabs.forEach(function (t) {
        var on = +t.getAttribute("data-step") === n;
        t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1;
        if (on) { panel.setAttribute("aria-labelledby", t.id); if (focus) t.focus(); }
      });
      var st = STEPS[n];
      explain.textContent = st.explain;
      q("[data-label-a]").textContent = st.a;
      q("[data-label-a]").classList.toggle("misaligned", n === 1);
      q("[data-label-b]").textContent = st.b;
      nextLabel.textContent = st.next;
      nextIcon.toggleAttribute("hidden", n === 4); restartIcon.toggleAttribute("hidden", n !== 4); // SVG has no .hidden property
      if (n === 3 && !S.solve && !S.anim) startRun();
      if (n === 4) {
        if (S.anim) { cancelAnimationFrame(S.anim.raf); S.anim = null; }
        if (!S.solve) solveNow(); else ensureSolvedRender();
        S.poseView = "solved";
      }
      redraw();
      slide(dir);
    }

    // ----- Events -----
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { setStep(+t.getAttribute("data-step"), false); });
      t.addEventListener("keydown", function (e) {
        var j = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : -2;
        if (j === -2) return;
        e.preventDefault();
        setStep(+tabs[(j + tabs.length) % tabs.length].getAttribute("data-step"), true);
      });
    });
    nextBtn.addEventListener("click", function () { setStep(S.step === 4 ? 1 : S.step + 1, false); });
    runBtn.addEventListener("click", function () { startRun(); });
    toggle.addEventListener("click", function (e) {
      var b = e.target.closest("button");
      if (b && !b.disabled) { S.poseView = b.getAttribute("data-pose"); redraw(); }
    });

    function nearest(list, x, y, maxD) {
      var bi = -1, bd = maxD * maxD;
      list.forEach(function (p, i) { var d = (p[0] - x) * (p[0] - x) + (p[1] - y) * (p[1] - y); if (d < bd) { bd = d; bi = i; } });
      return bi;
    }
    function imageCoords(media, e) {
      var r = media.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return null;
      return { x: (e.clientX - r.left) / r.width * W, y: (e.clientY - r.top) / r.height * H, s: W / r.width };
    }
    stage.addEventListener("pointermove", function (e) {
      if (!S.target || drag) return;
      var h = -1, a = imageCoords(mediaA, e), b = imageCoords(mediaB, e);
      if (S.step === 1) {
        if (a) h = nearest(S.matches.map(function (m) { return m.a; }), a.x, a.y, 14 * a.s);
        else if (b) h = nearest(S.matches.map(function (m) { return m.b; }), b.x, b.y, 14 * b.s);
      } else if (S.step === 2 && a) h = nearest(S.matches.map(function (m) { return m.a; }), a.x, a.y, 14 * a.s);
      else if (S.step === 3 && a) h = nearest(S.matches.map(function (m) { return m.b; }), a.x, a.y, 14 * a.s);
      if (h !== S.hover) { S.hover = h; if (!S.anim) redraw(); }
    });
    stage.addEventListener("pointerleave", function () { if (S.hover >= 0) { S.hover = -1; if (!S.anim) redraw(); } });

    var drag = null;
    canB.addEventListener("pointerdown", function (e) {
      if (S.step !== 2 && S.step !== 3) return;
      drag = { x: e.clientX, y: e.clientY, yaw: S.yaw, pitch: S.pitch };
      canB.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    canB.addEventListener("pointermove", function (e) {
      if (!drag) return;
      S.yaw = drag.yaw - (e.clientX - drag.x) * 0.008;
      S.pitch = Math.max(-0.15, Math.min(1.35, drag.pitch + (e.clientY - drag.y) * 0.008));
      if (!S.anim) redraw();
    });
    function endDrag() { drag = null; }
    canB.addEventListener("pointerup", endDrag);
    canB.addEventListener("pointercancel", endDrag);
    canB.addEventListener("keydown", function (e) {
      if (S.step !== 2 && S.step !== 3) return;
      var d = { ArrowLeft: [0.08, 0], ArrowRight: [-0.08, 0], ArrowUp: [0, 0.06], ArrowDown: [0, -0.06] }[e.key];
      if (!d) return;
      e.preventDefault();
      S.yaw += d[0]; S.pitch = Math.max(-0.15, Math.min(1.35, S.pitch + d[1]));
      if (!S.anim) redraw();
    });

    var resizeRaf = 0;
    function onResize() { cancelAnimationFrame(resizeRaf); resizeRaf = requestAnimationFrame(function () { if (!S.anim) redraw(); }); }
    window.addEventListener("resize", onResize);
    // The page fit (script.js) can resize the demo without a window resize.
    if (window.ResizeObserver) new ResizeObserver(onResize).observe(stage);
    var scheme = window.matchMedia("(prefers-color-scheme: dark)");
    if (scheme.addEventListener) scheme.addEventListener("change", function () { if (!S.anim) redraw(); });
    document.addEventListener("themechange", function () { if (!S.anim) redraw(); });

    // ----- Start -----
    function start() {
      var t = render(S.trueCam, false);
      S.target = t;
      S.images.target = offscreen(t.rgb);
      wipeTarget.getContext("2d").drawImage(S.images.target, 0, 0);
      setGiven();
      root.classList.add("ready");
      S.step = 1;
      setStep(S.step);
    }
    wipeRender.width = wipeTarget.width = W; wipeRender.height = wipeTarget.height = H;
    // Render as soon as the page has loaded, so the demo is ready before anyone scrolls to it.
    if (document.readyState === "complete") setTimeout(start, 0);
    else window.addEventListener("load", function () { setTimeout(start, 0); });
  }

  document.querySelectorAll("[data-pnp-demo]").forEach(boot);
})();
