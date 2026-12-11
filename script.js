// Aligned NVS project page. Everything is on the page from the first paint: nothing is tied to the scroll position.
var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

// Compare slider: starts split in the middle; only dragging or the arrow keys move it.
$all("[data-compare]").forEach(function (el) {
  var input = el.querySelector("input"), after = el.querySelector(".after"), bar = el.querySelector(".bar");
  function set() { var p = input.value; after.style.clipPath = "inset(0 0 0 " + p + "%)"; bar.style.left = p + "%"; }
  input.addEventListener("input", set); set();
});

// Teaser view toggle: error overlaid on the ground truth, or the render itself (with an opacity slider over the ground truth)
var viewToggle = document.querySelector("[data-view-toggle]");
if (viewToggle) {
  var viewCompare = document.querySelector("#teaser [data-compare]");
  var viewBtns = $all("button", viewToggle), legends = $all("[data-view-legend]");
  viewToggle.addEventListener("click", function (e) {
    var b = e.target.closest("button[data-view]");
    if (!b) return;
    var v = b.getAttribute("data-view");
    viewCompare.setAttribute("data-view", v);
    viewBtns.forEach(function (x) { x.setAttribute("aria-pressed", x === b); });
    legends.forEach(function (l) { l.hidden = l.getAttribute("data-view-legend") !== v; });
  });
  // 0 shows the ground truth, 100 the render only; 50/50 by default
  var opacityRange = document.querySelector("[data-render-opacity]"), opacityReset = document.querySelector("[data-opacity-reset]");
  var setOpacity = function () {
    viewCompare.style.setProperty("--render-opacity", opacityRange.value / 100);
    opacityReset.disabled = Number(opacityRange.value) === 50;
  };
  opacityRange.addEventListener("input", setOpacity);
  opacityReset.addEventListener("click", function () { opacityRange.value = 50; setOpacity(); opacityRange.focus(); });
  setOpacity();
}

// Results tables, read once so the ranking animation and the qualitative numbers use exactly the table's figures.
// Per panel: dataset columns, and per group (tto | ours | gt) the methods in row order with their values.
function readTable(panel) {
  var heads = $all("thead th", panel).map(function (th) { return th.textContent.trim(); });
  var out = { cols: heads.slice(1), groups: { tto: [], ours: [], gt: [] } }, g = null;
  $all("tbody tr", panel).forEach(function (tr) {
    if (tr.classList.contains("group")) {
      var t = tr.textContent.toLowerCase();
      g = t.indexOf("protocol") >= 0 ? "ours" : t.indexOf("gt") >= 0 ? "gt" : "tto";
      return;
    }
    var cells = $all("td", tr).map(function (td) { return td.textContent.trim(); });
    out.groups[g].push({ name: cells[0], vals: cells.slice(1).map(Number), ours: tr.classList.contains("ours") });
  });
  return out;
}
var tables = {};
$all(".panel").forEach(function (p) { tables[p.id.replace("panel-", "")] = readTable(p); });
function lookup(res, group, name, col) {
  var t = tables[res], i = t.cols.indexOf(col), row = t.groups[group].filter(function (r) { return r.name === name; })[0];
  return row ? row.vals[i] : null;
}

// Ranking animation: per dataset, the methods sorted by PSNR. It alternates between TTO only and our protocol;
// the chips slide to their new places. Pause, or pick a state, to stop it.
var ranks = (function () {
  var root = document.querySelector("[data-ranks]");
  if (!root) return null;
  var grid = root.querySelector("[data-rank-grid]"), toggleBtns = $all("[data-rank-toggle] button", root), playBtn = root.querySelector("[data-rank-play]");
  var res = "native", state = "tto", playing = !reduce, timer = 0, chips = {}, cols = [];
  var ROW = 34, HOLD = 2600;

  function datasetCols(t) { return t.cols.filter(function (c) { return !/ssim|lpips/i.test(c); }); }

  function build() {
    var t = tables[res], names = t.groups.tto.map(function (r) { return r.name; });
    grid.textContent = ""; chips = {}; cols = datasetCols(t);
    grid.style.setProperty("--cols-wide", "minmax(0,1.14fr) repeat(" + (cols.length - 1) + ", minmax(0,1fr))");
    cols.forEach(function (col) {
      // The star stays with the method that is best in this column under our protocol, in both states
      var ci = t.cols.indexOf(col), top = Math.max.apply(null, t.groups.ours.map(function (r) { return r.vals[ci]; }));
      var best = t.groups.ours.filter(function (r) { return r.vals[ci] === top; }).map(function (r) { return r.name; });
      var c = document.createElement("div"); c.className = "rank-col" + (/avg/i.test(col) ? " avg" : "");
      var h = document.createElement("div"); h.className = "rank-title"; h.textContent = col.replace(/^Avg PSNR$/i, "Average"); c.appendChild(h);
      var body = document.createElement("div"); body.className = "rank-body"; body.style.height = names.length * ROW + "px";
      names.forEach(function (n, i) {
        var num = document.createElement("span"); num.className = "rank-n"; num.textContent = i + 1; num.style.top = i * ROW + "px"; body.appendChild(num);
      });
      chips[col] = {};
      names.forEach(function (n) {
        var row = t.groups.tto.filter(function (r) { return r.name === n; })[0];
        var chip = document.createElement("div"); chip.className = "rank-chip" + (row.ours ? " ours" : ""); chip.setAttribute("data-method", n);
        var a = document.createElement("span"); a.className = "m"; a.textContent = n;
        var v = document.createElement("span"); v.className = "v";
        chip.appendChild(a);
        if (best.indexOf(n) >= 0) {
          chip.classList.add("best");
          var s = document.createElement("span"); s.className = "star"; s.title = "Best under our protocol";
          s.innerHTML = '<svg viewBox="0 0 24 24" role="img" aria-label="Best under our protocol"><path d="M12 2.5l2.9 6.1 6.6.8-4.9 4.6 1.3 6.6L12 17.3l-5.9 3.3 1.3-6.6-4.9-4.6 6.6-.8z"/></svg>';
          chip.appendChild(s);
        }
        chip.appendChild(v); body.appendChild(chip);
        chips[col][n] = { el: chip, v: v, shown: null };
      });
      c.appendChild(body); grid.appendChild(c);
    });
    place(false);
  }

  function tween(c, to) {
    var from = c.shown == null ? to : c.shown, t0 = performance.now(), dur = reduce ? 0 : 900;
    c.shown = to;
    if (c.raf) cancelAnimationFrame(c.raf);
    (function step(now) {
      var k = dur ? Math.min(1, (now - t0) / dur) : 1, e = 1 - Math.pow(1 - k, 3);
      c.v.textContent = (from + (to - from) * e).toFixed(2);
      if (k < 1) c.raf = requestAnimationFrame(step);
    })(t0);
  }

  function place(animate) {
    var t = tables[res];
    grid.classList.toggle("still", !animate);
    grid.setAttribute("data-state", state);
    cols.forEach(function (col) {
      var ci = t.cols.indexOf(col);
      var rows = t.groups[state].map(function (r, i) { return { name: r.name, v: r.vals[ci], i: i }; });
      rows.sort(function (x, y) { return y.v - x.v || x.i - y.i; });
      rows.forEach(function (r, k) {
        var c = chips[col][r.name];
        c.el.style.transform = "translateY(" + k * ROW + "px)";
        if (animate) tween(c, r.v); else { c.shown = r.v; c.v.textContent = r.v.toFixed(2); }
      });
    });
    toggleBtns.forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-state") === state); });
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing) return;
    timer = setTimeout(function () { state = state === "tto" ? "ours" : "tto"; place(true); schedule(); }, state === "tto" ? HOLD : HOLD + 1400);
  }
  function setPlaying(on) {
    playing = on; playBtn.textContent = on ? "Pause" : "Play"; playBtn.setAttribute("aria-pressed", on); schedule();
  }

  toggleBtns.forEach(function (b) {
    b.addEventListener("click", function () { setPlaying(false); state = b.getAttribute("data-state"); place(true); });
  });
  playBtn.addEventListener("click", function () { setPlaying(!playing); });
  // Follow one method across datasets
  grid.addEventListener("pointerover", function (e) {
    var c = e.target.closest(".rank-chip"); grid.setAttribute("data-hl", c ? c.getAttribute("data-method") : "");
    $all(".rank-chip", grid).forEach(function (x) { x.classList.toggle("hl", !!c && x.getAttribute("data-method") === c.getAttribute("data-method")); });
    grid.classList.toggle("has-hl", !!c);
  });
  grid.addEventListener("pointerleave", function () { grid.classList.remove("has-hl"); $all(".rank-chip.hl", grid).forEach(function (x) { x.classList.remove("hl"); }); });

  build(); setPlaying(playing);
  return { setRes: function (r) { if (r !== res && tables[r]) { res = r; build(); } } };
})();

// Segmented control for the results tables (also switches the ranking animation)
var seg = document.querySelector(".seg");
if (seg) {
  var tabs = $all("[role=tab]", seg), thumb = seg.querySelector(".seg-thumb");
  var place = function () {
    var t = tabs.filter(function (b) { return b.getAttribute("aria-selected") === "true"; })[0];
    thumb.style.width = t.offsetWidth + "px"; thumb.style.transform = "translateX(" + t.offsetLeft + "px)";
  };
  var select = function (tab) {
    tabs.forEach(function (b) {
      var on = b === tab, panel = document.getElementById(b.getAttribute("aria-controls"));
      b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; panel.hidden = !on;
      if (on && ranks) ranks.setRes(panel.id.replace("panel-", ""));
    });
    place();
  };
  tabs.forEach(function (b, i) {
    b.addEventListener("click", function () { select(b); });
    b.addEventListener("keydown", function (e) {
      var d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      var next = tabs[(i + d + tabs.length) % tabs.length]; select(next); next.focus(); e.preventDefault();
    });
  });
  place(); window.addEventListener("resize", place);
  if (document.fonts) document.fonts.ready.then(place);
}

// Qualitative results: pick a scene and a method; the method's TTO-only render sits next to its render aligned with our
// protocol (PnP + TTO), each over the ground truth (50/50 blend or error map), at native resolution, with each render's own PSNR underneath. Per-image PSNRs come from
// images/<scene dir>/metrics.csv; each scene's make_qual.py bakes images/qual/<key>/ and checks its block below (between
// the "scene:<key>" and "end:<key>" markers) against that CSV. Scored as in Table 1.
(function () {
  var root = document.querySelector("[data-qual]");
  if (!root) return;
  var NOTES = { DepthSplat: "Renders a slightly zoomed centre crop; scored against the full ground truth, as in Table 1." };
  // Each scene: [button label, caption text, [[method name, image prefix in images/qual/<key>/, per-image PSNR], ...]]
  var SCENES = {
    // scene:re10k
    re10k: ["RE10K", "RealEstate10K (SV), scene 01a5cc3805e94c21, frame 13", [
      ["Flash3D", "flash3d", {tto:12.53, ours:20.93}],
      ["Lyra", "lyra", {tto:19.15, ours:20.59}],
      ["SHARP", "sharp", {tto:19.15, ours:21.93}],
      ["AnySplat", "anysplat", {tto:9.89, ours:21.56}],
      ["DepthSplat", "depthsplat", {tto:13.06, ours:17.89}],
      ["Ours", "ours", {tto:17.52, ours:22.66}]
    ]],
    // end:re10k
    // scene:tnt
    tnt: ["T&T", "Tanks and Temples (ViewCrafter split), scene Family_4, frame 4", [
      ["Flash3D", "flash3d", {tto:15.85, ours:22.71}],
      ["Lyra", "lyra", {tto:21.61, ours:21.95}],
      ["SHARP", "sharp", {tto:23.36, ours:23.66}],
      ["AnySplat", "anysplat", {tto:16.53, ours:22.59}],
      ["DepthSplat", "depthsplat", {tto:16.72, ours:17.22}],
      ["Ours", "ours", {tto:22.97, ours:24.47}]
    ]]
    // end:tnt
  };
  var ORDER = ["re10k", "tnt"];
  var scene = "tnt", pick = "Ours";
  var list = root.querySelector("[data-qual-pick]"), sceneList = root.querySelector("[data-qual-scene]");
  var caption = root.querySelector("[data-qual-caption]");
  var sides = { tto: root.querySelector('[data-qual-side="tto"]'), ours: root.querySelector('[data-qual-side="ours"]') };
  function src(key, name) { return "images/qual/" + key + "/" + name + ".jpg"; }

  // Every image is fetched up front, so switching is instant.
  ORDER.forEach(function (key) {
    new Image().src = src(key, "gt");
    SCENES[key][2].forEach(function (it) {
      ["tto", "ours"].forEach(function (k) { ["", "-err"].forEach(function (e) { new Image().src = src(key, it[1] + "-" + k + e); }); });
    });
  });

  // Both sides sit on the ground truth: the render at 50/50 over it (default, opacity slider), or the error map.
  var grid = root.querySelector(".qual-grid"), viewBtns = $all("[data-qual-view] button", root), legends = $all("[data-qual-legend]", root);
  viewBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      var v = b.getAttribute("data-view");
      grid.setAttribute("data-view", v);
      viewBtns.forEach(function (x) { x.setAttribute("aria-pressed", x === b); });
      legends.forEach(function (l) { l.hidden = l.getAttribute("data-qual-legend") !== v; });
      render();
    });
  });
  var opacity = root.querySelector("[data-qual-opacity]"), opacityReset = root.querySelector("[data-qual-opacity-reset]");
  function setOpacity() { grid.style.setProperty("--render-opacity", opacity.value / 100); opacityReset.disabled = Number(opacity.value) === 50; }
  opacity.addEventListener("input", setOpacity);
  opacityReset.addEventListener("click", function () { opacity.value = 50; setOpacity(); opacity.focus(); });
  setOpacity();

  function line(label, cls, v, other) {
    var p = document.createElement("p"); p.className = "qual-num " + cls;
    if (v > other) p.classList.add("win");
    var l = document.createElement("span"); l.className = "l"; l.textContent = label;
    var n = document.createElement("span"); n.className = "n"; n.textContent = v.toFixed(2);
    var u = document.createElement("small"); u.textContent = " dB"; n.appendChild(u);
    p.appendChild(l); p.appendChild(n); return p;
  }
  // A radio group of pill buttons with arrow-key navigation.
  function radios(el, values, labels, current, onPick) {
    el.textContent = "";
    values.forEach(function (v, i) {
      var b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "radio");
      b.textContent = labels[i]; b.setAttribute("aria-checked", v === current); b.tabIndex = v === current ? 0 : -1;
      b.addEventListener("click", function () { onPick(v); });
      b.addEventListener("keydown", function (e) {
        var d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        onPick(values[(i + d + values.length) % values.length]); el.querySelector('[aria-checked="true"]').focus();
      });
      el.appendChild(b);
    });
  }
  function render() {
    var sc = SCENES[scene], items = sc[2];
    var it = items.filter(function (x) { return x[0] === pick; })[0], name = it[0], v = it[2];
    [["tto", "TTO only", "conv", ", test-time optimization only"], ["ours", "Our protocol", "ours", ", aligned with our protocol"]].forEach(function (k) {
      var side = sides[k[0]], cap = side.querySelector("figcaption"), errView = grid.getAttribute("data-view") === "error";
      var gt = side.querySelector(".view-gt"), img = side.querySelector(".view-render"), err = side.querySelector(".view-error");
      gt.src = src(scene, "gt");
      img.src = src(scene, it[1] + "-" + k[0]);
      err.src = src(scene, it[1] + "-" + k[0] + "-err");
      img.alt = errView ? "" : name + " render" + k[3] + ", over the ground truth";
      err.alt = errView ? "Error of the " + name + " render" + k[3] + ", overlaid on the ground truth" : "";
      cap.textContent = "";
      cap.appendChild(line(k[1], k[2], v[k[0]], v[k[0] === "tto" ? "ours" : "tto"]));
      if (k[0] === "ours" && NOTES[name]) { var n = document.createElement("p"); n.className = "qual-ref"; n.textContent = NOTES[name]; cap.appendChild(n); }
    });
    radios(sceneList, ORDER, ORDER.map(function (k) { return SCENES[k][0]; }), scene, function (k) { scene = k; render(); });
    var names = items.map(function (x) { return x[0]; });
    radios(list, names, names, pick, function (m) { pick = m; render(); });
    caption.textContent = name + " on " + sc[1] + ", native resolution: test-time optimization only (left) " +
      "and our protocol, PnP + TTO (right), each blended 50/50 with the ground truth, so a misaligned render shows doubled edges. " +
      "The error map is the per-pixel L1 error against the ground truth, on one scale shared by every method; grey marks pixels " +
      "outside the co-visible region, which our protocol does not score. " +
      "PSNR is this frame's, scored as in Table 1; the higher of the two is in bold.";
  }
  render();
})();

// Theme switch: light | auto | dark. Auto drops data-theme so the CSS follows the device; the choice is remembered per browser.
// It opens on mouse hover or keyboard focus; on touch, the first tap opens it and the second picks a mode.
var themeSwitch = document.querySelector("[data-theme-switch]");
if (themeSwitch) {
  var switchNav = themeSwitch.closest(".localnav"), modes = ["light", "auto", "dark"], lastPointer = "mouse", closeTimer = 0;
  var modeBtns = modes.map(function (m) { return themeSwitch.querySelector('[data-mode="' + m + '"]'); });
  var openSwitch = function (on) { clearTimeout(closeTimer); themeSwitch.classList.toggle("open", on); switchNav.classList.toggle("theme-open", on); };
  var showMode = function (m) {
    modeBtns.forEach(function (b, i) { var on = modes[i] === m; b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1; });
  };
  var setMode = function (m) {
    if (m === "auto") document.documentElement.removeAttribute("data-theme"); else document.documentElement.setAttribute("data-theme", m);
    try { if (m === "auto") localStorage.removeItem("theme"); else localStorage.setItem("theme", m); } catch (e) {}
    showMode(m);
    document.dispatchEvent(new Event("themechange"));
  };
  var currentMode = function () { return document.documentElement.getAttribute("data-theme") || "auto"; };
  showMode(currentMode());

  themeSwitch.addEventListener("pointerdown", function (e) { lastPointer = e.pointerType; });
  themeSwitch.addEventListener("pointerenter", function (e) { if (e.pointerType === "mouse") openSwitch(true); });
  themeSwitch.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") openSwitch(false); });
  themeSwitch.addEventListener("focusin", function (e) { if (e.target.matches(":focus-visible")) openSwitch(true); });
  themeSwitch.addEventListener("focusout", function (e) { if (!themeSwitch.contains(e.relatedTarget)) openSwitch(false); });
  document.addEventListener("pointerdown", function (e) { if (!themeSwitch.contains(e.target)) openSwitch(false); });
  themeSwitch.addEventListener("click", function (e) {
    var b = e.target.closest("[data-mode]");
    if (!b) return;
    if (!themeSwitch.classList.contains("open")) { openSwitch(true); return; }
    setMode(b.getAttribute("data-mode"));
    if (e.detail && lastPointer !== "mouse") closeTimer = setTimeout(function () { openSwitch(false); }, 450);
  });
  themeSwitch.addEventListener("keydown", function (e) {
    if (e.key === "Escape") { openSwitch(false); return; }
    var d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!d) return;
    var i = (modes.indexOf(currentMode()) + d + modes.length) % modes.length;
    setMode(modes[i]); openSwitch(true); modeBtns[i].focus(); e.preventDefault();
  });
}

// Local nav: border once past the hero, current section highlighted
var nav = document.querySelector(".localnav"), hero = document.querySelector(".hero");
var navLinks = $all(".localnav ul a");
var sections = navLinks.map(function (a) { return document.querySelector(a.getAttribute("href")); });

// Sections menu: fold the links into the three-line button whenever they do not fit on one row.
var navInner = nav.querySelector(".localnav-inner"), menuBtn = nav.querySelector(".menu-toggle"), menuList = nav.querySelector("ul");
function setMenu(open) { nav.classList.toggle("menu-open", open); menuBtn.setAttribute("aria-expanded", open); }
function fitNav() {
  nav.classList.remove("collapsed");
  var collapse = navInner.scrollWidth > navInner.clientWidth;
  nav.classList.toggle("collapsed", collapse);
  if (!collapse) setMenu(false);
}
fitNav();
window.addEventListener("resize", fitNav);
if (document.fonts) document.fonts.ready.then(fitNav);
menuBtn.addEventListener("click", function () { setMenu(!nav.classList.contains("menu-open")); });
menuList.addEventListener("click", function (e) { if (e.target.closest("a")) setMenu(false); });
document.addEventListener("pointerdown", function (e) { if (!nav.contains(e.target)) setMenu(false); });
nav.addEventListener("keydown", function (e) {
  if (e.key === "Escape" && nav.classList.contains("menu-open")) { setMenu(false); menuBtn.focus(); }
});

var ticking = false;
function update() {
  ticking = false;
  var vh = window.innerHeight;
  nav.classList.toggle("stuck", window.scrollY > hero.offsetHeight - 60);
  var current = -1;
  sections.forEach(function (s, i) { if (s && s.getBoundingClientRect().top < vh * 0.4) current = i; });
  navLinks.forEach(function (a, i) { a.setAttribute("aria-current", i === current); });
}
window.addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
window.addEventListener("resize", update);
update();
