// ---- model figure: begin ----
// The interactive model figure. The schematic is drawn from a state (one option per choice); the
// chips under it change the state; the buttons above it load a method. MODEL.mount puts one such
// figure on the page: the design-space figure (published methods, every choice open) and the
// figure of our own experiments (our arms, choices shown but fixed).
// Source: figures/model_figure.js, pasted into the page between the two marker comments.
const MODEL = (() => {
  // The design space. A and B are about the backbone; 1 says what the model predicts about the world,
  // and 2 to 4 say how: what tokens stand for it, which tower holds them, and what happens to them
  // at inference. "Regression or denoising" follows from 2 (noisy tokens are denoised, everything
  // else is regressed) and "does the action read it" from 4 (it reads what is kept).
  const SHARED = "shared attention", CROSS_ALL = "cross-attention, every layer", CROSS_ONE = "cross-attention, one layer";
  const NO_TOKENS = "no tokens (a head)", QUERY = "query", NOISY = "noisy";
  const BACKBONE = "backbone", EXPERT = "own expert";
  const DROPPED = "dropped", ONE_PASS = "read after one pass", ITERATED = "read, iterated";
  const ANY_READ = [SHARED, CROSS_ALL, CROSS_ONE];
  const CHOICES = [
    { key: "backbone", mark: "A", name: "Backbone", options: ["VLM", "video model"] },
    { key: "weights", mark: "", name: "Backbone weights", options: ["trained", "frozen"] },
    { key: "reads", mark: "B", name: "Action reads the backbone", options: ANY_READ },
    { key: "rep", mark: "1", name: "World representation", options: ["none", "pixels", "2D semantics", "3D geometry", "dynamics"] },
    { key: "tokens", mark: "2", name: "World tokens", options: [NO_TOKENS, QUERY, NOISY] },
    { key: "host", mark: "3", name: "Held by", options: [BACKBONE, EXPERT] },
    { key: "infer", mark: "4", name: "At inference", options: [DROPPED, ONE_PASS, ITERATED] },
  ];
  const A = (id) => `https://arxiv.org/abs/${id}`;
  // A method fixes some choices to one value and leaves others open (an array of allowed values).
  const PRESETS = [
    { key: "pi", tab: "π0-style VLA",
      state: { backbone: "VLM", weights: ["trained", "frozen"], reads: [SHARED, CROSS_ALL], rep: "none" },
      links: [["π0", A("2410.24164")], ["StarVLA", A("2604.05014")], ["StarVLA code", "https://github.com/starVLA/starVLA"]],
      note: "Shared attention, as in π0: specs <code>vla_qwen3vl</code> (frozen VLM) and <code>action_only_qwen3vl</code> (trained), trained and evaluated. StarVLA's π readout cross-attends from block i to VLM layer i instead; that needs several context layers and is planned." },
    { key: "groot", tab: "GR00T-style VLA",
      state: { backbone: "VLM", weights: ["frozen", "trained"], reads: CROSS_ONE, rep: "none" },
      links: [["GR00T N1", A("2503.14734")], ["GR00T N1.5", "https://research.nvidia.com/labs/gear/gr00t-n1_5/"], ["StarVLA", A("2604.05014")]],
      note: "Spec <code>vla_layer_qwen3vl</code>. Trained and evaluated with a frozen VLM." },
    { key: "jam", tab: "JAM, WM-Align",
      state: { backbone: ["video model", "VLM"], weights: "trained", reads: ANY_READ, rep: ["2D semantics", "pixels", "3D geometry", "dynamics"],
               tokens: NO_TOKENS, infer: DROPPED },
      links: [["JAM", A("2610.37219")], ["JAM code", "https://github.com/y0urOy/JAM"], ["WM-Align: What Matters for World Modeling in VLAs?", A("2610.19825")]],
      note: "Specs <code>jam_*</code> and <code>signal_*</code>. Trained and evaluated with our recipe; JAM's own recipe is being added." },
    { key: "query", tab: "FoMoVLA, DIAL, WM-Query",
      state: { backbone: "VLM", weights: "trained", reads: [CROSS_ONE, CROSS_ALL, SHARED], rep: ["dynamics", "2D semantics"],
               tokens: QUERY, host: BACKBONE, infer: ONE_PASS },
      links: [["FoMoVLA", A("2607.14739")], ["FoMoVLA code", "https://github.com/may210297/FoMoVLA"], ["DIAL", A("2603.29844")], ["WM-Query: What Matters for World Modeling in VLAs?", A("2610.19825")]],
      note: "Planned: needs query tokens. FoMoVLA predicts motion (dynamics: 2D tracks of a grid of points, from CoTracker) and a foresight feature (2D semantics: an EMA copy of the VLM's own vision tower, 8 steps ahead); DIAL and WM-Query predict 2D semantics. FoMoVLA is built on StarVLA-GR00T, so its action expert reads the last VLM layer." },
    { key: "fastwam", tab: "Fast-WAM",
      state: { backbone: "video model", weights: "trained", reads: SHARED, rep: "pixels", tokens: NOISY, host: BACKBONE, infer: DROPPED },
      links: [["Fast-WAM", A("2603.16666")]],
      note: "Spec <code>fastwam_wan22</code>. Trained and evaluated: LIBERO 96.9, LIBERO-Plus 71.1, against 96.7 and 71.7 published in EasyWAM." },
    { key: "wam", tab: "Joint WAM",
      state: { backbone: "video model", weights: "trained", reads: SHARED, rep: "pixels", tokens: NOISY, host: BACKBONE, infer: ITERATED },
      links: [["EasyWAM (MoT-Joint, MoT-IDM)", "https://github.com/OpenMOSS/EasyWAM"], ["Fast-WAM, joint variant", A("2603.16666")]],
      note: "Specs <code>mot_joint_wan22</code> and <code>mot_idm_wan22</code>. Written, not trained." },
    { key: "simplewam", tab: "Simple-WAM, iWAM",
      state: { backbone: "video model", weights: "trained", reads: SHARED, rep: "pixels", tokens: NOISY, host: BACKBONE, infer: ONE_PASS },
      links: [["Simple-WAM", A("2609.34981")], ["iWAM", A("2611.33141")]],
      note: "Planned: needs one inference plan that keeps the world stream at pure noise for a single pass." },
    { key: "mot", tab: "WM-MoT, WM-Ext",
      state: { backbone: "VLM", weights: "trained", reads: [CROSS_ALL, SHARED, CROSS_ONE], rep: "2D semantics", tokens: QUERY, host: EXPERT, infer: ONE_PASS },
      links: [["What Matters for World Modeling in VLAs?", A("2610.19825")]],
      note: "WM-MoT: a 28-layer expert of width 512, trained from scratch, in parallel with the VLM; each layer cross-attends to the VLM tokens and the action expert reads its tokens at every layer. WM-Ext wires the expert after the VLM instead: 12 layers, and the action expert reads only its final prediction. In both, the tokens start from the current frame's encoder features, not from learned queries; drawn here as query tokens. Planned: needs a third tower." },
  ];
  const first = (v) => (Array.isArray(v) ? v[0] : v);
  const stateOf = (preset) => normalize(Object.fromEntries(Object.entries(preset.state).map(([k, v]) => [k, first(v)])));

  // Options that make sense given the other choices.
  function allowed(s) {
    const out = {};
    for (const c of CHOICES) out[c.key] = c.options.slice();
    if (s.rep === "none" || s.rep === undefined) return out;       // picking any world option turns the world stream on
    if (s.tokens === NO_TOKENS) { out.infer = [DROPPED]; return out; }   // a head leaves nothing to keep; picking a tower gives it tokens
    // Noisy tokens need a tower that can denoise: a video backbone, or an expert of their own. A VLM has no pretrained denoising.
    if (s.tokens === NOISY) out.host = out.host.filter((h) => h === EXPERT || (h === BACKBONE && s.backbone === "video model"));
    if (s.tokens === QUERY) out.infer = [DROPPED, ONE_PASS];            // nothing to iterate
    return out;
  }
  function normalize(s) {
    s = { backbone: "VLM", weights: "trained", reads: SHARED, rep: "none", ...s };
    if (s.rep === "none") { delete s.tokens; delete s.host; delete s.infer; return s; }
    s = { tokens: NO_TOKENS, infer: DROPPED, ...s };
    if (s.tokens === NO_TOKENS) { delete s.host; s.infer = DROPPED; return s; }
    s = { host: BACKBONE, ...s };
    for (let pass = 0; pass < 3; pass++) {
      const ok = allowed(s);
      if (!ok.host.includes(s.host)) s.host = EXPERT;          // noisy tokens move to an expert of their own
      if (!ok.infer.includes(s.infer)) s.infer = (s.infer !== DROPPED && ok.infer.find((o) => o !== DROPPED)) || ok.infer[0];   // stay "read" if possible
    }
    return s;
  }
  const matches = (s, presets = PRESETS) => presets.filter((p) => CHOICES.every(({ key }) => {
    const want = p.state[key];
    return want === undefined ? s[key] === undefined : (Array.isArray(want) ? want.includes(s[key]) : want === s[key]);
  }));
  function needs(s) {
    const out = [];
    if (s.reads === CROSS_ALL) out.push("cross-attention to several layers");
    if (s.host === EXPERT) out.push("a third tower");
    if (s.host === EXPERT && s.tokens === NOISY) out.push("a pretrained video model as that tower");
    if (s.tokens === QUERY) out.push("query tokens");
    if (s.tokens === NOISY && s.infer === ONE_PASS) out.push("an inference plan that keeps the stream at pure noise for one pass");
    return out;
  }

  // ---------------------------------------------------------------- drawing
  const W = 1000, BX = 84, BW = 280, WX = 404, WW = 212, AX = 656, AW = 280;
  const LOSS_Y = 14, LOSS_H = 150, LOSS_B = LOSS_Y + LOSS_H, TOWER_Y = LOSS_B + 64;
  const BAND_Y0 = TOWER_Y + 56, BAND_H = 28, BAND_GAP = 10, N = 4;
  const TOWER_H = 56 + N * BAND_H + (N - 1) * BAND_GAP + 26, TOWER_B = TOWER_Y + TOWER_H;
  const TOKEN_Y = TOWER_B + 30, H = TOKEN_Y + 106;
  const OBS = BX + 82, WB = BX + 200, WE = WX + WW / 2, ST = AX + 78, AC = AX + 198, PX = BX + 474;
  const BLUE = "#3b7fd9", ORANGE = "#e07a26", GREEN = "#2e9d6a", PURPLE = "#8a6fd0", GREY = "#8a93a6";
  const MODULE = {
    all: ["frozen target model", "pixels · 2D semantics · 3D geometry · dynamics"],
    pixels: ["frozen VAE", "pixels: image or video latents"],
    "2D semantics": ["frozen vision encoder", "2D semantics: DINO, SigLIP"],
    "3D geometry": ["frozen geometry model", "3D geometry: depth, VGGT"],
    dynamics: ["frozen motion model", "dynamics: optical flow, point tracks, V-JEPA"],
  };
  const g = (v) => String(Math.round(v * 100) / 100);
  const width = (s, size, bold) => s.length * size * (bold ? 0.52 : 0.46);

  // state: a normalised state, or null for the whole design space.
  function draw(state, theme = {}) {
    const surface = theme.surface || "var(--surface)", accent = theme.accent || "var(--accent)";
    const onAccent = theme.onAccent || "var(--bg)", mono = theme.mono || "var(--font-mono)";
    const pre = theme.prefix || "mf";       // ids of markers and patterns: one prefix per figure on the page
    const everything = state === null;
    const s = state || {};
    const noWorld = !everything && s.rep === "none";
    const where = everything ? "all" : noWorld ? null : s.tokens === NO_TOKENS ? "head" : { [BACKBONE]: "backbone", [EXPERT]: "expert" }[s.host];
    const kind = everything ? "clean" : s.tokens === NOISY ? "noisy" : "query";
    const every = everything || s.reads !== CROSS_ONE;
    const actionReads = everything || (s.infer !== undefined && s.infer !== DROPPED);
    const dashAll = everything ? "5 4" : null;
    // Layout. Without a world expert the backbone is as wide as the world-loss box above it; with one it
    // keeps the narrow form. Its streams are spread evenly across it: one in the middle, two at the thirds.
    const wide = where !== "expert";
    const bw = wide ? WX + WW - BX : BW;
    const twoLanes = where === "all" || where === "backbone";
    const obs = BX + bw / (twoLanes ? 3 : 2), wb = BX + (2 * bw) / 3;
    const out = [];
    const add = (x) => out.push(x);
    const text = (x, y, str, o = {}) => {
      let attrs = `x="${g(x)}" y="${g(y)}" font-size="${o.size || 12}" text-anchor="${o.anchor || "start"}"`;
      if (o.weight) attrs += ` font-weight="${o.weight}"`;
      if (o.muted) attrs += ' fill-opacity="0.66"';
      if (o.mono) attrs += ` style="font-family:${mono}"`;
      add(`<text ${attrs}>${str}</text>`);
    };
    const tokens = (cx, y, hue, o = {}) => {
      const n = o.n || 3, size = o.size || 13, gap = o.gap || 4, k = o.kind || "clean";
      const x0 = cx - (n * size + (n - 1) * gap) / 2;
      for (let i = 0; i < n; i++) {
        const x = x0 + i * (size + gap);
        const inset = `x="${g(x + 0.6)}" y="${g(y + 0.6)}" width="${g(size - 1.2)}" height="${g(size - 1.2)}" rx="3"`;
        if (k === "clean") add(`<rect x="${g(x)}" y="${g(y)}" width="${size}" height="${size}" rx="3" fill="${hue}"/>`);
        else if (k === "noisy") add(`<rect ${inset} fill="url(#${pre}-hatch${hue.slice(1)})" stroke="${hue}" stroke-width="1.2"/>`);
        else if (k === "query") {
          add(`<rect ${inset} style="fill:${surface}" stroke="${hue}" stroke-width="1.4"/>`);
          add(`<circle cx="${g(x + size / 2)}" cy="${g(y + size / 2)}" r="${g(size * 0.17)}" fill="${hue}"/>`);
        } else add(`<rect ${inset} fill="${hue}" fill-opacity="0.22" stroke="${hue}" stroke-width="1.2"/>`);
      }
    };
    const badge = (cx, cy, label) => {
      add(`<circle cx="${g(cx)}" cy="${g(cy)}" r="8.5" style="fill:${accent}"/>`);
      add(`<text x="${g(cx)}" y="${g(cy + 3.8)}" font-size="10.5" font-weight="700" text-anchor="middle" style="fill:${onAccent}">${label}</text>`);
    };
    const arrow = (x1, y1, x2, y2, hue, o = {}) => {
      let extra = o.dash ? ` stroke-dasharray="${o.dash}"` : "";
      if (o.both) extra += ` marker-start="url(#${pre}-as${hue.slice(1)})"`;
      add(`<line x1="${g(x1)}" y1="${g(y1)}" x2="${g(x2)}" y2="${g(y2)}" stroke="${hue}" stroke-width="${o.width || 1.6}"${extra} marker-end="url(#${pre}-ah${hue.slice(1)})"/>`);
    };
    const elbow = (x1, y1, yMid, x2, y2, hue, dash) => {
      add(`<path d="M${g(x1)},${g(y1)} V${g(yMid)} H${g(x2)}" fill="none" stroke="${hue}" stroke-width="1.7"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`);
      arrow(x2, yMid, x2, y2, hue, { width: 1.7, dash });
    };
    const rowTag = (y, name) => text(10, y, name, { size: 14, weight: 700 });
    const tower = (x, w, hue, title, sub, lanes, o = {}) => {
      const height = o.height || TOWER_H, bands = o.bands || N;
      if (o.opaque) add(`<rect x="${x}" y="${TOWER_Y}" width="${w}" height="${g(height)}" rx="14" style="fill:${surface}"/>`);
      add(`<rect x="${x}" y="${TOWER_Y}" width="${w}" height="${g(height)}" rx="14" fill="${hue}" fill-opacity="0.07" stroke="${hue}" stroke-opacity="0.55" stroke-width="1.4"${o.dashed ? ' stroke-dasharray="6 4"' : ""}/>`);
      for (const [cx, laneHue] of lanes) add(`<rect x="${g(cx - 40)}" y="${BAND_Y0 - 7}" width="80" height="${g(TOWER_Y + height - BAND_Y0 + 7)}" fill="${laneHue}" fill-opacity="0.13"/>`);
      for (let i = 0; i < bands; i++) {
        const y = BAND_Y0 + i * (BAND_H + BAND_GAP);
        add(`<rect x="${x + 14}" y="${y}" width="${w - 28}" height="${BAND_H}" rx="8" style="fill:${surface}" stroke="${hue}" stroke-opacity="0.45" stroke-width="1.2"/>`);
        for (const [cx, laneHue, n, k] of lanes) tokens(cx, y + (BAND_H - 13) / 2, laneHue, { n, kind: k });
      }
      text(x + 16, TOWER_Y + 25, title, { size: 15, weight: 700 });
      text(x + 16, TOWER_Y + 42, sub, { size: 10.5, muted: true });
    };

    add(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="The model built from the choices below">`);
    add("<defs>");
    for (const hue of [BLUE, ORANGE, GREEN, PURPLE, GREY]) {
      add(`<marker id="${pre}-ah${hue.slice(1)}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0,0.6 L10,5 L0,9.4 z" fill="${hue}"/></marker>`);
      add(`<marker id="${pre}-as${hue.slice(1)}" viewBox="0 0 10 10" refX="1.4" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M10,0.6 L0,5 L10,9.4 z" fill="${hue}"/></marker>`);
      add(`<pattern id="${pre}-hatch${hue.slice(1)}" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="1.7" height="4" fill="${hue}"/></pattern>`);
    }
    add("</defs>");
    add('<g fill="currentColor">');

    // ---- losses
    const y0 = LOSS_Y, wlRight = WX + WW, yTok = y0 + 80;
    const op = noWorld ? [0.03, 0.25] : [0.09, 0.55];
    add(`<rect x="${BX}" y="${y0}" width="${wlRight - BX}" height="${LOSS_H}" rx="12" fill="${ORANGE}" fill-opacity="${op[0]}" stroke="${ORANGE}" stroke-opacity="${op[1]}" stroke-width="1.3"${noWorld || everything ? ' stroke-dasharray="6 4"' : ""}/>`);
    add(`<rect x="${AX}" y="${y0}" width="${AW}" height="${LOSS_H}" rx="12" fill="${GREEN}" fill-opacity="0.09" stroke="${GREEN}" stroke-opacity="0.55" stroke-width="1.3"/>`);
    text(BX + 16, y0 + 25, "World loss", { size: 15, weight: 700, muted: noWorld });
    text(wlRight - 14, y0 + 24, noWorld ? "none" : everything ? "optional" : "", { size: 11, anchor: "end", muted: true });
    text(AX + 16, y0 + 25, "Action loss", { size: 15, weight: 700 });
    text(AX + AW - 14, y0 + 24, "in every model", { size: 11, anchor: "end", muted: true });
    if (!noWorld) {
      const module = s.module || MODULE[everything ? "all" : s.rep];    // s.module, s.frames: what one of our runs uses
      const frames = s.frames || "future frames";
      for (let i = 0; i < (s.frames === "current frame" ? 1 : 3); i++) add(`<rect x="${BX + 22 + i * 19}" y="${y0 + 38}" width="16" height="12" rx="2" fill="${ORANGE}" fill-opacity="0.2" stroke="${ORANGE}" stroke-width="1.1"/>`);
      text(BX + (s.frames === "current frame" ? 46 : 84), y0 + 48.5, frames, { size: 11 });
      arrow(BX + 46, y0 + 53, BX + 46, y0 + 62, ORANGE, { width: 1.3 });
      add(`<rect x="${BX + 20}" y="${y0 + 64}" width="262" height="44" rx="8" style="fill:${surface}" stroke="${ORANGE}" stroke-opacity="0.6" stroke-width="1.2"/>`);
      text(BX + 151, y0 + 82, module[0], { size: 11, anchor: "middle", weight: 700 });
      text(BX + 151, y0 + 98, module[1], { size: 10.5, anchor: "middle", muted: true });
      badge(BX + 269, y0 + 77, "1");
      const tx = BX + 334;
      arrow(BX + 285, yTok + 6.5, tx - 28, yTok + 6.5, ORANGE, { width: 1.3 });
      tokens(tx, yTok, ORANGE);
      text(tx, yTok + 28, "target", { size: 10.5, anchor: "middle", muted: true });
      arrow(tx + 30, yTok + 6.5, PX - 30, yTok + 6.5, GREY, { width: 1.3, both: true });
      text((tx + PX) / 2, yTok - 2, "align", { size: 11, anchor: "middle", weight: 700 });
      text((tx + PX) / 2, yTok + 24, everything ? "regress or denoise" : s.tokens === NOISY ? "denoising" : "regression", { size: 10, anchor: "middle", muted: true });
      badge((tx + PX) / 2 + 26, yTok - 6, "2");
      tokens(PX, yTok, ORANGE, { kind: "predicted" });
      text(PX, yTok - 7, "predicted", { size: 10.5, anchor: "middle", muted: true });
    }
    const ta = AX + 66;
    tokens(AX + 30, y0 + 37, GREEN, { size: 12, gap: 3 });
    text(AX + 56, y0 + 48, "action chunk", { size: 11 });
    arrow(ta, y0 + 56, ta, yTok - 4, GREEN, { width: 1.3 });
    tokens(ta, yTok, GREEN);
    text(ta, yTok + 28, "target", { size: 10.5, anchor: "middle", muted: true });
    arrow(ta + 30, yTok + 6.5, AC - 30, yTok + 6.5, GREY, { width: 1.3, both: true });
    text((ta + AC) / 2, yTok - 2, "align", { size: 11, anchor: "middle", weight: 700 });
    text((ta + AC) / 2, yTok + 24, "denoising", { size: 10, anchor: "middle", muted: true });
    tokens(AC, yTok, GREEN, { kind: "predicted" });
    text(AC, yTok - 7, "predicted", { size: 10.5, anchor: "middle", muted: true });
    add(`<circle cx="${g((wlRight + AX) / 2)}" cy="${g(y0 + LOSS_H / 2)}" r="11" style="fill:${surface}" stroke="currentColor" stroke-opacity="0.55" stroke-width="1.3"/>`);
    text((wlRight + AX) / 2, y0 + LOSS_H / 2 + 5, "+", { size: 16, anchor: "middle", weight: 600 });

    // ---- towers
    const yc = Array.from({ length: N }, (_, i) => BAND_Y0 + i * (BAND_H + BAND_GAP) + BAND_H / 2);
    const inBackbone = where === "all" || where === "backbone";
    const lanes = [[obs, BLUE, 3, "clean"]];
    if (inBackbone) lanes.push([wb, ORANGE, 3, kind]);
    const backboneName = everything ? "VLM or video model" : `${s.backbone === "VLM" ? "VLM (Qwen3-VL)" : "video model (Wan2.2)"}, ${s.weights}`;
    tower(BX, bw, BLUE, "Backbone", backboneName, lanes);
    badge(BX + bw - 18, TOWER_Y + 20, "A");
    tower(AX, AW, GREEN, "Action expert", "flow-matching DiT", [[ST, PURPLE, 1, "clean"], [AC, GREEN, 3, "noisy"]]);
    yc.forEach((y, i) => {
      if (i === 0 || i === N - 1) add(`<text x="${BX + 20}" y="${g(y + 3.3)}" font-size="9.5" fill-opacity="0.66">${i === 0 ? "layer N" : "layer 1"}</text>`);
      if (inBackbone) arrow(obs + 30, y, wb - 30, y, BLUE, { width: 1.2 });
      arrow(ST + 14, y, AC - 30, y, GREY, { width: 1.2, both: true });
    });
    if (everything) add(`<rect x="${wb - 44}" y="${BAND_Y0 - 6}" width="88" height="${TOWER_B - BAND_Y0}" rx="9" fill="none" stroke="${ORANGE}" stroke-width="1.5" stroke-dasharray="6 4"/>`);
    if (inBackbone) badge(wb - 52, BAND_Y0 - 19, "3");

    // the action expert reads the backbone; drawn before the middle tower, so it passes behind it
    const x1 = BX + bw + 4, x2 = AX - 4;
    const worldToo = inBackbone && actionReads;
    if (wide && !every) {
      // one layer, in the narrow gap: a short stub out of that layer, a rail down the gap, an arrow into every block
      const rail = (x, dy, hue, dash) => {
        add(`<path d="M${x1},${g(yc[1] + dy)} H${x} M${x},${g(yc[0] + dy)} V${g(yc[N - 1] + dy)}" fill="none" stroke="${hue}" stroke-width="1.5"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`);
        for (const y of yc) arrow(x, y + dy, x2, y + dy, hue, { width: 1.5, dash });
      };
      rail(x1 + 8, worldToo ? -5 : 0, BLUE);
      if (worldToo) rail(x1 + 15, 5, ORANGE, dashAll);
    } else {
      for (const y of yc) arrow(x1, every ? y - 6 : yc[1], x2, y - 6, BLUE, { width: every ? 1.7 : 1.5 });
      if (worldToo) for (const y of yc) {
        if (every) arrow(x1, y + 6, x2, y + 6, ORANGE, { width: 1.5, dash: dashAll });
        else arrow(x1, yc[1] + 7, x2, y + 3, ORANGE, { width: 1.3 });
      }
    }
    // the world expert, in the middle. Drawn only when chosen:
    // the view of the whole design space shows the common form, without them.
    if (where === "expert") {
      tower(WX, WW, ORANGE, "World expert", "its own weights", [[WE, ORANGE, 3, kind]], { opaque: true });
      for (const y of yc) {
        arrow(x1, y + 6, WX - 4, y + 6, BLUE, { width: 1.4 });
        if (actionReads) arrow(WX + WW + 4, y + 6, x2, y + 6, ORANGE, { width: 1.5 });
      }
      badge(WX + WW - 18, TOWER_Y + 20, "3");
    }
    // which arrow is which, with the marks of the two choices they show
    const worldRead = actionReads && where !== null && where !== "head";
    const mode = everything ? "shared or cross-attention" : s.reads.replace("cross-attention", "cross-attn");
    const key = [[`action reads backbone: ${mode}`, BLUE, "B"]];
    if (worldRead) key.push([everything ? "action reads world stream" : `action reads world stream: ${s.infer === ITERATED ? "iterated" : "one pass"}`, ORANGE, "4"]);
    // one row under the streams, centred
    const span = (label) => 48 + width(label, 10.5);
    let xKey = (BX + AX + AW) / 2 - (key.reduce((sum, [label]) => sum + span(label), 0) + 30 * (key.length - 1)) / 2;
    const yKey = TOKEN_Y + 66;
    for (const [label, hue, mark] of key) {
      badge(xKey + 8.5, yKey, mark);
      add(`<line x1="${g(xKey + 23)}" y1="${yKey}" x2="${g(xKey + 41)}" y2="${yKey}" stroke="${hue}" stroke-width="1.7"/>`);
      text(xKey + 48, yKey + 3.8, label, { size: 10.5 });
      xKey += span(label) + 30;
    }

    // ---- what each loss reads
    const yBar = TOWER_Y - 14, yIn = yTok + 17;
    if (where === "head" && s.head) {
      // One of our own arms: the head itself, between the last backbone layer and the predicted tokens.
      // s.head = { lines: [name, what it is made of], reads: which tokens it reads }
      const hw = 300, hh = 40, hx = obs - hw / 2, hy = LOSS_B + 12, ym = hy + hh / 2;
      arrow(obs, BAND_Y0 - 1, obs, hy + hh + 3, BLUE, { width: 1.7 });           // out of the top layer's tokens
      text(obs + 9, TOWER_Y + 34, s.head.reads, { size: 10.5 });
      add(`<rect x="${g(hx)}" y="${hy}" width="${hw}" height="${hh}" rx="9" style="fill:${surface}" stroke="${BLUE}" stroke-width="1.4"/>`);
      tokens(hx + 34, ym - 6.5, BLUE, { kind: "query" });
      text(hx + 66, ym - 3, s.head.lines[0], { size: 11.5, weight: 700 });
      text(hx + 66, ym + 12, s.head.lines[1], { size: 10.5, muted: true });
      add(`<path d="M${g(hx + hw)},${ym} H${PX}" fill="none" stroke="${BLUE}" stroke-width="1.7"/>`);
      arrow(PX, ym, PX, yIn, BLUE, { width: 1.7 });
    } else if (where === "all" || where === "head") {
      elbow(obs, TOWER_Y - 2, yBar, everything ? PX - 6 : PX, yIn, BLUE);
      text(obs + 8, yBar - 5, "a head on current-frame tokens", { size: 10, muted: true });
    }
    if (inBackbone) elbow(wb, TOWER_Y - 2, yBar + (everything ? 7 : 0), everything ? PX + 6 : PX, yIn, ORANGE, dashAll);
    if (where === "expert") elbow(WE, TOWER_Y - 2, yBar, PX, yIn, ORANGE);
    elbow(AC, TOWER_Y - 2, yBar, AC, yIn, GREEN);

    // ---- streams
    const stream = (cx, hue, name, desc, o = {}) => {
      arrow(cx, TOKEN_Y - 5, cx, TOWER_B + 4, hue, { width: 1.7, dash: o.dash });
      tokens(cx, TOKEN_Y, hue, { n: o.n || 3, size: 15, kind: o.kind });
      text(cx, TOKEN_Y + 31, name, { size: 12, anchor: "middle", weight: 600, mono: true });
      text(cx, TOKEN_Y + 46, desc, { size: 10.5, anchor: "middle", muted: true });
    };
    const worldDesc = kind === "noisy" ? "noised target" : "placeholder tokens";
    stream(BX + 30, GREY, "text", "", { n: 2 });
    stream(obs, BLUE, "obs", "current frame");
    if (everything) stream(wb, ORANGE, "future", "world stream, optional", { dash: "5 4" });
    else if (where === "backbone") stream(wb, ORANGE, "future", worldDesc, { kind });
    else if (where === "expert") stream(WE, ORANGE, "future", worldDesc, { kind });
    stream(ST, PURPLE, "state", "robot state", { n: 1 });
    stream(AC, GREEN, "action", "noised action chunk", { kind: "noisy" });
    rowTag(LOSS_Y + 25, "Losses");
    rowTag(TOWER_Y + 25, "Towers");
    rowTag(TOKEN_Y + 13, "Streams");
    // token legend
    const items = [["clean", "clean"], ["noisy", "noisy"], ["query", "query (placeholder)"], ["predicted", "predicted"]];
    let x = (BX + AX + AW) / 2 - items.reduce((sum, [, label]) => sum + 40 + width(label, 10.5), 0) / 2;
    for (const [glyph, label] of items) {
      tokens(x + 7, H - 20.5, GREY, { n: 1, kind: glyph });
      text(x + 20, H - 10, label, { size: 10.5, muted: true });
      x += 40 + width(label, 10.5);
    }
    add("</g></svg>");
    return out.join("\n");
  }

  // ---------------------------------------------------------------- page
  // Puts one figure on the page. cfg: the ids of its four elements (tabs, info, svg, choices), and
  //   presets   the methods behind the buttons (default: the published methods)
  //   overview  add a "Design space" button and start with the view that draws every option
  //   locked    show the choices without letting them change, except the keys a preset lists in
  //             `free` (for example the backbone of an arm that was trained on both). A preset's
  //             `extra`, or what it returns for the state, is added to what is drawn: module, frames, head
  //   describe  (preset, state) => the text under the buttons, for a locked figure
  //   prefix    prefix of the ids inside the SVG; two figures on one page need different ones
  function mount(cfg) {
    const presets = cfg.presets || PRESETS;
    const el = (key) => document.getElementById(cfg[key]);
    let current = cfg.overview ? null : presets[0];      // the preset on show (locked figures)
    let state = current ? stateOf(current) : null;       // null: the whole design space
    const link = ([label, url]) => `<a href="${url}" target="_blank" rel="noopener">${label}</a>`;
    function info(hits) {
      if (cfg.locked) return cfg.describe(current, state);
      if (state === null) return "The common form, with the optional world stream dashed. A world expert is drawn when it is chosen below. Pick a method above, or pick options below to build a model.";
      if (hits.length) return hits.map((p) => `<b>${p.tab}.</b> Papers: ${p.links.map(link).join(" · ")}. ${p.note}`).join("<br>");
      const missing = needs(state);
      return "No method in our list uses this combination. " +
        (missing.length ? `To build it, OpenXAM needs ${missing.join(", and ")}.` : "It can be written as a spec today.");
    }
    function chip(c, o, ok) {
      const on = state !== null && state[c.key] === o;
      if (cfg.locked) {
        const open = (current.free || []).includes(c.key) && [].concat(current.state[c.key]).includes(o);
        if (!open) return `<span class="chip ${on ? "on" : "off"}">${o}</span>`;
      }
      const off = !cfg.locked && ok !== null && !ok[c.key].includes(o);
      return `<button type="button" class="chip" data-choice="${c.key}" data-option="${o}" aria-pressed="${on}"${off ? " disabled" : ""}>${o}</button>`;
    }
    function render() {
      const hits = cfg.locked ? [current] : state ? matches(state, presets) : [];
      const ok = state ? allowed(state) : null;
      const extra = cfg.locked ? (typeof current.extra === "function" ? current.extra(state) : current.extra) : null;
      el("svg").innerHTML = draw(cfg.locked ? { ...state, ...extra } : state, { prefix: cfg.prefix });
      el("tabs").innerHTML =
        (cfg.overview ? `<button type="button" data-preset="" aria-pressed="${state === null}">Design space</button>` : "") +
        presets.map((p) => `<button type="button" data-preset="${p.key}" aria-pressed="${hits.includes(p)}">${p.tab}</button>`).join("");
      el("choices").innerHTML = CHOICES.map((c) => `<div class="row">
      <span class="mark${c.mark ? "" : " empty"}">${c.mark}</span><span class="name">${c.name}</span>
      <span class="opts">${c.options.map((o) => chip(c, o, ok)).join("")}</span></div>`).join("");
      el("info").innerHTML = info(hits);
    }
    function click(event) {
      const target = event.target.closest ? event.target.closest("button") : null;
      if (!target) return;
      if (target.dataset.preset !== undefined) {
        const preset = presets.find((p) => p.key === target.dataset.preset);
        if (!preset && !cfg.overview) return;
        current = preset || null;
        state = preset ? stateOf(preset) : null;
      } else if (target.dataset.choice) {
        if (cfg.locked && !(current.free || []).includes(target.dataset.choice)) return;
        const next = { ...(state || {}), [target.dataset.choice]: target.dataset.option };
        const worldChoice = ["tokens", "host", "infer"].includes(target.dataset.choice);
        if (worldChoice && (next.rep === undefined || next.rep === "none")) next.rep = "2D semantics";
        // A tower can only hold tokens, and only kept tokens can be read: picking either gives the stream tokens.
        const needsTokens = target.dataset.choice === "host" || (target.dataset.choice === "infer" && target.dataset.option !== DROPPED);
        if (needsTokens && (next.tokens === undefined || next.tokens === NO_TOKENS)) next.tokens = QUERY;
        state = normalize(next);
      } else return;
      render();
    }
    for (const key of ["tabs", "choices"]) el(key).addEventListener("click", click);
    render();
  }
  const start = () => mount({ tabs: "modelTabs", info: "modelInfo", svg: "modelSvg", choices: "modelChoices", overview: true });
  return { start, mount, draw, stateOf, normalize, allowed, matches, PRESETS, CHOICES, NO_TOKENS, QUERY, NOISY, BACKBONE, DROPPED, SHARED, CROSS_ONE };
})();
MODEL.start();
// ---- model figure: end ----
