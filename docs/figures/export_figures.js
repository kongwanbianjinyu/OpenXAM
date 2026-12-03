// Writes the README's model figures as SVG files, from the drawing code in model_figure.js.
//
//     node docs/figures/export_figures.js          # writes docs/figures/design_space.svg and one file per method
//     rsvg-convert -w 1600 -b white docs/figures/design_space.svg -o docs/figures/design_space.png
//
// model_figure.js is the same script that draws the interactive figure of the project page: a model
// is a state (one option per design choice) and `draw` turns it into an SVG. Here it runs without
// a browser. Redraw the figures when the choices or the methods in that file change.
const fs = require("fs");
const path = require("path");

const here = __dirname;
const source = fs.readFileSync(path.join(here, "model_figure.js"), "utf8").replace("MODEL.start();", "") + "\nreturn MODEL;";
global.document = { getElementById: () => ({ addEventListener() {}, innerHTML: "" }) };
const MODEL = new Function(source)();

// The page styles the figure with CSS variables; a file needs plain colours and a font.
const theme = { surface: "#ffffff", accent: "#0e6e68", onAccent: "#ffffff", mono: "ui-monospace, Menlo, monospace" };
const standalone = (svg) => svg
  .replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" ')
  .replace(/currentColor/g, "#14201f");

const write = (name, state) => {
  const file = path.join(here, `${name}.svg`);
  fs.writeFileSync(file, standalone(MODEL.draw(state, theme)));
  console.log("wrote", path.relative(process.cwd(), file));
};

write("design_space", null);                       // every choice at once, the optional parts dashed
for (const preset of MODEL.PRESETS) write(`method_${preset.key}`, MODEL.stateOf(preset));
