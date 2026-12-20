// Exports the charts of results/graphs.html as standalone SVG files in results/figures/ (for the README).
// Usage: python3 tools/make_results_csv.py && python3 tools/make_graphs.py && node tools/export_figures.js
// Each SVG carries its own title, legend, colours and a background, and switches to dark colours when the viewer prefers dark.
const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(root, "results", "graphs.html"), "utf8");
const js = html.match(/<script>([\s\S]*)<\/script>/)[1];

const cards = [];
const stub = () => ({ style: {}, appendChild(c) { cards.push(c); }, addEventListener() {}, set className(v) {}, set innerHTML(v) { this._h = v; }, get innerHTML() { return this._h || ""; } });
global.document = { getElementById: stub, createElement: stub, addEventListener() {} };
global.innerWidth = 1000;
new Function(js)();

const names = ["fig1_untrained_vs_finetuned", "fig2_validation_vs_test", "fig3_f1_by_type", "fig4_invalid_answers", "fig5_more_data", "fig6_speed_vs_accuracy", "fig7_learning_rate", "fig8_loss_curves", "fig9_precision_recall_by_type", "fig10_error_kinds", "fig11_second_seed"];
if (cards.length !== names.length) throw new Error(`expected ${names.length} charts, found ${cards.length}`);
const models = [["Qwen3-1.7B", "var(--s1)"], ["Gemma-3-1b", "var(--s2)"], ["SmolLM2-1.7B", "var(--s3)"]];
const css = `
:root{--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--s1:#257de0;--s2:#f47230;--s3:#00b894}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
text{font-family:system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--ink2);font-size:11px}.cat{fill:var(--ink);font-size:12px}.ytitle{fill:var(--ink2);font-size:11px}
.val{fill:var(--ink);font-size:11px}.pt{fill:var(--ink);font-size:12px}.whisk{stroke:var(--ink2);stroke-width:1.5}
.title{fill:var(--ink);font-size:15px;font-weight:600}.lg{fill:var(--ink2);font-size:12px}`;

fs.mkdirSync(path.join(root, "results", "figures"), { recursive: true });
cards.forEach((c, i) => {
  const s = c.innerHTML;
  const title = s.match(/<h2>(.*?)<\/h2>/)[1];
  const m = s.match(/<svg viewBox="0 0 (\d+) (\d+)"[^>]*>([\s\S]*)<\/svg>/);
  const W = +m[1], H = +m[2];
  const inner = m[3].replace(/<rect class="hit"[^>]*\/>/g, "");
  let legend = "", x = 52;
  for (const [name, col] of models.filter(([n]) => s.includes(`</i>${n}</span>`))) {
    legend += `<rect x="${x}" y="33" width="10" height="10" rx="3" style="fill:${col}"/><text class="lg" x="${x + 16}" y="42">${name}</text>`;
    x += 16 + name.length * 7 + 22;
  }
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H + 56}" width="${W}" height="${H + 56}" role="img" aria-label="${title.replace(/"/g, "&quot;")}">
<style>${css}</style>
<rect width="100%" height="100%" fill="var(--surface)"/>
<text class="title" x="16" y="22">${title}</text>${legend}
<g transform="translate(0,56)">${inner}</g>
</svg>
`;
  const out = path.join(root, "results", "figures", names[i] + ".svg");
  fs.writeFileSync(out, svg);
  console.log("wrote", path.relative(root, out), `${(svg.length / 1024).toFixed(1)} KB`);
});
