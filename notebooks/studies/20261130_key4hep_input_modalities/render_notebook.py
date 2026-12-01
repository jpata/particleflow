"""Execute the portable notebook and export its slides as a standalone HTML deck."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

STUDY = Path(__file__).resolve().parent
OUT = STUDY / "output"
NAME = "key4hep_input_modalities"

CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: #e7edf2; color: #152538;
       font-family: "DejaVu Sans", Arial, sans-serif; }
.slide { position: relative; display: none; margin: 0 auto; width: 1280px; height: 720px;
         background: #fff; padding: 36px 54px 28px; overflow: hidden; }
.slide.active { display: block; }
h2 { margin: 0 0 12px; font-size: 36px; letter-spacing: -.75px; font-weight: 700; line-height: 1.14; }
h1 { margin: 0; font-size: 73px; font-weight: 700; line-height: 1.11;
     letter-spacing: -2.2px; max-width: 1080px; }
.cover { background: #152538; color: #fff; padding: 175px 90px 72px; }
.subtitle { font-size: 26px; max-width: 880px; line-height: 1.45; color: #c3d8e6; margin: 31px 0; }
.chart { display: block; width: 1160px; height: 465px; margin: 0 auto; object-fit: contain; }
h2 + .chart { margin-top: 26px; }
h2 + .chart.hit_pca, h2 + .chart.track_calohit_pca, h2 + .chart.track_cluster_pca { height: 540px; margin-top: 0; }
.plot-key { display: flex; gap: 20px; align-items: center; font-size: 15px; white-space: nowrap;
            min-height: 32px; margin: 0 0 6px 6px; color: #394d63; }
.plot-key span::before { content: ""; display: inline-block; width: 26px; margin-right: 8px;
                         vertical-align: middle; border-top: 3px solid; }
.plot-key .hits::before { border-color: #257de0; }
.plot-key .track_calohit::before { border-color: #f47230; border-top-style: dashed; }
.plot-key .track_cluster::before { border-color: #00b894; border-top-style: dotted; border-top-width: 4px; }
.plot-key .raw::before { border-color: #9aa8b5; border-top-width: 1px; }
.plot-key .pf::before { border-color: #3d4b5c; border-top: 2px dashed; width: 30px; }
.plot-key.markers .pfbar::before { width: 30px; height: 0; border-top: 2px dashed #3d4b5c; border-radius: 0; background: none; }
table.data tr.pf td { color: #40556b; font-style: italic; background: #f6f8fa; }
table.data tr.pf td.mod { font-style: italic; padding-left: 29px; }
table.data tr.pf td { border-bottom: 2px solid #bcc9d4; }
.plot-key.markers .tri::before { width: 16px; height: 14px; border-radius: 0; background: #5b6b7c33; clip-path: polygon(50% 0, 100% 100%, 0 100%); border-bottom: none; }
.plot-key.markers .cloud::before { width: 16px; height: 14px; border-radius: 2px; background: #d3d8dd; }
.plot-key .enc::before, .plot-key .dec::before { width: 14px; height: 14px; border: none; border-radius: 2px; background: #3d4b5c; }
.plot-key .dec::before { background: #a9b6c3; }
.plot-key .beyond::before { width: 9px; height: 9px; border: 1.5px solid #152538; background: #fff; transform: rotate(45deg); margin-left: 3px; }
.plot-key.markers span::before { width: 11px; height: 11px; border: none; border-radius: 50%; }
.plot-key.markers .hits::before { background: #257de0; }
.plot-key.markers .track_calohit::before { background: #f47230; border-radius: 1px; }
.plot-key.markers .track_cluster::before { background: #00b894; border-radius: 1px; transform: rotate(45deg) scale(.85); }
table.data { border-collapse: collapse; margin: 18px auto 0; font-size: 17px; color: #152538; }
table.data th { font-size: 14px; font-weight: 600; color: #40556b; padding: 6px 10px; text-align: right;
                border-bottom: 2px solid #bcc9d4; vertical-align: bottom; max-width: 140px; }
table.data td { padding: 6px 10px; text-align: right; border-bottom: 1px solid #e4ebf0;
                font-variant-numeric: tabular-nums; }
table.data td.det { font-weight: 700; text-align: left; border-bottom: 2px solid #bcc9d4; vertical-align: middle; }

table.data td.mod { text-align: left; white-space: nowrap; }
table.data td.mod::before { content: ""; display: inline-block; width: 11px; height: 11px; margin-right: 8px;
                            border-radius: 2px; vertical-align: -1px; }
table.data tr.hits td.mod::before { background: #257de0; }
table.data tr.track_calohit td.mod::before { background: #f47230; }
table.data tr.track_cluster td.mod::before { background: #00b894; }
table.data td.best { font-weight: 700; background: #eef4fb; }
table.data small { color: #607286; font-size: 12px; }
table.runs td, table.runs th { padding: 7px 14px; }
table.data.compact { font-size: 14.5px; margin-top: 6px; }
table.data.compact td { padding: 3px 9px; }
table.data.compact th { font-size: 12.5px; padding: 3px 9px; }
ul.points { font-size: 21px; line-height: 1.42; margin: 14px 0 0; padding-left: 26px; max-width: 1150px; }
ul.points li { margin-bottom: 9px; }
ul.points b { color: #0f2f55; }
.note { position: absolute; left: 54px; right: 90px; bottom: 27px; margin: 0;
        padding-top: 11px; border-top: 1px solid #d8e2ea;
        color: #40556b; font-size: 17px; line-height: 1.34; }
.page { position: absolute; right: 36px; bottom: 29px; font-size: 14px; color: #607286; }
.cover .page { color: #b3c9d7; }
nav { position: fixed; right: 12px; bottom: 10px; z-index: 2; display: flex; gap: 5px; align-items: center;
      background: #f8fafc; padding: 4px 6px; color: #40556b; font-size: 14px; }
nav button { border: 1px solid #bcc9d4; background: white; color: #152538; border-radius: 3px;
             padding: 3px 10px; font: inherit; cursor: pointer; }
@media screen {
  #deck { transform-origin: top left; width: 1280px; margin-left: var(--deck-left, 0px);
          transform: scale(var(--deck-scale, 1)); }
  body { overflow: hidden; }
}
@page { size: 1280px 720px; margin: 0; }
@media print {
  body { background: #fff; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
  .slide { display: block !important; margin: 0; break-after: page; }
  .slide:last-child { break-after: auto; }
  nav { display: none; }
}
"""

JS = """
const slides = Array.from(document.querySelectorAll('.slide'));
let current = 0;
for (const [i, slide] of slides.entries()) {
  const page = document.createElement('span');
  page.className = 'page';
  page.textContent = i + 1;
  slide.append(page);
}
function show(index) {
  current = Math.max(0, Math.min(index, slides.length - 1));
  slides.forEach((slide, i) => slide.classList.toggle('active', i === current));
  history.replaceState(null, '', '#' + (current + 1));
  document.querySelector('#count').textContent = (current + 1) + ' / ' + slides.length;
}
document.querySelector('#prev').onclick = () => show(current - 1);
document.querySelector('#next').onclick = () => show(current + 1);
document.addEventListener('keydown', event => {
  if (['ArrowRight', 'PageDown', ' '].includes(event.key)) {
    event.preventDefault();
    show(current + 1);
  }
  if (['ArrowLeft', 'PageUp'].includes(event.key)) {
    event.preventDefault();
    show(current - 1);
  }
  if (event.key === 'Home') show(0);
  if (event.key === 'End') show(slides.length - 1);
});
function fit() {
  const scale = Math.min(innerWidth / 1280, innerHeight / 720);
  document.documentElement.style.setProperty('--deck-scale', scale);
  document.documentElement.style.setProperty('--deck-left', (innerWidth - 1280 * scale) / 2 + 'px');
}
addEventListener('resize', fit);
addEventListener('hashchange', () => show((Number(location.hash.slice(1)) || 1) - 1));
fit();
show((Number(location.hash.slice(1)) || 1) - 1);
"""


def execute_in_process(notebook):
    """Execute with IPython in the rendering process, without opening local kernel sockets."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import os

    os.chdir(STUDY)
    shell = InteractiveShell.instance()
    for count, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), start=1):
        with capture_output() as capture:
            execution = shell.run_cell(cell.source, store_history=True)
        execution.raise_error()
        cell.execution_count = count
        cell.outputs = [
            nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
            for item in capture.outputs
        ]
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-process", action="store_true", help=execute_in_process.__doc__)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    notebook = nbformat.read(STUDY / f"{NAME}.ipynb", as_version=4)
    nbformat.validate(notebook)
    if args.in_process:
        notebook = execute_in_process(notebook)
    else:
        NotebookClient(notebook, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(STUDY)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, OUT / f"{NAME}.executed.ipynb")
    slides = []
    for cell in notebook.cells:
        if cell.metadata.get("slideshow", {}).get("slide_type") != "slide":
            continue
        sections = [item["data"]["text/html"] for item in cell.get("outputs", [])
                    if item.get("data", {}).get("text/html", "").startswith('<section class="slide')]
        if len(sections) != 1:
            raise ValueError(f"Expected one section from each slide cell, got {len(sections)}")
        slides.extend(sections)
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Key4hep input modalities</title><style>{CSS}</style></head><body>'
        f'<main id="deck">{"".join(slides)}</main><nav aria-label="Slide navigation">'
        '<button id="prev" aria-label="Previous slide">←</button><span id="count"></span>'
        f'<button id="next" aria-label="Next slide">→</button></nav><script>{JS}</script></body></html>'
    )
    (OUT / f"{NAME}.slides.html").write_text(html)
    print(f"Exported {len(slides)} slides")


if __name__ == "__main__":
    main()
