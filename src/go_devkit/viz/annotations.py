"""CPU-only thermal label comparison for notebooks and standalone HTML."""

from __future__ import annotations

import base64
import io
import json
import tempfile
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from go_devkit.datasets import GOMini
from go_devkit.eval import ConfusionMatrix
from go_devkit.ontology import Ontology


def compare_masks(projected: np.ndarray, refined: np.ndarray) -> dict[str, Any]:
    """Measure agreement on non-void refined pixels, using contiguous GO23 IDs."""
    ontology = Ontology.load()
    cm = ConfusionMatrix(ontology.num_classes, ignore_index=ontology.ignore_index)
    cm.update(projected, refined, strict_labels=True)
    metrics = cm.compute(ontology.class_names)
    total = metrics["total_evaluated_pixels"]
    if not total:
        raise ValueError("No non-void reference pixels.")
    changed = int(np.count_nonzero((projected != refined) & (refined != ontology.ignore_index)))
    return {"changed_pixels": changed, "changed_fraction": changed / total, **metrics}


def _figure(image: Image.Image, title: str) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=91)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f'<figure><img alt="{title}" src="data:image/jpeg;base64,{data}">'
        f"<figcaption>{title}</figcaption></figure>"
    )


def comparison_html(sample: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Return a self-contained notebook fragment for one scene."""
    ontology = Ontology.load()
    thermal = sample["lwir"].convert("RGB")
    projected, refined = sample["projected"], sample["refined"]
    valid = refined != ontology.ignore_index
    changed = (projected != refined) & valid
    diff = np.asarray(thermal).copy() // 2
    diff[changed] = (255, 91, 53)
    diff[~valid] = 0

    def overlay(mask: np.ndarray) -> Image.Image:
        return Image.blend(thermal, Image.fromarray(ontology.colorize(mask)), 0.55)

    figures = "".join(
        [
            _figure(sample["rgb"].resize((640, 480)), "RGB"),
            _figure(sample["lwir"], "Thermal"),
            _figure(Image.fromarray(diff), "Changed pixels in orange"),
            _figure(
                Image.fromarray(ontology.colorize(sample["rgb_mask"])).resize(
                    (640, 480), Image.Resampling.NEAREST
                ),
                "RGB labels",
            ),
            _figure(overlay(projected), "Projected thermal labels"),
            _figure(overlay(refined), "Refined thermal labels"),
        ]
    )
    rows = []
    for name, score in metrics["per_class_iou"].items():
        if score is None:
            continue
        color = ontology.get(name).color
        rows.append(
            f'<span><i style="background:rgb{color}"></i> {escape(name)} <b>{score:.3f}</b></span>'
        )
    return f"""
    <style>
    .go-scene {{font:16px/1.5 system-ui,sans-serif;color:#172f2c;background:#fff;
      padding:clamp(12px,2vw,28px);border-radius:14px}}
    .go-scene p {{margin:8px 0 15px}}
    .go-scene strong {{font-size:1.35em;color:#116353}}
    .go-scene .frames {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}}
    .go-scene figure {{margin:0}}
    .go-scene img {{display:block;width:100%;aspect-ratio:5/4;object-fit:contain;
      background:#122a28;border-radius:7px}}
    .go-scene figcaption {{font-size:14px;margin-top:4px;font-weight:600}}
    .go-scene .scores {{display:flex;flex-wrap:wrap;gap:8px 18px;margin:10px 0}}
    .go-scene i {{display:inline-block;width:12px;height:12px;border:1px solid #809892;
      border-radius:3px;vertical-align:middle}}
    .go-scene small {{display:block;color:#47645e;overflow-wrap:anywhere}}
    @media(max-width:650px) {{.go-scene .frames {{grid-template-columns:1fr 1fr}}}}
    </style>
    <section class="go-scene">
    <small>{escape(sample["session"])} · Thermal minus RGB {sample["lwir_minus_rgb_ns"] / 1e6:+.2f} ms</small>
    <p>{escape(sample["short_caption"])}</p>
    <div class="frames">{figures}</div>
    <p><strong>{metrics["changed_fraction"]:.2%} changed</strong> &nbsp;
    {metrics["changed_pixels"]:,} of {metrics["total_evaluated_pixels"]:,} valid pixels
    &nbsp; · &nbsp; Mean IoU <b>{metrics["mIoU"]:.4f}</b></p>
    <b>Intersection over union by class</b>
    <div class="scores">{"".join(rows)}</div>
    <small>Scores compare projected and refined thermal masks. Refined void pixels are excluded.
    RGB and thermal views have different viewpoints.</small>
    </section>"""


def write_demo(dataset: GOMini, out: Path) -> Path:
    """Write an offline scene gallery and per-scene agreement scores."""
    out.mkdir(parents=True, exist_ok=True)
    pages, options, scores = [], [], []
    for i, sample in enumerate(dataset):
        metrics = compare_masks(sample["projected"], sample["refined"])
        scores.append({**dataset.samples[i], **metrics})
        season = "Spring" if sample["campaign"] == "2024" else "Winter"
        options.append(
            f'<option value="{i}">{i + 1:02} / {len(dataset)} · {season} {sample["campaign"]}</option>'
        )
        hidden = " hidden" if i else ""
        pages.append(f"<article{hidden}>{comparison_html(sample, metrics)}</article>")

    html = f"""<!doctype html>
    <html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>GO-Mini · Thermal annotations</title>
    <style>
    body {{font:16px/1.5 system-ui,sans-serif;max-width:1120px;margin:3vh auto;
      padding:0 2vw;color:#123b34;background:#edf2ef}}
    header,nav {{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}}
    h1 {{margin:0;font-size:clamp(22px,3vw,32px);letter-spacing:-.03em}}
    select,button {{padding:9px 13px;font:inherit;border-radius:8px;border:1px solid #abc4bc;
      color:inherit;background:white;cursor:pointer}}
    button {{background:#105849;color:white}}
    footer {{font-size:14px;margin:16px 0}}
    a {{color:inherit}}
    </style>
    <header><h1>GO-Mini · Thermal annotations</h1>
    <nav><button aria-label="Previous scene" onclick="step(-1)">←</button>
    <select aria-label="Scene" id="scene">{"".join(options)}</select>
    <button aria-label="Next scene" onclick="step(1)">→</button></nav></header>
    <p>Explore how human refinement changes labels projected from RGB onto thermal images.</p>
    <main>{"".join(pages)}</main>
    <footer>Training examples · Annotation agreement only ·
    <a href="scores.json">Per-scene scores</a> ·
    <a href="https://doi.org/10.1109/IV66570.2026.11623979">Jiang et al., IEEE IV 2026</a> ·
    <a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</a></footer>
    <script>
    const scene = document.getElementById('scene');
    function show() {{
      document.querySelectorAll('article').forEach((el, i) => el.hidden = i !== scene.selectedIndex);
    }}
    function step(d) {{
      scene.selectedIndex = (scene.selectedIndex + d + scene.length) % scene.length;
      show();
    }}
    scene.onchange = show;
    show();
    </script></html>"""
    page = out / "index.html"
    # Stage both complete files before claiming the directory. If either replace
    # is interrupted, the marker allows a retry and neither file is truncated.
    with tempfile.TemporaryDirectory(dir=out) as stage:
        temp = Path(stage)
        (temp / "scores.json").write_text(
            json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8"
        )
        (temp / page.name).write_text(html, encoding="utf-8")
        (out / ".go-demo").touch()
        (temp / "scores.json").replace(out / "scores.json")
        (temp / page.name).replace(page)
    return page
