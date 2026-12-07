#!/usr/bin/env python3

import argparse
import io
import json
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

FARE_RE = re.compile(r"^\d{1,5}\.\d{2}$")
INT_RE = re.compile(r"^\d{1,3}$")
ROUTE_RE = re.compile(r"^\d{1,3}(?:-\d{1,3})*$")  # 001, 001-001, 2-1-1 ...
HEADER_BOTTOM = 115     # points; everything above is title/instructions, table starts below
TITLE_TOP, TITLE_BOTTOM = 35, 59.5   # y-range (pt) of the route title block
VIA_TOP = 47.5                       # second title line ("... via ...")
ROW_TOL = 3.0           # points; spans within this y distance are the same row


class Ocr:
    def __init__(self, doc, cache_path: Path, zoom: float):
        self.doc, self.zoom, self.cache_path = doc, zoom, cache_path
        self.cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
        self.dirty = False

    def text(self, page, rect, legacy_key):
        if legacy_key in self.cache:
            return self.cache[legacy_key]
        pad = 1.5
        clip = pymupdf.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(self.zoom, self.zoom), clip=clip, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
        img = Image.eval(img, lambda v: 0 if v < 140 else 255)  # binarise: kills table lines/shading
        img = Image.frombytes("L", img.size, img.tobytes())
        border = Image.new("L", (img.width + 40, img.height + 40), 255)
        border.paste(img, (20, 20))
        out = pytesseract.image_to_string(border, lang="sin", config="--psm 7").strip()
        out = re.sub(r"\s+", " ", out)
        self.cache[legacy_key] = out
        self.dirty = True
        return out

    def save(self):
        if self.dirty:
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), "utf-8")


def page_spans(page):
    """Flat list of unique spans: dict(text, font, bbox)."""
    seen, out = set(), []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if not t:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                key = (t, round(x0 / 3), round(y0 / 3), s["font"])  # PDF draws faux-bold text several times, slightly offset
                if key in seen:
                    continue
                seen.add(key)
                out.append({"text": t, "font": s["font"], "bbox": pymupdf.Rect(s["bbox"])})
    return out


def is_legacy(span):
    return "Thibus" in span["font"]


def parse_route_header(spans):
    """
    Route number, e.g. '001' or '001-001'. The title line is also in the legacy font,
    but digits and '-' are plain ASCII in it. Spans are fragmented/overlapping, so
    take the longest digit pattern found in the title band.
    """
    band = [s for s in spans if TITLE_TOP < s["bbox"].y0 < TITLE_BOTTOM]
    best = ""
    for s in band:
        for m in re.finditer(r"\d{1,3}(?:-\d{1,3})*", s["text"]):
            if len(m.group(0)) > len(best):
                best = m.group(0)
    return best or None


def header_rect(spans):
    """Bounding box of the title block (route no. + route name + 'via' line)."""
    band = [s for s in spans if TITLE_TOP < s["bbox"].y0 < TITLE_BOTTOM]
    if not band:
        return None
    r = pymupdf.Rect(band[0]["bbox"])
    for s in band[1:]:
        r |= s["bbox"]
    return r


def parse_rows(spans, page_width):
    """
    Return rows [(stage, fare, legacy_text, rect)] for both table columns.
    Layout per column: stage-no (right aligned) | fare (right aligned) | stage name.
    Table starts below the green 'example' strip, so we only trust rows that match
    the int + fare + name pattern.
    """
    body = [s for s in spans if s["bbox"].y0 > HEADER_BOTTOM]
    fares = [s for s in body if not is_legacy(s) and FARE_RE.match(s["text"])]
    rows = []
    for f in fares:
        yc = (f["bbox"].y0 + f["bbox"].y1) / 2
        # stage number: int span on same row, immediately to the left of the fare
        ints = [s for s in body if not is_legacy(s) and INT_RE.match(s["text"])
                and abs((s["bbox"].y0 + s["bbox"].y1) / 2 - yc) < ROW_TOL
                and s["bbox"].x1 <= f["bbox"].x0 + 1 and f["bbox"].x0 - s["bbox"].x1 < 60]
        if not ints:
            continue
        stage = max(ints, key=lambda s: s["bbox"].x1)
        # name: legacy spans on same row, to the right of fare, before next column
        names = [s for s in body if is_legacy(s)
                 and abs((s["bbox"].y0 + s["bbox"].y1) / 2 - yc) < ROW_TOL
                 and s["bbox"].x0 >= f["bbox"].x1 - 1]
        if not names:
            continue
        # keep only the nearest column (the left name must not swallow the right table)
        names.sort(key=lambda s: s["bbox"].x0)
        first = names[0]["bbox"].x0
        col = [s for s in names if s["bbox"].x0 - first < 200 and s["bbox"].x0 < f["bbox"].x1 + 160]
        # Some labels also contain plain digits (e.g. '4 කණුව'); those are in the legacy
        # font here, but if a Helvetica fragment sits inside the name area, include it:
        extra = [s for s in body if not is_legacy(s) and not FARE_RE.match(s["text"])
                 and abs((s["bbox"].y0 + s["bbox"].y1) / 2 - yc) < ROW_TOL
                 and first - 1 <= s["bbox"].x0 < first + 200 and s not in ints]
        col += extra
        col.sort(key=lambda s: s["bbox"].x0)
        rect = pymupdf.Rect(col[0]["bbox"])
        for s in col[1:]:
            rect |= s["bbox"]
        legacy = " ".join(s["text"] for s in col)
        rows.append((int(stage["text"]), float(f["text"]), legacy, rect))
    return rows


def validate(route_no, stages):
    problems = []
    nums = [s["stage"] for s in stages]
    if nums != list(range(len(nums))):
        problems.append(f"stage numbers not contiguous 0..N: {nums[:5]}...{nums[-5:]}")
    fares = [s["fare"] for s in stages]
    if any(b < a for a, b in zip(fares, fares[1:])):
        problems.append("fares not non-decreasing")
    if fares and fares[0] != 0:
        problems.append("first fare is not 0.00")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default="out")
    ap.add_argument("--zoom", type=float, default=4.0, help="render zoom for OCR (3-6)")
    ap.add_argument("--no-ocr", action="store_true", help="numbers only; names left empty")
    args = ap.parse_args()

    if not args.no_ocr:
        try:
            languages = pytesseract.get_languages(config="")
        except pytesseract.TesseractNotFoundError as exc:
            ap.error(f"Tesseract was not found: {exc}")
        except pytesseract.TesseractError as exc:
            ap.error(f"Could not read Tesseract languages: {exc}")
        if "sin" not in languages:
            ap.error(
                "Tesseract Sinhala language data is missing. Install "
                "'sin.traineddata' in Tesseract's tessdata directory (or set "
                "TESSDATA_PREFIX to that directory), then rerun. Use --no-ocr "
                "to extract fares without names."
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    ocr = Ocr(doc, out / "names_cache.json", args.zoom)

    routes = OrderedDict()   # route_no -> {"title": str, "stages": {n: {...}}}
    for pno, page in enumerate(doc):
        spans = page_spans(page)
        route_no = parse_route_header(spans)
        if not route_no:
            print(f"[warn] page {pno + 1}: no route number found, skipped", file=sys.stderr)
            continue
        r = routes.setdefault(route_no, {"via": "", "stages": {}, "pages": []})
        r["pages"].append(pno + 1)
        if not r.get("via") and not args.no_ocr:
            hr = header_rect([s for s in spans if s["bbox"].y0 >= VIA_TOP])  # 2nd title line: "... හරහා"
            if hr:
                r["via"] = ocr.text(page, hr, f"__via__{route_no}")
        for stage, fare, legacy, rect in parse_rows(spans, page.rect.width):
            name = "" if args.no_ocr else ocr.text(page, rect, legacy)
            r["stages"][stage] = {"stage": stage, "fare": fare, "name": name, "legacy": legacy}
        print(f"page {pno + 1}/{len(doc)}  route {route_no}  rows so far: {len(r['stages'])}", file=sys.stderr)
    ocr.save()

    result = []
    for route_no, r in routes.items():
        stages = [r["stages"][k] for k in sorted(r["stages"])]
        problems = validate(route_no, stages)
        for p in problems:
            print(f"[warn] route {route_no}: {p}", file=sys.stderr)
        title = f"{stages[0]['name']} - {stages[-1]['name']}" if stages else ""
        result.append({"route": route_no, "title": title, "via": r["via"], "pages": r["pages"],
                       "stages": stages, "warnings": problems})

    (out / "fares.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")

    md = ["# ජාතික ගමනාගමන කොමිෂන් සභාව — සාමාන්‍ය සේවා බස් ගාස්තු\n"]
    for r in result:
        md.append(f"\n## මාර්ග අංක {r['route']}\n")
        if r["title"]:
            md.append(f"**{r['title']}**" + (f" — _{r['via']}_" if r["via"] else "") + "\n")
        md.append("| ගාස්තු අවස්ථා | ගාස්තුව (රු.) | ගාස්තු අවස්ථාව |")
        md.append("|---:|---:|:---|")
        for s in r["stages"]:
            md.append(f"| {s['stage']} | {s['fare']:.2f} | {s['name']} |")
    (out / "fares.md").write_text("\n".join(md) + "\n", "utf-8")
    print(f"done: {len(result)} routes -> {out}/fares.json, fares.md, names_cache.json", file=sys.stderr)


if __name__ == "__main__":
    main()