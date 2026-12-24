"""Check the self-contained demo against the paper's archived tables."""
import json
import math
from zipfile import ZipFile

from build_guide import ROOT, SITE, art, grid, rows
from deadline import metrics


def check():
    table = rows("hybrid.csv")
    if len(table) != 54:
        raise ValueError("Unexpected number of published schedule/budget pairs")
    for row in table:
        res = metrics(float(row["budget"]), float(row["switch"]))
        for name, actual in res.items():
            expected = float(row[name])
            if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=0):
                raise ValueError((row["budget"], row["switch"], name, expected, actual))

    text = (SITE / "index.html").read_text(encoding="utf-8")
    with ZipFile(SITE / 'offline.zip') as archive:
        if archive.namelist() != ["index.html"] or archive.read("index.html") != (SITE / "index.html").read_bytes():
            raise ValueError("Out-of-date offline demo")
    pos = '<script id="measurements" type="application/json">'
    data = json.loads(text.split(pos)[1].split("</script>")[0])
    if grid() != data["grid"]:
        raise ValueError("Embedded grid differs from grid_summary.csv")
    for s in (0, math.inf):
        value = metrics(data["cross"], s)["survival"]
        if not math.isclose(value, data["failure"], rel_tol=1e-10):
            raise ValueError("Crossover differs from the analytical tails")
    for name in ("paper.pdf", "supplement.pdf"):
        if (ROOT / name).read_bytes() != (SITE / name).read_bytes():
            raise ValueError(f"Out-of-date PDF on Pages: {name}")
    for name in ("cover.svg", "cover-mobile.svg"):
        if (SITE / name).read_text(encoding="utf-8") != art("mobile" in name):
            raise ValueError(f"Out-of-date artwork: {name}")
    print("54 schedule/budget pairs, tail crossover, all grid cells, PDFs and charts match.")


if __name__ == "__main__":
    check()
