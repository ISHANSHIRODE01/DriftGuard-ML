"""Guard input boundaries, quality reporting and session report exports."""
import json

import pytest

from dashboard.workspace import sample
from src.drift.workspace import MAX_BYTES, compare, export_html, export_json, profile, read_csv


@pytest.mark.parametrize("raw", [
    b"", b"col\n", b"a,a\n1,2", b"a, a\n1,2", b"a,b\n1",
    b"a\n0,1", b"a\n\x00", b"a\n\xff", b'a\n"oops', b"a"*(MAX_BYTES+1),
    b"a\n"+b"x\n"*20001, b"a\n"+b"x"*1025,
])
def test_invalid_file(raw):
    with pytest.raises(ValueError):
        read_csv(raw)


def test_inference_and_duplicates():
    frame = read_csv(b'\xef\xbb\xbfday,score,flag,note,blank\n' +
                     b'2025-03-01,3.5,true,"a,b",\n'*2)
    checks = profile(frame)
    assert checks["duplicate_rows"] == 1
    assert [r["type"] for r in checks["columns"].values()] == [
        "datetime", "numeric", "boolean", "categorical", "empty"]
    assert checks["columns"]["blank"]["missing"] == 2


def test_shift_and_report():
    a, b = sample()
    report = compare(a, b, ["visits","device","minutes"], "converted")
    assert (report["tested"], report["flagged"]) == (3, 2)
    assert report["features"]["device"]["test"] == "Chi-square"
    assert report["features"]["visits"]["test"] == "KS"
    assert report["features"]["minutes"]["status"] == "No flag"
    assert json.loads(export_json(report)) == report
    assert compare(a, a, list(a))["flagged"] == 0
    with pytest.raises(ValueError):
        compare(a, b, list(a), "converted")


def test_missing_and_changed_columns():
    a = read_csv(b"amount,old,empty,constant,infinite\n"+b"1,2,,5,inf\n"*40)
    b = read_csv(b"amount,new,empty,constant,infinite\n"+b"word,2,,5,2\n"*40)
    r = compare(a, b, list(a))
    assert r["added"] == ["new"] and r["removed"] == ["old"]
    assert r["tested"] == 0 and r["skipped"] == 5
    assert r["reference"]["columns"]["infinite"]["nonfinite"] == 40


def test_sparse_categories_and_override():
    a = read_csv(b"code,color\n"+b"1,red\n"*40+b"2,blue\n")
    b = read_csv(b"code,color\n"+b"2,red\n"*40+b"1,blue\n")
    r = compare(a, b, list(a), categorical=["code"])
    assert r["features"]["color"]["status"] == "Skipped"
    assert r["features"]["code"]["status"] == "Shift"
    assert r["features"]["code"]["test"] == "Chi-square"


def test_small_sample_and_high_cardinality():
    a = read_csv(("n,key\n"+"".join(f"{i},key{i}\n" for i in range(60))).encode())
    assert compare(a, a.iloc[:10], list(a))["tested"] == 0
    assert compare(a, a, ["key"])["skipped"] == 1


def test_report_escapes_uploaded_content():
    a = read_csv(b"<script>\n"+b"<img>\n"*30)
    b = read_csv(b"<script>\n"+b"Other\n"*30)
    html = export_html("<script>", compare(a, b, list(a)))
    assert b"<script>" not in html and b"<img>" not in html
    assert b"&lt;script&gt;" in html


def test_blank_cells_are_counted_and_excluded():
    a = read_csv(b"value,code\n"+b"0,x\n"*40)
    b = read_csv(b"value,code\n"+b"1,x\n"*30+b",x\n"*10)
    result = compare(a, b, ["value"])["features"]["value"]
    assert result["status"] == "Shift"
    assert "25.0%" in result["explanation"]
    assert sum(result["incoming"]) == pytest.approx(1)
