"""Stateless dashboard adapters. The caller supplies both files on every comparison."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.drift.workspace import compare, export_html, profile, read_csv, sample


class Files(BaseModel):
    reference: str = Field(default="", max_length=2097152)
    incoming: str = Field(default="", max_length=2097152)
    example: bool = False
    name: str = Field(default="Comparison", max_length=100)
    selected: list[str] | None = Field(default=None, max_length=60)
    categorical: list[str] = Field(default_factory=list, max_length=60)
    target: str | None = None


router = APIRouter()


@router.post("/compare")
def analyze(files: Files):
    try:
        a, b = sample() if files.example else (
            read_csv(files.reference.encode()), read_csv(files.incoming.encode()))
        if files.selected is None:
            return {"reference": profile(a), "incoming": profile(b)}
        result = compare(a, b, files.selected, files.target, files.categorical)
        return {"report": result, "html": export_html(files.name, result).decode()}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/benchmark")
def benchmark():
    path = Path(__file__).resolve().parents[2] / "dashboard" / "benchmark.json"
    return json.loads(path.read_text(encoding="utf8"))
