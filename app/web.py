"""Starlette web demo for generation, structure check, and properties."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import secrets

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT / "generation"
for path in (PROJECT, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.generator import PeptideGenerator
from app.predictors import score_records
from app.properties import peptide_from_record

MODEL = None


def load_page():
    return (HERE / "static" / "index.html").read_text()


def get_model(device="auto"):
    global MODEL
    if MODEL is None:
        MODEL = PeptideGenerator(device)
    return MODEL


async def homepage(_request: Request):
    return HTMLResponse(load_page())


async def metrics(_request: Request):
    return JSONResponse(get_model().metrics())


async def generate(request: Request):
    payload = await request.json()
    try:
        seed = payload.get("seed")
        if seed is None or seed == "":
            seed = secrets.randbelow(2**31 - 1)
        sequences = payload.get("sequences") or None
        source_mode = payload.get("source_mode")
        if sequences:
            source_mode = "input"
        result = get_model().generate(
            payload.get("condition", payload),
            n=int(payload.get("count", 6)),
            seed=int(seed),
            sequences=sequences,
            source_mode=source_mode,
            length=payload.get("length"),
        )
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(result)


async def predict(request: Request):
    payload = await request.json()
    try:
        peptide = peptide_from_record(
            payload["sequence"],
            payload.get("d_sites", []),
            payload.get("n_term", "NONE"),
            payload.get("c_amidation", False),
        )
        packed = dict(
            sequence=peptide.seq,
            d_sites=list(peptide.d),
            n_term=payload.get("n_term", "NONE"),
            c_amidation=bool(payload.get("c_amidation", False)),
        )
        result = score_records([packed])[0]
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(result)


async def reconstruct(request: Request):
    payload = await request.json()
    try:
        peptide = peptide_from_record(
            payload["sequence"],
            payload.get("d_sites", []),
            payload.get("n_term", "NONE"),
            payload.get("c_amidation", False),
        )
        result = get_model().reconstruct(peptide)
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(result)


def create_app(device="auto"):
    get_model(device)
    return Starlette(
        routes=[
            Route("/", homepage),
            Route("/api/metrics", metrics),
            Route("/api/generate", generate, methods=["POST"]),
            Route("/api/reconstruct", reconstruct, methods=["POST"]),
            Route("/api/predict", predict, methods=["POST"]),
        ]
    )


def serve(host="127.0.0.1", port=8765, device="auto"):
    import uvicorn

    uvicorn.run(create_app(device), host=host, port=port, log_level="info")
