from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.router_service import DEFAULT_THRESHOLD, get_artifacts, predict_route

ROOT = Path(__file__).resolve().parents[2]
PARETO_PATH = ROOT / "data/processed/pareto_curve.csv"


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)


class RouteResponse(BaseModel):
    model: str
    tier: str
    prob_cheap: float
    raw_prob: float
    threshold: float
    out_of_distribution: bool
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_artifacts()
    yield


app = FastAPI(title="Calibrated LLM Router", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/route", response_model=RouteResponse)
def route(req: RouteRequest) -> RouteResponse:
    return RouteResponse(**predict_route(req.prompt, req.threshold))


@app.get("/pareto")
def pareto() -> list[dict]:
    if not PARETO_PATH.exists():
        raise HTTPException(status_code=404, detail="pareto_curve.csv not found")
    return pd.read_csv(PARETO_PATH).to_dict(orient="records")
