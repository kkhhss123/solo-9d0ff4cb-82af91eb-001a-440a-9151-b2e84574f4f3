"""FastAPI 入口：提交生成请求、查询结果、取消，并查看近期轮次。"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import CANCELLED, COMPLETED, BatchEngine, Request
from .model import TinyRNN, tokenize_text


class CreateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="提示词文本")
    seed: int = Field(..., description="随机种子，决定抽样序列")
    max_tokens: int = Field(..., gt=0, le=512, description="最多生成词元数")


class RequestSummary(BaseModel):
    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str
    stop_reason: str | None
    n_generated: int


class RequestDetail(RequestSummary):
    generated_token_ids: list[int]
    generated_tokens: list[str]
    started_round: int | None
    error: str | None


class CancelResponse(BaseModel):
    id: str
    cancelled: bool
    status: str


class RoundView(BaseModel):
    round: int
    batch_size: int
    request_ids: list[str]
    sampled: dict[str, int]
    finished: dict[str, str]
    admitted: list[str] = Field(..., description="本轮收尾时准入、下一轮开始运行的请求 id")


def _detail(req: Request, model: TinyRNN) -> RequestDetail:
    return RequestDetail(
        id=req.id,
        prompt=req.prompt,
        seed=req.seed,
        max_tokens=req.max_tokens,
        status=req.status,
        stop_reason=req.stop_reason,
        n_generated=req.n_generated,
        generated_token_ids=list(req.generated),
        generated_tokens=[model.decode(t) for t in req.generated],
        started_round=req.started_round,
        error=req.error,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    capacity = int(os.environ.get("BATCH_CAPACITY", "4"))
    round_interval = float(os.environ.get("ROUND_INTERVAL", "0"))
    app.state.model = TinyRNN()
    app.state.engine = BatchEngine(
        app.state.model,
        capacity=capacity,
        round_interval=round_interval,
    )
    app.state.engine.start()
    try:
        yield
    finally:
        app.state.engine.stop()


app = FastAPI(
    title="连续组批 NumPy 小模型服务",
    version="1.0.0",
    description=(
        "固定批容量的连续组批推理服务。提交 (prompt, seed, max_tokens) 后，"
        "相同输入在独跑与混合组批下产生完全相同的词元序列；"
        "支持查询结果、取消请求与查看每轮组批情况。"
    ),
    lifespan=lifespan,
)


@app.post("/requests", response_model=RequestDetail, status_code=202, tags=["requests"])
def create_request(body: CreateRequest) -> RequestDetail:
    if not tokenize_text(body.prompt):
        raise HTTPException(
            status_code=422,
            detail="prompt must contain at least one alphanumeric word",
        )
    engine: BatchEngine = app.state.engine
    model: TinyRNN = app.state.model
    req = Request(
        id=uuid.uuid4().hex,
        prompt=body.prompt,
        seed=int(body.seed),
        max_tokens=body.max_tokens,
    )
    engine.submit(req)
    return _detail(req, model)

@app.get("/requests", response_model=list[RequestSummary], tags=["requests"])
def list_requests() -> list[RequestSummary]:
    engine: BatchEngine = app.state.engine
    model: TinyRNN = app.state.model
    out = []
    for rid in engine.snapshot_ids():
        req = engine.get(rid)
        if req is not None:
            d = _detail(req, model)
            out.append(
                RequestSummary(**d.model_dump(exclude={"generated_token_ids", "generated_tokens", "started_round", "error"})),
            )
    return out


@app.get("/requests/{request_id}", response_model=RequestDetail, tags=["requests"])
def get_request(request_id: str) -> RequestDetail:
    engine: BatchEngine = app.state.engine
    model: TinyRNN = app.state.model
    req = engine.get(request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="request not found")
    return _detail(req, model)


@app.post("/requests/{request_id}/cancel", response_model=CancelResponse, tags=["requests"])
def cancel_request(request_id: str) -> CancelResponse:
    engine: BatchEngine = app.state.engine
    req = engine.get(request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="request not found")
    accepted = engine.request_cancel(request_id)
    if not accepted:
        raise HTTPException(
            status_code=409,
            detail=f"request already in terminal state: {req.status}/{req.stop_reason}",
        )
    engine.wait_terminal(request_id, timeout=5.0)
    req = engine.get(request_id)
    return CancelResponse(id=request_id, cancelled=True, status=req.status)


@app.get("/rounds", response_model=list[RoundView], tags=["rounds"])
def recent_rounds(limit: int = 20) -> list[RoundView]:
    engine: BatchEngine = app.state.engine
    return [
        RoundView(
            round=rec.round,
            batch_size=rec.batch_size,
            request_ids=rec.request_ids,
            sampled=rec.sampled,
            finished=rec.finished,
            admitted=rec.admitted,
        )
        for rec in engine.recent_rounds(limit=limit)
    ]


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}
