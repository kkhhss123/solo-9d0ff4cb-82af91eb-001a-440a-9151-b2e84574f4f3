"""固定批容量的连续组批（continuous batching）调度引擎。

规则：
- 批容量固定为 ``capacity``。请求在遇到 EOS、达到词元上限或被取消后，
  于下一轮从批中移除，排队请求立即补位。
- 每个请求持有独立的 ``np.random.Generator(seed)``；每轮对整批做一次
  ``TinyRNN.batch_forward``，再逐请求用各自的 RNG 抽样。RNG 只按该请求
  自己的生成轮次推进，与同批其他请求无关，因此独跑与混合组批等价。
- 取消由后台线程外的调用方提交；引擎在每轮边界统一受理（waiting 中的
  取消立即受理），一旦受理，状态终态为 cancelled，不可能再变成 completed。
- 分段请求（``segment_tokens`` 非空）每生成到段尾且未结束时进入
  ``waiting`` 暂离批，等待客户端按段号补料；补料只更新模型上下文，
  不动 RNG 与生成词元，成功后重新排队，沿用剩余预算与 RNG 进度。
  等待期间批槽释放，排队请求照常补位，其他请求的轮次不受影响。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .model import EOS_ID, TinyRNN, encode_prompt, tokenize_text

# 请求状态机
QUEUED = "queued"
RUNNING = "running"
WAITING = "waiting"      # 段尾等待检索资料（非终态，可补料或取消）
COMPLETED = "completed"  # 终态：遇到 EOS 或达到 max_tokens
CANCELLED = "cancelled"  # 终态：取消已受理
FAILED = "failed"        # 终态


class EngineConflict(Exception):
    """补料请求与请求当前状态/段号冲突（映射 HTTP 409）。"""


@dataclass
class Request:
    id: str
    prompt: str
    seed: int
    max_tokens: int
    # 每段生成词元数上限；None 表示不分段（旧行为，一次生成到 EOS/总上限）
    segment_tokens: int | None = None
    status: str = QUEUED
    # 运行期
    rng: np.random.Generator | None = None
    hidden: np.ndarray | None = None
    next_input: int | None = None
    generated: list[int] = field(default_factory=list)
    stop_reason: str | None = None  # eos / max_tokens / cancelled
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_round: int | None = None  # 首个实际运行的引擎轮次
    # 分段补料（RAG）簿记
    segments_completed: int = 0          # 已跑完的段数
    waiting_segment: int | None = None   # 正在等待补料的段号（1 起）
    fed_segments: set[int] = field(default_factory=set)  # 已成功补料的段号
    materials: list[dict] = field(default_factory=list)  # 历次补料留痕

    @property
    def n_generated(self) -> int:
        return len(self.generated)

    def segment_budget_remaining(self) -> int | None:
        """当前段内还允许生成多少个词元（未分段时返回 None）。"""
        if self.segment_tokens is None:
            return None
        used_in_segment = self.n_generated - self.segments_completed * self.segment_tokens
        return self.segment_tokens - used_in_segment


@dataclass
class RoundRecord:
    round: int
    request_ids: list[str]
    sampled: dict[str, int]
    finished: dict[str, str]  # request_id -> stop_reason
    admitted: list[str]
    batch_size: int
    # 本轮收尾时进入等待资料状态的请求：request_id -> 等待段号
    waiting: dict[str, int] = field(default_factory=dict)


class BatchEngine:
    def __init__(
        self,
        model: TinyRNN,
        capacity: int = 4,
        poll_interval: float = 0.02,
        round_interval: float = 0.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.model = model
        self.capacity = capacity
        self.poll_interval = poll_interval
        # 每轮结束后的可选节拍，便于观察/测试中途取消；默认 0 不拖慢服务
        self.round_interval = round_interval

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._requests: dict[str, Request] = {}
        self._queue: deque[str] = deque()
        self._active: list[str] = []
        self._waiting: set[str] = set()  # 段尾等待资料、暂离批的请求
        self._cancel: set[str] = set()
        self._round = 0
        self._round_log: deque[RoundRecord] = deque(maxlen=1000)
        self._thread: threading.Thread | None = None
        self._stopping = False

    # ---------- 生命周期 ----------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, name="batch-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # ---------- 对外操作（FastAPI 线程调用） ----------

    def submit(self, req: Request) -> None:
        with self._cv:
            if req.id in self._requests:
                raise ValueError(f"duplicate request id: {req.id}")
            self.model.register_prompt(req.prompt)
            prompt_ids = encode_prompt(req.prompt)
            # 预填在提交线程完成；纯确定性计算，与组批无关
            hidden, last = self.model.prefill(prompt_ids)
            req.rng = np.random.default_rng(req.seed)
            req.hidden = hidden
            req.next_input = last
            self._requests[req.id] = req
            self._queue.append(req.id)
            self._cv.notify_all()

    def request_cancel(self, request_id: str) -> bool:
        """提交取消请求。返回 True 表示本次调用受理了取消。

        已处于终态（completed/cancelled/failed）的请求无法再取消。
        排队中、在批、段尾等待资料的请求都可以取消；等待中的请求
        受理后立刻进入终态，并拒绝之后的任何补料。
        """
        with self._cv:
            req = self._requests.get(request_id)
            if req is None or req.status in (COMPLETED, CANCELLED, FAILED):
                return False
            if req.status == WAITING:
                # 等待中的取消立即受理：不经过轮次，且后续补料一律拒绝
                self._waiting.discard(request_id)
                req.status = CANCELLED
                req.stop_reason = "cancelled"
                req.waiting_segment = None
                self._cv.notify_all()
                return True
            self._cancel.add(request_id)
            self._cv.notify_all()
            return True

    def feed_material(self, request_id: str, segment: int, material: str) -> Request:
        """检索补料：把资料续写到指定段最后一个词元之后，并重新排队。

        - 仅当请求处于 waiting 且段号匹配当前等待段时受理；
          已用段号、过期段号或状态不符一律抛 :class:`EngineConflict`。
        - 资料编码在锁外完成（与提交预填同构，纯确定性计算）；
          只更新模型上下文（隐状态/下一输入），不动 RNG、不增删生成词元。
        - 处理失败（如资料无法编码为任何词元）时保持 waiting，
          可用原段号重试；成功后请求重新排队，沿用剩余词元预算与
          原 RNG 进度，每段至多成功补料一次。
        """
        with self._cv:
            req = self._requests.get(request_id)
            if req is None:
                raise KeyError(request_id)
            if req.status == COMPLETED:
                raise EngineConflict(
                    f"request already completed ({req.stop_reason}); segment {segment} expired"
                )
            if req.status == CANCELLED:
                raise EngineConflict("request already cancelled; continuation refused")
            if req.status == FAILED:
                raise EngineConflict("request already failed")
            if req.status != WAITING:
                raise EngineConflict(
                    f"request is {req.status}, not waiting for material at a segment end"
                )
            if req.waiting_segment is None or segment != req.waiting_segment:
                # 段号不匹配：未来段号或已过期段号（含已经补料成功的旧段）
                raise EngineConflict(
                    f"segment {segment} is stale or invalid; "
                    f"current waiting segment is {req.waiting_segment}"
                )
            if segment in req.fed_segments:
                raise EngineConflict(f"segment {segment} already fed once")
            # 再次校验资料可编码；锁外还会做一次权威校验
            if not tokenize_text(material):
                raise ValueError("material must contain at least one alphanumeric word")
            snapshot_hidden = req.hidden
            snapshot_last = req.next_input
            target_segment = req.waiting_segment

        # 锁外做确定性编码与上下文扩展（CPU 计算，不持锁）
        self.model.register_prompt(material)
        material_ids = encode_prompt(material)
        if not material_ids:
            # 处理失败：保持 waiting，客户端可用原段号重试
            raise ValueError("material must contain at least one alphanumeric word")
        new_hidden, new_next = self.model.extend_context(
            snapshot_hidden, snapshot_last, material_ids
        )

        with self._cv:
            # 重新取锁后复核状态，防止等待期间被取消
            req = self._requests[request_id]
            if req.status != WAITING or req.waiting_segment != target_segment:
                raise EngineConflict(
                    f"request state changed before material was applied "
                    f"(status={req.status}, waiting_segment={req.waiting_segment})"
                )
            if segment in req.fed_segments:
                raise EngineConflict(f"segment {segment} already fed once")
            # 提交：只更新模型上下文；RNG 与已生成词元保持不变
            req.hidden = new_hidden
            req.next_input = new_next
            req.fed_segments.add(target_segment)
            req.materials.append(
                {
                    "segment": target_segment,
                    "material": material,
                    "token_ids": list(material_ids),
                }
            )
            req.segments_completed += 1
            req.waiting_segment = None
            self._waiting.discard(request_id)
            req.status = QUEUED
            self._queue.append(request_id)
            self._cv.notify_all()
            return req

    def get(self, request_id: str) -> Request | None:
        with self._lock:
            return self._requests.get(request_id)

    def snapshot_ids(self) -> list[str]:
        with self._lock:
            return list(self._requests.keys())

    def recent_rounds(self, limit: int = 20) -> list[RoundRecord]:
        with self._lock:
            if limit <= 0:
                return list(self._round_log)
            return list(self._round_log)[-limit:]

    def reset_round_log(self) -> None:
        with self._lock:
            self._round_log.clear()

    def wait_terminal(self, request_id: str, timeout: float | None = None) -> Request | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                req = self._requests.get(request_id)
                if req is not None and req.status in (COMPLETED, CANCELLED, FAILED):
                    return req
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining == 0.0:
                    return req
                self._cv.wait(timeout=remaining)

    # ---------- 引擎主循环（单后台线程） ----------

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._active and not self._stopping:
                    # 等待资料的请求暂离批，不占用轮次；补料/取消会 notify 唤醒
                    self._cv.wait(timeout=self.poll_interval)
                if self._stopping and not self._active and not self._queue:
                    # 停机时仍在等待资料的请求直接置为失败终态，避免悬挂
                    for rid in list(self._waiting):
                        req = self._requests[rid]
                        req.status = FAILED
                        req.error = "engine stopped while waiting for material"
                        req.waiting_segment = None
                    self._waiting.clear()
                    self._cv.notify_all()
                    return
                self._admit_locked()
                active_ids = list(self._active)

            if not active_ids:
                continue

            try:
                self._run_round(active_ids)
            except Exception as exc:  # 防御：单轮异常不应杀死引擎线程
                with self._cv:
                    for rid in active_ids:
                        req = self._requests[rid]
                        if req.status not in (COMPLETED, CANCELLED, FAILED):
                            req.status = FAILED
                            req.error = repr(exc)
                    self._active = []
                    self._cv.notify_all()

    def _admit_locked(self) -> list[str]:
        """用排队请求把批补到固定容量，返回本轮新准入的请求 id。"""
        admitted: list[str] = []
        while len(self._active) < self.capacity and self._queue:
            rid = self._queue.popleft()
            req = self._requests[rid]
            if rid in self._cancel:
                # 排队期间已受理取消：不进批、不产生任何词元，直接终态
                self._cancel.discard(rid)
                req.status = CANCELLED
                req.stop_reason = "cancelled"
                continue
            req.status = RUNNING
            if req.started_round is None:
                req.started_round = self._round + 1  # 下一轮才首次执行；补料回批不覆盖
            self._active.append(rid)
            admitted.append(rid)
        return admitted

    def _run_round(self, active_ids: list[str]) -> None:
        with self._lock:
            reqs = [self._requests[rid] for rid in active_ids]
            token_in = np.asarray([r.next_input for r in reqs], dtype=np.int64)
            hidden_in = np.vstack([r.hidden for r in reqs])

        # 每轮全批仅一次 CPU 批量前向
        hidden_out, logits = self.model.batch_forward(token_in, hidden_in)
        probs = self.model.softmax(logits)

        sampled: dict[str, int] = {}
        for i, req in enumerate(reqs):
            # 各请求独立 RNG，仅按自身生成轮次消费随机数
            token_id = int(req.rng.choice(len(probs[i]), p=probs[i]))
            sampled[req.id] = token_id
            req.hidden = hidden_out[i]
            req.generated.append(token_id)
            req.next_input = token_id

        finished: dict[str, str] = {}
        waiting: dict[str, int] = {}
        with self._cv:
            self._round += 1
            round_no = self._round

            for req in reqs:
                token_id = sampled[req.id]
                if req.id in self._cancel:
                    # 取消优先受理：该轮已抽样的词元不计入结果
                    req.generated.pop()
                    req.status = CANCELLED
                    req.stop_reason = "cancelled"
                    finished[req.id] = "cancelled"
                elif token_id == EOS_ID:
                    req.status = COMPLETED
                    req.stop_reason = "eos"
                    finished[req.id] = "eos"
                elif req.n_generated >= req.max_tokens:
                    # 保留原总词元上限：段边界与总上限同时到达时按完成处理
                    req.status = COMPLETED
                    req.stop_reason = "max_tokens"
                    finished[req.id] = "max_tokens"
                elif (
                    req.segment_tokens is not None
                    and req.segment_budget_remaining() == 0
                ):
                    # 段尾且请求尚未结束：暂离批，等待检索资料。
                    # 排队请求可在本轮收尾立即补位（下一轮生效）。
                    next_segment = req.segments_completed + 1
                    req.status = WAITING
                    req.waiting_segment = next_segment
                    self._waiting.add(req.id)
                    waiting[req.id] = next_segment

            self._cancel.difference_update(finished.keys())
            survivors = [rid for rid in active_ids if rid not in finished and rid not in waiting]
            self._active = survivors
            # 下一轮立即补位（记录补位发生在哪一轮）
            admitted = self._admit_locked()

            self._round_log.append(
                RoundRecord(
                    round=round_no,
                    request_ids=list(active_ids),
                    sampled=sampled,
                    finished=finished,
                    admitted=admitted,
                    batch_size=len(active_ids),
                    waiting=waiting,
                )
            )
            self._cv.notify_all()
        if self.round_interval:
            time.sleep(self.round_interval)
