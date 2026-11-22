"""端到端核对脚本（不依赖 pytest，直接断言）。

覆盖：
1. 模型级：单次前向与批量前向逐位数值一致（独跑/组批等价的数学基础）。
2. 引擎级：相同 (prompt, seed, max_tokens) 在独跑与混合组批下词元序列完全一致，
   含 EOS 提前结束、max_tokens 上限两条路径。
3. 引擎级：中途取消后排队请求补位；取消一旦受理即为终态，不会再变 completed；
   被取消请求已抽样的当轮词元不计入结果。
4. HTTP 级：FastAPI 全接口冒烟（提交/查询/取消/轮次/404/409）。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.engine import (  # noqa: E402
    CANCELLED,
    COMPLETED,
    QUEUED,
    WAITING,
    EngineConflict,
    BatchEngine,
    Request,
)
from app.model import EOS_ID, TinyRNN, encode_prompt, tokenize_text  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  ok  {name} {detail}")


def solo_reference(model: TinyRNN, prompt: str, seed: int, max_tokens: int) -> tuple[list[int], str]:
    """完全独立的独跑参考实现：每请求单条前向 + 独立 RNG。

    前向显式以形状 (1, H) 走与引擎相同的批量 GEMM 内核，保证逐位结果一致；
    独跑与混合组批的差别仅在于批量维 B=1 还是 B=N。
    """
    rng = np.random.default_rng(seed)
    h, token_in = model.prefill(encode_prompt(prompt))
    h = h[None, :]
    out: list[int] = []
    for _ in range(max_tokens):
        h, logits = model.batch_forward(np.asarray([token_in], dtype=np.int64), h)
        probs = model.softmax(logits)[0]
        token_id = int(rng.choice(len(probs), p=probs))
        out.append(token_id)
        token_in = token_id
        if token_id == EOS_ID:
            return out, "eos"
    return out, "max_tokens"


def solo_reference_rag(
    model: TinyRNN,
    prompt: str,
    seed: int,
    max_tokens: int,
    segment_tokens: int,
    materials: dict[int, str],
) -> tuple[list[int], str]:
    """带检索补料的独跑参考实现。

    每段最多生成 segment_tokens 个词元；段尾若未结束则把该段资料经
    ``extend_context`` 续写到上下文（不消费 RNG、不计生成词元），
    再以剩余总预算和同一个 RNG 继续下一段。
    """
    rng = np.random.default_rng(seed)
    model.register_prompt(prompt)
    h, token_in = model.prefill(encode_prompt(prompt))
    h = h[None, :]
    out: list[int] = []
    segment = 0
    while len(out) < max_tokens:
        segment += 1
        budget = min(segment_tokens, max_tokens - len(out))
        for _ in range(budget):
            h, logits = model.batch_forward(np.asarray([token_in], dtype=np.int64), h)
            probs = model.softmax(logits)[0]
            token_id = int(rng.choice(len(probs), p=probs))
            out.append(token_id)
            token_in = token_id
            if token_id == EOS_ID:
                return out, "eos"
        if len(out) >= max_tokens:
            return out, "max_tokens"
        # 段尾补料：只更新上下文，RNG 与输出均不动
        material = materials[segment]
        model.register_prompt(material)
        mat_ids = encode_prompt(material)
        h2, token_in = model.extend_context(h[0], token_in, mat_ids)
        h = h2[None, :]
    return out, "max_tokens"


def drive_rag(
    engine: BatchEngine,
    rid: str,
    materials: dict[int, str],
    timeout: float = 20.0,
) -> Request:
    """轮询驱动一个分段请求：waiting 时按段号补料，直到终态。"""
    deadline = time.monotonic() + timeout
    last_waiting: int | None = None
    while time.monotonic() < deadline:
        req = engine.get(rid)
        if req.status in (COMPLETED, CANCELLED, "failed"):
            return req
        if req.status == WAITING:
            seg = req.waiting_segment
            assert seg is not None
            if seg != last_waiting:
                engine.feed_material(rid, seg, materials[seg])
                last_waiting = seg
        time.sleep(0.005)
    raise TimeoutError(f"request {rid} did not finish in {timeout}s")


def make_engine(capacity: int, round_interval: float = 0.0) -> tuple[TinyRNN, BatchEngine]:
    model = TinyRNN()
    engine = BatchEngine(
        model,
        capacity=capacity,
        poll_interval=0.005,
        round_interval=round_interval,
    )
    engine.start()
    return model, engine


def test_numerical_equivalence() -> None:
    print("[1] 单步前向 vs 批量前向 数值一致性")
    model = TinyRNN()
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 128, size=5).astype(np.int64)
    h = rng.standard_normal((5, 32)).astype(np.float32)
    hb, lb = model.batch_forward(ids, h)
    # GEMV 与 GEMM 内核累加顺序可能有末位浮点差异，用严容差核对数值等价；
    # 词元序列层面的严格一致性由后续引擎级测试保证。
    for i in range(5):
        hs = model._step_single(int(ids[i]), h[i])
        ls = hs @ model.w_hy + model.b_y
        check(f"hidden row {i} 数值等价", np.allclose(hs, hb[i], atol=1e-6), f"max|d|={np.abs(hs - hb[i]).max():.2e}")
        check(f"logits row {i} 数值等价", np.allclose(ls, lb[i], atol=1e-6), f"max|d|={np.abs(ls - lb[i]).max():.2e}")


def test_solo_vs_mixed(capacity: int, specs: list[tuple[str, int, int]]) -> None:
    print(f"[2] 独跑 vs 混合组批 (capacity={capacity}, n={len(specs)})")
    model = TinyRNN()
    refs = {}
    for prompt, seed, max_tokens in specs:
        toks, reason = solo_reference(model, prompt, seed, max_tokens)
        refs[(prompt, seed, max_tokens)] = (toks, reason)

    _, engine = make_engine(capacity)
    try:
        ids = []
        for i, (prompt, seed, max_tokens) in enumerate(specs):
            rid = f"r{i}"
            engine.submit(Request(id=rid, prompt=prompt, seed=seed, max_tokens=max_tokens))
            ids.append(rid)
        for rid in ids:
            req = engine.wait_terminal(rid, timeout=20)
            prompt, seed, max_tokens = specs[int(rid[1:])]
            ref_toks, ref_reason = refs[(prompt, seed, max_tokens)]
            check(
                f"{rid} 词元序列一致",
                req.generated == ref_toks,
                f"(n={req.n_generated}, ref_n={len(ref_toks)})",
            )
            check(f"{rid} 停止原因一致", req.stop_reason == ref_reason, f"({req.stop_reason})")
            check(f"{rid} 状态为完成", req.status == COMPLETED)
        # 所有轮次批大小不超过固定容量
        all_rounds = engine.recent_rounds(limit=0)
        check("所有轮次批大小不超过容量", all(r.batch_size <= capacity for r in all_rounds),
              f"(capacity={capacity}, rounds={len(all_rounds)})")
    finally:
        engine.stop()


def test_cancel_and_backfill() -> None:
    print("[3] 中途取消 + 排队补位")
    model, engine = make_engine(capacity=2, round_interval=0.05)
    try:
        long_specs = [("alpha bravo charlie", 101, 500), ("delta echo foxtrot", 202, 500)]
        for i, (p, s, m) in enumerate(long_specs):
            engine.submit(Request(id=f"L{i}", prompt=p, seed=s, max_tokens=m))
        # 排队请求（容量 2，须等空位）
        engine.submit(Request(id="W1", prompt="golf hotel india", seed=303, max_tokens=15))
        engine.submit(Request(id="W2", prompt="juliet kilo lima", seed=404, max_tokens=15))
        # 排队期间取消 W2：不应产生任何词元、不应进批
        check("排队请求取消被受理", engine.request_cancel("W2") is True)
        w2 = engine.wait_terminal("W2", timeout=5)
        check("W2 直接取消且零词元", w2.status == CANCELLED and w2.n_generated == 0)

        # 等 L0 跑几轮后中途取消（上限足够大，期间不会自然结束）
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            l0 = engine.get("L0")
            if l0.n_generated >= 5:
                break
            time.sleep(0.002)
        l0 = engine.get("L0")
        check("L0 已生成若干词元且仍在运行", l0.n_generated >= 5 and l0.status not in (COMPLETED, CANCELLED),
              f"(n={l0.n_generated}, status={l0.status})")
        check("L0 取消被受理", engine.request_cancel("L0") is True)
        l0 = engine.wait_terminal("L0", timeout=5)
        check("L0 终态为 cancelled", l0.status == CANCELLED)
        check("L0 停止原因为 cancelled", l0.stop_reason == "cancelled")
        # 再取消一次必须被拒绝，且状态永不回退
        check("对终态请求再次取消被拒绝", engine.request_cancel("L0") is False)

        # 取消后下一轮 W1 补位；W1 最终序列必须与独跑参考一致
        w1 = engine.wait_terminal("W1", timeout=20)
        ref_w1, reason_w1 = solo_reference(model, "golf hotel india", 303, 15)
        check("W1 补位后完成", w1.status == COMPLETED)
        check("W1 词元序列与独跑一致", w1.generated == ref_w1)
        check("W1 停止原因一致", w1.stop_reason == reason_w1)

        l1 = engine.wait_terminal("L1", timeout=20)
        ref_l1, reason_l1 = solo_reference(model, "delta echo foxtrot", 202, 500)
        check("L1 未受取消影响、序列与独跑一致", l1.generated == ref_l1)

        # 轮次日志可观测到补位：W1 在 L1 提前结束的同一轮收尾时被准入，下一轮运行
        rounds = engine.recent_rounds(limit=0)
        backfill = [r for r in rounds if "W1" in r.admitted]
        check("轮次日志记录了 W1 补位", len(backfill) == 1, f"(round={backfill[0].round if backfill else '-'})")
        bf_rec = backfill[0]
        check("补位轮有请求结束腾出容量", len(bf_rec.finished) >= 1, f"(finished={bf_rec.finished})")
        check("补位请求下一轮才首次运行", engine.get("W1").started_round == bf_rec.round + 1)
        cancel_round = next(r for r in rounds if r.finished.get("L0") == "cancelled")
        check("取消轮次中 L0 在批", "L0" in cancel_round.request_ids)
        # 取消受理轮抽样的词元不得出现在结果里
        check("取消轮抽样词元已被剔除", cancel_round.sampled["L0"] not in l0.generated)
        check("所有轮次批大小<=2", all(r.batch_size <= 2 for r in rounds))
        # L0 取消后空出的槽位没有新排队请求时，批自然收缩
        after = [r for r in rounds if r.round > cancel_round.round]
        check("取消之后无残留运行请求", all("L0" not in r.request_ids for r in after))
    finally:
        engine.stop()


def test_cancel_direct_backfill() -> None:
    print("[3b] 取消在批请求后排队者立即补位")
    model, engine = make_engine(capacity=2, round_interval=0.03)
    try:
        for rid, seed in (("A", 1), ("B", 2), ("C", 3)):
            engine.submit(Request(id=rid, prompt=f"prompt {rid}", seed=seed, max_tokens=500))
        time.sleep(0.2)
        check("C 初始排队", engine.get("C").status == "queued")
        check("取消 A 被受理", engine.request_cancel("A") is True)
        a = engine.wait_terminal("A", timeout=5)
        check("A 终态 cancelled", a.status == CANCELLED)
        rec = engine.recent_rounds(limit=0)
        cancel_round = next(r for r in rec if r.finished.get("A") == "cancelled")
        check("C 恰在取消轮的收尾被准入补位", "C" in cancel_round.admitted)
        check("C 下一轮首次运行", engine.get("C").started_round == cancel_round.round + 1)
        c = engine.wait_terminal("C", timeout=20)
        ref, reason = solo_reference(model, "prompt C", 3, 500)
        check("C 序列与独跑一致", c.generated == ref)
        check("C 停止原因一致", c.stop_reason == reason)
    finally:
        engine.stop()


def test_rag_solo_vs_mixed() -> None:
    print("[5] RAG 分段补料：独跑 vs 混合组批 词元逐位一致")
    prompt = "retrieval augmented generation demo"
    seed, max_tokens, seg_tokens = 777, 40, 8
    materials = {
        1: "source alpha evidence paper",
        2: "source bravo dataset tables",
        3: "source charlie appendix notes",
        4: "source delta summary quote",
        5: "source echo reference list",
    }
    ref_model = TinyRNN()
    ref_toks, ref_reason = solo_reference_rag(
        ref_model, prompt, seed, max_tokens, seg_tokens, materials
    )

    for capacity in (1, 4):
        model, engine = make_engine(capacity)
        try:
            rid = f"rag-cap{capacity}"
            engine.submit(
                Request(id=rid, prompt=prompt, seed=seed,
                        max_tokens=max_tokens, segment_tokens=seg_tokens)
            )
            req = drive_rag(engine, rid, materials)
            check(f"[cap={capacity}] 分段请求完成", req.status == COMPLETED, f"({req.status})")
            check(f"[cap={capacity}] 词元与 RAG 独跑参考一致",
                  req.generated == ref_toks, f"(n={req.n_generated}, ref_n={len(ref_toks)})")
            check(f"[cap={capacity}] 停止原因一致", req.stop_reason == ref_reason)
            check(f"[cap={capacity}] 生成数不超过总上限", req.n_generated <= max_tokens)
            check(f"[cap={capacity}] 每次补料只成功一次",
                  sorted(req.fed_segments) == sorted(m["segment"] for m in req.materials))
            check(f"[cap={capacity}] 补料段号连续",
                  sorted(req.fed_segments) == list(range(1, len(req.fed_segments) + 1)))
        finally:
            engine.stop()


def test_rag_waiting_and_backfill() -> None:
    print("[6] RAG 段尾等待期间其他请求照常推进并补位")
    model, engine = make_engine(capacity=2, round_interval=0.02)
    try:
        # R 分段很短，很快进入 waiting 并腾出槽位
        engine.submit(Request(id="R", prompt="rag waiting request", seed=11,
                              max_tokens=100, segment_tokens=3))
        engine.submit(Request(id="B", prompt="busy partner request", seed=22, max_tokens=40))
        engine.submit(Request(id="Q", prompt="queued backfiller", seed=33, max_tokens=12))

        # 等 R 进入 waiting
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("R").status != WAITING:
            time.sleep(0.005)
        r = engine.get("R")
        check("R 进入 waiting", r.status == WAITING)
        check("R 等待段号为 1", r.waiting_segment == 1)
        check("R 首段恰好生成 segment_tokens 个词元", r.n_generated == 3)
        check("R 等待时不在活动批", "R" not in engine._active)

        # 轮次日志记录等待事件，且同轮收尾完成补位
        rounds = engine.recent_rounds(limit=0)
        wait_round = next(rnd for rnd in rounds if rnd.waiting.get("R") == 1)
        check("等待轮记录了 R 的段号", wait_round.waiting == {"R": 1})
        check("等待轮批大小不超过容量", wait_round.batch_size <= 2)

        # 等待期间 B 继续推进；Q 在 R 腾槽后补位
        q = engine.wait_terminal("Q", timeout=20)
        ref_q, reason_q = solo_reference(model, "queued backfiller", 33, 12)
        check("等待期间 Q 补位并完成", q.status == COMPLETED)
        check("Q 序列与独跑一致", q.generated == ref_q)
        backfill_rounds = [rnd for rnd in rounds if "Q" in rnd.admitted]
        check("轮次日志记录 Q 补位", len(backfill_rounds) == 1)

        b = engine.wait_terminal("B", timeout=20)
        ref_b, reason_b = solo_reference(model, "busy partner request", 22, 40)
        check("B 未受 R 等待影响、序列与独跑一致", b.generated == ref_b)

        # 现在补料 R，它重新排队并跑完剩余预算（最多 34 段，备足资料）
        materials = {i: f"retrieved document number {i} evidence" for i in range(1, 40)}
        r = drive_rag(engine, "R", materials)
        ref_r, ref_reason_r = solo_reference_rag(
            TinyRNN(), "rag waiting request", 11, 100, 3, materials
        )
        check("R 补料后完成", r.status == COMPLETED)
        check("R 最终序列与 RAG 独跑一致", r.generated == ref_r)
        check("R 停止原因一致", r.stop_reason == ref_reason_r)
        check("R 总生成数不超过总上限", r.n_generated <= 100)
        check("started_round 保留首次运行轮次（补料回批不覆盖）",
              r.started_round is not None and r.started_round <= wait_round.round)
    finally:
        engine.stop()


def test_rag_conflicts() -> None:
    print("[7] RAG 补料冲突：段号过期/重复/状态不符 全部 409 语义")
    model, engine = make_engine(capacity=1)
    try:
        engine.submit(Request(id="C", prompt="conflict probe request", seed=5,
                              max_tokens=50, segment_tokens=4))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("C").status != WAITING:
            time.sleep(0.005)
        check("C 进入 waiting(段 1)", engine.get("C").status == WAITING
              and engine.get("C").waiting_segment == 1)

        # 错误段号：过期（0 不允许，Pydantic 层拦）/未来段号
        try:
            engine.feed_material("C", 2, "future segment material")
            raise AssertionError("未来段号应当冲突")
        except EngineConflict as exc:
            check("未来段号报冲突", "stale" in str(exc))

        # 正确段号成功补料
        req = engine.feed_material("C", 1, "good material doc one")
        check("补料成功后重新排队", req.status == QUEUED and req.waiting_segment is None)
        check("段 1 记入已补料集合", 1 in req.fed_segments)

        # 已用段号再次补料 -> 必为 409 冲突（具体消息随请求推进位置而变：
        # already fed / stale / 非 waiting，均属冲突，下面的过期段号另有确定性 stale 检查）
        try:
            engine.feed_material("C", 1, "duplicate segment material")
            raise AssertionError("已用段号应当冲突")
        except EngineConflict as exc:
            check("已用段号报冲突(409 语义)", True, str(exc))

        # 等它再次进入 waiting（段 2）
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("C").status != WAITING:
            time.sleep(0.005)
        check("C 再次 waiting(段 2)", engine.get("C").waiting_segment == 2)

        # 过期段号 1 现在必须冲突
        try:
            engine.feed_material("C", 1, "stale segment material")
            raise AssertionError("过期段号应当冲突")
        except EngineConflict as exc:
            check("过期段号报冲突", "stale" in str(exc))

        # 未知 id
        try:
            engine.feed_material("nope", 2, "ghost")
            raise AssertionError("未知 id 应抛 KeyError")
        except KeyError:
            check("未知 id 抛 KeyError（路由层映射 404）", True)

        # 对非分段请求补料 -> 冲突（永远不会 waiting）
        engine.submit(Request(id="P", prompt="plain no segment", seed=6, max_tokens=10))
        p = engine.wait_terminal("P", timeout=10)
        check("非分段请求正常完成", p.status == COMPLETED)
        try:
            engine.feed_material("P", 1, "late material")
            raise AssertionError("已完成请求补料应当冲突")
        except EngineConflict as exc:
            check("完成请求补料报冲突（段号已过期）", "completed" in str(exc))
    finally:
        engine.stop()


def test_rag_failure_retry() -> None:
    print("[8] RAG 资料处理失败保留 waiting，原段号可重试")
    model, engine = make_engine(capacity=1)
    try:
        engine.submit(Request(id="F", prompt="failure retry probe", seed=8,
                              max_tokens=30, segment_tokens=3))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("F").status != WAITING:
            time.sleep(0.005)
        check("F 进入 waiting(段 1)", engine.get("F").waiting_segment == 1)

        # 无法编码的资料（纯标点）：引擎层抛 ValueError，状态不变
        try:
            engine.feed_material("F", 1, "!!! ??? ---")
            raise AssertionError("空资料应当失败")
        except ValueError:
            pass
        f = engine.get("F")
        check("失败后仍是 waiting", f.status == WAITING)
        check("失败段号保持 1 可重试", f.waiting_segment == 1)
        check("失败不留补料记录", f.fed_segments == set() and f.materials == [])

        # 原段号重试成功
        f = engine.feed_material("F", 1, "valid retrieval result")
        check("原段号重试成功并重新排队", f.status == QUEUED and 1 in f.fed_segments)

        # 最终序列与“一次成功”的独跑参考完全一致（失败未污染上下文/RNG）
        materials = {i: f"valid retrieval result doc {i}" for i in range(1, 12)}
        materials[1] = "valid retrieval result"  # 首段与重试成功时完全一致
        f = drive_rag(engine, "F", materials)
        ref, reason = solo_reference_rag(
            TinyRNN(), "failure retry probe", 8, 30, 3, materials
        )
        check("重试后序列与无失败独跑一致", f.generated == ref)
        check("停止原因一致", f.stop_reason == reason)
    finally:
        engine.stop()


def test_rag_cancel_while_waiting() -> None:
    print("[9] RAG 等待中取消：受理后拒绝续写")
    model, engine = make_engine(capacity=1)
    try:
        engine.submit(Request(id="W", prompt="cancel while waiting", seed=9,
                              max_tokens=40, segment_tokens=2))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("W").status != WAITING:
            time.sleep(0.005)
        check("W 进入 waiting", engine.get("W").status == WAITING)

        check("等待中取消被受理", engine.request_cancel("W") is True)
        w = engine.wait_terminal("W", timeout=5)
        check("W 终态 cancelled", w.status == CANCELLED and w.stop_reason == "cancelled")
        check("取消后等待段号清空", w.waiting_segment is None)

        # 取消受理后拒绝续写
        try:
            engine.feed_material("W", 1, "too late material")
            raise AssertionError("取消后补料应当冲突")
        except EngineConflict as exc:
            check("取消后补料报冲突", "cancelled" in str(exc))
        # 重复取消也被拒绝
        check("重复取消被拒绝", engine.request_cancel("W") is False)
    finally:
        engine.stop()


def test_rag_budget_and_rng() -> None:
    print("[10] RAG 剩余预算与 RNG 进度跨段连续")
    model, engine = make_engine(capacity=1)
    try:
        # segment_tokens=6, max_tokens=15 -> 段长 6 + 6 + 3（末段受总预算截断）
        engine.submit(Request(id="G", prompt="budget rng continuity", seed=123,
                              max_tokens=15, segment_tokens=6))
        materials = {1: "doc one", 2: "doc two"}
        g = drive_rag(engine, "G", materials)
        check("总上限生效：恰好 15 个词元", g.n_generated == 15)
        check("停止原因为 max_tokens", g.stop_reason == "max_tokens")
        check("只补了两次料（末段跑完总上限不再等待）", g.fed_segments == {1, 2})
        check("段计数正确", g.segments_completed == 2)

        # RNG 进度连续：与不分段、无资料的同种子序列逐位一致
        # （补料不消费 RNG，抽取顺序只由生成轮次决定）
        plain_ref, plain_reason = solo_reference(TinyRNN(), "budget rng continuity", 123, 15)
        check("RNG 进度跨段连续（与无补料同种子序列一致）", g.generated == plain_ref)
        check("无补料参考同样命中总上限", plain_reason == "max_tokens")
    finally:
        engine.stop()


def test_rag_edge_cases() -> None:
    print("[10b] RAG 边界：段内 EOS、段长大于总上限、同段并发补料竞争")
    model = TinyRNN()
    # 找一个会在分段内提前遇到 EOS 的种子
    eos_seed = next(
        s for s in range(2000)
        if solo_reference(model, "eos inside segment", s, 30)[1] == "eos"
    )
    engine = make_engine(capacity=2)[1]
    try:
        # 1) 段内 EOS：不进入 waiting，直接完成，且不产生任何补料
        engine.submit(Request(id="E", prompt="eos inside segment", seed=eos_seed,
                              max_tokens=30, segment_tokens=10))
        e = engine.wait_terminal("E", timeout=15)
        ref_e, reason_e = solo_reference(model, "eos inside segment", eos_seed, 30)
        check("段内 EOS 直接完成", e.status == COMPLETED and e.stop_reason == "eos")
        check("EOS 序列与独跑一致", e.generated == ref_e)
        check("EOS 提前结束时无补料/无等待记录",
              e.fed_segments == set() and e.waiting_segment is None)

        # 2) segment_tokens > max_tokens：首段即被总上限截断，永不 waiting
        engine.submit(Request(id="T", prompt="segment larger than cap", seed=77,
                              max_tokens=4, segment_tokens=10))
        t = engine.wait_terminal("T", timeout=15)
        ref_t, reason_t = solo_reference(model, "segment larger than cap", 77, 4)
        check("段长大于总上限时按总上限完成",
              t.status == COMPLETED and t.n_generated == 4 and t.stop_reason == reason_t)
        check("截断请求序列与独跑一致", t.generated == ref_t)
        check("截断请求从未等待/补料", t.fed_segments == set())
    finally:
        engine.stop()

    # 3) 同段并发补料：只有一个成功，另一个必须 409
    engine = make_engine(capacity=1)[1]
    try:
        engine.submit(Request(id="X", prompt="concurrent feed race", seed=88,
                              max_tokens=20, segment_tokens=3))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and engine.get("X").status != WAITING:
            time.sleep(0.005)
        check("X 进入 waiting", engine.get("X").status == WAITING)

        import concurrent.futures

        outcomes: list[str] = []

        def feed(mat: str) -> str:
            try:
                engine.feed_material("X", 1, mat)
                return "ok"
            except EngineConflict:
                return "conflict"
            except ValueError:
                return "value"

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(feed, f"race material {i}") for i in range(2)]
            outcomes = [f.result(timeout=10) for f in futs]
        check("并发补料恰好一个成功", sorted(outcomes) == ["conflict", "ok"], str(outcomes))
        x = engine.get("X")
        check("段 1 只补成功一次", x.fed_segments == {1} and len(x.materials) == 1)

        # 竞争后请求仍可正常驱动到终态（段 1 已补，从段 2 开始）
        materials = {i: f"race followup doc {i}" for i in range(2, 10)}
        x = drive_rag(engine, "X", materials)
        check("竞争胜者之后请求正常完成", x.status == COMPLETED)
        check("段 1 资料为竞争胜者写入", x.materials[0]["segment"] == 1)
    finally:
        engine.stop()


def test_http_smoke(base_url: str) -> None:
    import httpx

    print(f"[4] HTTP 接口冒烟 ({base_url})")
    client = httpx.Client(base_url=base_url, timeout=10)
    check("health", client.get("/health").json()["status"] == "ok")

    # 容量 4：提交 5 个请求，必有排队；混入取消
    specs = [
        ("the quick brown fox", 11, 20),
        ("hello deterministic world", 22, 25),
        ("numpy batching engine", 33, 30),
        ("random seed reproducibility", 44, 18),
        ("queued request waits", 55, 12),
    ]
    created = []
    for prompt, seed, mt in specs:
        r = client.post("/requests", json={"prompt": prompt, "seed": seed, "max_tokens": mt})
        check(f"提交 {seed}", r.status_code == 202)
        created.append(r.json())

    # 404
    check("未知 id 返回 404", client.get("/requests/nope").status_code == 404)
    check("取消未知 id 返回 404", client.post("/requests/nope/cancel").status_code == 404)
    # 入参校验
    check("纯标点 prompt 返回 422",
          client.post("/requests", json={"prompt": "!!!", "seed": 1, "max_tokens": 5}).status_code == 422)
    check("max_tokens 超上限返回 422",
          client.post("/requests", json={"prompt": "valid prompt", "seed": 1, "max_tokens": 999}).status_code == 422)

    # 取消最后一个（可能在排队或在批）
    target = created[-1]["id"]
    r = client.post(f"/requests/{target}/cancel")
    check("取消返回 200 且状态 cancelled", r.status_code == 200 and r.json()["status"] == CANCELLED)
    r2 = client.post(f"/requests/{target}/cancel")
    check("重复取消返回 409", r2.status_code == 409)
    detail = client.get(f"/requests/{target}").json()
    check("取消后查询仍为终态", detail["status"] == CANCELLED)

    # 等其余请求完成
    model = TinyRNN()
    for body in created[:-1]:
        rid = body["id"]
        for _ in range(200):
            d = client.get(f"/requests/{rid}").json()
            if d["status"] == COMPLETED:
                break
            time.sleep(0.05)
        check(f"{rid} 已完成", d["status"] == COMPLETED, d.get("stop_reason", ""))
        ref, reason = solo_reference(model, body["prompt"], body["seed"], body["max_tokens"])
        check(f"{rid} HTTP 结果与独跑参考一致", d["generated_token_ids"] == ref)
        check(f"{rid} 停止原因一致", d["stop_reason"] == reason)

    # 列表与轮次接口（按 id 核对，避免依赖服务的历史请求累积状态）
    listing = client.get("/requests").json()
    listed_ids = {item["id"] for item in listing}
    check("列表包含本次全部 5 个请求", all(body["id"] in listed_ids for body in created))
    check("列表项含分段字段回显", all("segment_tokens" in item for item in listing))
    rounds = client.get("/rounds?limit=50").json()
    check("轮次接口非空", len(rounds) > 0)
    check("轮次批大小不超过容量 4", all(r["batch_size"] <= 4 for r in rounds))
    check("每轮都有请求明细", all(len(r["request_ids"]) == r["batch_size"] for r in rounds))
    client.close()


def _http_wait_status(client, rid: str, targets: set[str], timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    d: dict = {}
    while time.monotonic() < deadline:
        d = client.get(f"/requests/{rid}").json()
        if d["status"] in targets:
            return d
        time.sleep(0.03)
    raise TimeoutError(f"{rid} 未进入 {targets}，当前 {d.get('status')}")


def test_http_rag(base_url: str) -> None:
    import concurrent.futures

    import httpx

    print(f"[11] HTTP RAG 分段补料/并发补料/排队补位 ({base_url})")
    client = httpx.Client(base_url=base_url, timeout=10)
    model = TinyRNN()

    # 两个分段请求 + 一个普通请求，制造并发补料与排队补位
    specs = [
        ("http rag alpha", 901, 30, 5, {1: "alpha doc one", 2: "alpha doc two",
                                        3: "alpha doc three", 4: "alpha doc four",
                                        5: "alpha doc five", 6: "alpha doc six"}),
        ("http rag bravo", 902, 24, 4, {1: "bravo doc one", 2: "bravo doc two",
                                        3: "bravo doc three", 4: "bravo doc four",
                                        5: "bravo doc five", 6: "bravo doc six"}),
    ]
    rag_ids = []
    for prompt, seed, mt, seg, _ in specs:
        r = client.post("/requests", json={
            "prompt": prompt, "seed": seed, "max_tokens": mt, "segment_tokens": seg,
        })
        check(f"分段请求提交 {seed}", r.status_code == 202)
        body = r.json()
        check("回显 segment_tokens", body["segment_tokens"] == seg)
        check("初始 waiting_segment 为空", body["waiting_segment"] is None)
        rag_ids.append(body["id"])

    # 普通请求参与组批/补位
    plain = client.post("/requests", json={
        "prompt": "plain concurrent request", "seed": 903, "max_tokens": 20,
    }).json()

    # 并发驱动两个 RAG 请求：线程各自轮询，waiting 即补料
    def drive(rid: str, materials: dict[int, str]) -> dict:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            d = client.get(f"/requests/{rid}").json()
            if d["status"] in (COMPLETED, CANCELLED, "failed"):
                return d
            if d["status"] == WAITING:
                seg = d["waiting_segment"]
                rr = client.post(f"/requests/{rid}/material",
                                 json={"segment": seg, "material": materials[seg]})
                assert rr.status_code == 202, (rr.status_code, rr.text)
                nd = rr.json()
                assert nd["status"] == QUEUED and nd["waiting_segment"] is None
            time.sleep(0.01)
        raise TimeoutError(rid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(drive, rid, specs[i][4]) for i, rid in enumerate(rag_ids)]
        results = [f.result(timeout=40) for f in futs]

    for i, d in enumerate(results):
        prompt, seed, mt, seg, materials = specs[i]
        check(f"RAG {seed} 完成", d["status"] == COMPLETED, d.get("stop_reason", ""))
        ref, reason = solo_reference_rag(model, prompt, seed, mt, seg, materials)
        check(f"RAG {seed} 词元与独跑参考一致", d["generated_token_ids"] == ref)
        check(f"RAG {seed} 停止原因一致", d["stop_reason"] == reason)
        check(f"RAG {seed} 补料留痕齐全",
              [m["segment"] for m in d["materials"]] == d["fed_segments"])

    # 普通请求不受并发补料影响
    pd = _http_wait_status(client, plain["id"], {COMPLETED, CANCELLED})
    ref_p, reason_p = solo_reference(model, "plain concurrent request", 903, 20)
    check("普通请求序列与独跑一致", pd["generated_token_ids"] == ref_p)
    check("普通请求停止原因一致", pd["stop_reason"] == reason_p)

    # ---- 冲突与失败的 HTTP 语义 ----
    c = client.post("/requests", json={
        "prompt": "http conflict rag", "seed": 904, "max_tokens": 20, "segment_tokens": 4,
    }).json()
    cid = c["id"]
    d = _http_wait_status(client, cid, {WAITING})
    check("详情暴露等待段号", d["waiting_segment"] == 1 and d["segments_completed"] == 0)

    r = client.post(f"/requests/{cid}/material", json={"segment": 9, "material": "wrong seg"})
    check("错误段号返回 409", r.status_code == 409)
    r = client.post(f"/requests/{cid}/material", json={"segment": 1, "material": "!!!"})
    check("空资料返回 422 且保持 waiting", r.status_code == 422
          and client.get(f"/requests/{cid}").json()["status"] == WAITING)
    r = client.post(f"/requests/{cid}/material", json={"segment": 1, "material": "real doc"})
    check("原段号补料成功 202", r.status_code == 202 and r.json()["status"] == QUEUED)
    r = client.post(f"/requests/{cid}/material", json={"segment": 1, "material": "again"})
    check("已用段号返回 409", r.status_code == 409)
    r = client.post("/requests/nope/material", json={"segment": 1, "material": "x"})
    check("未知 id 补料返回 404", r.status_code == 404)

    # 等待中取消 -> 再补料被拒
    w = client.post("/requests", json={
        "prompt": "http cancel rag", "seed": 905, "max_tokens": 20, "segment_tokens": 3,
    }).json()
    _http_wait_status(client, w["id"], {WAITING})
    check("等待中取消 200", client.post(f"/requests/{w['id']}/cancel").status_code == 200)
    r = client.post(f"/requests/{w['id']}/material", json={"segment": 1, "material": "late"})
    check("取消后补料返回 409", r.status_code == 409)

    # 轮次日志含 waiting 字段
    rounds = client.get("/rounds?limit=100").json()
    check("轮次视图含 waiting 字段", all("waiting" in r for r in rounds))
    check("至少一轮记录了段尾等待", any(r["waiting"] for r in rounds))
    client.close()


def main() -> None:
    test_numerical_equivalence()

    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
    rng = np.random.default_rng(999)
    specs = []
    for i in range(12):
        n_words = int(rng.integers(1, 6))
        prompt = " ".join(rng.choice(words, size=n_words))
        specs.append((prompt, int(rng.integers(0, 10_000)), int(rng.integers(1, 35))))
    # 加入两个短上限，覆盖 max_tokens 路径
    specs.append(("alpha bravo", 4242, 3))
    specs.append(("echo", 777, 1))
    # 扫描种子，构造一个必然在中途遇到 EOS 的用例（覆盖 eos 停止路径）
    probe_model = TinyRNN()
    eos_seed = next(
        s for s in range(1000)
        if solo_reference(probe_model, "eos probe sentence", s, 60)[1] == "eos"
    )
    specs.append(("eos probe sentence", eos_seed, 60))

    test_solo_vs_mixed(1, specs)   # 纯独跑（容量 1）
    test_solo_vs_mixed(4, specs)   # 混合组批
    test_solo_vs_mixed(7, specs)   # 容量大于请求数

    test_cancel_and_backfill()
    test_cancel_direct_backfill()

    # RAG 检索补料（引擎级）
    test_rag_solo_vs_mixed()
    test_rag_waiting_and_backfill()
    test_rag_conflicts()
    test_rag_failure_retry()
    test_rag_cancel_while_waiting()
    test_rag_budget_and_rng()
    test_rag_edge_cases()

    base_url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL")
    if base_url:
        test_http_smoke(base_url)
        test_http_rag(base_url)
    else:
        print("[4]/[11] 跳过 HTTP 冒烟（未传入 BASE_URL）")

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
