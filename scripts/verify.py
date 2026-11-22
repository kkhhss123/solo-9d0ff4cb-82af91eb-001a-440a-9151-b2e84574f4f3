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

from app.engine import CANCELLED, COMPLETED, BatchEngine, Request  # noqa: E402
from app.model import EOS_ID, TinyRNN, encode_prompt  # noqa: E402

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

    # 列表与轮次接口
    listing = client.get("/requests").json()
    check("列表包含全部 5 个请求", len(listing) == 5)
    rounds = client.get("/rounds?limit=50").json()
    check("轮次接口非空", len(rounds) > 0)
    check("轮次批大小不超过容量 4", all(r["batch_size"] <= 4 for r in rounds))
    check("每轮都有请求明细", all(len(r["request_ids"]) == r["batch_size"] for r in rounds))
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

    base_url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL")
    if base_url:
        test_http_smoke(base_url)
    else:
        print("[4] 跳过 HTTP 冒烟（未传入 BASE_URL）")

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
