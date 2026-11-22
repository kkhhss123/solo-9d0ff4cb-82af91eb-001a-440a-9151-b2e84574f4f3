# 连续组批 NumPy 小模型推理服务（支持检索补料）

一个用 FastAPI + 纯 NumPy 实现的固定批容量连续组批（continuous batching）推理服务。
推理工程师可以提交 `(prompt, seed, max_tokens)`，复现异常续写、查询结果或取消请求，
并通过 `/rounds` 查看近期每一轮批里有哪些请求。

提交时可选 `segment_tokens` 开启**分段续写 + 检索补料（RAG）**：每生成到段尾，
请求进入 `waiting` 并在详情里暴露等待资料的段号；客户端凭段号把检索到的资料
续写到本段最后一个词元之后，资料只更新模型上下文，请求重新排队继续下一段，
沿用剩余词元预算与原 RNG 进度。

## 目录结构

```
app/
  model.py    # 纯 NumPy 单隐藏层 tanh RNN（固定权重、128 词表、EOS 词元、资料续写 extend_context）
  engine.py   # 后台调度线程：固定容量组批、一轮一次批量前向、补位/取消/段尾等待与补料
  main.py     # FastAPI 路由（含 /requests/{id}/material 补料端点）
scripts/
  verify.py   # 数值等价/独跑对比/取消补位/RAG 补料/HTTP 冒烟 核对脚本（280+ 项断言）
  demo.sh     # 端到端手工演示（普通流程 + 检索补料 + 冲突语义）
```

## 启动

```bash
docker compose up --build
# 浏览器打开交互文档（可直接在 /docs 上演示分段提交与补料）
open http://localhost:8000/docs
```

无 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

环境变量：`BATCH_CAPACITY`（默认 4）、`ROUND_INTERVAL`（每轮间隔秒，默认 0）。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/requests` | 提交 `{prompt, seed, max_tokens, segment_tokens?}`，返回请求 id 与初始状态（202） |
| GET | `/requests` | 全部请求摘要 |
| GET | `/requests/{id}` | 单个请求详情（状态、词元、停止原因、`waiting_segment`、补料留痕等） |
| POST | `/requests/{id}/cancel` | 取消；终态请求返回 409，未知 id 返回 404 |
| POST | `/requests/{id}/material` | 检索补料 `{segment, material}`（202）；段号冲突 409、空资料 422、未知 id 404 |
| GET | `/rounds?limit=20` | 近期每轮：在批请求、抽样词元、结束/取消、补位、段尾等待 |
| GET | `/health` | 健康检查 |

## 关键语义

### 连续组批基线

- **一轮一次批量前向**：调度线程每轮把当前在批请求组装成 `(B, H)` 张量，
  对整批只调用一次 `TinyRNN.batch_forward`（两次 NumPy GEMM + softmax），
  再逐请求用各自独立的 `np.random.default_rng(seed)` 抽样。
- **独跑 == 混合组批**：模型权重由固定种子初始化，与请求种子隔离；每个请求
  的 RNG 只按自身生成轮次推进，GEMM 逐行计算不依赖同批其他行。因此相同
  `(prompt, seed, max_tokens)` 在容量 1 独跑、容量 N 混合组批、取消补位后
  产生完全相同的词元序列（由 `scripts/verify.py` 实测）。
- **固定容量与补位**：请求因 EOS、达到 `max_tokens`、被取消或进入段尾等待而
  离开批时，在该轮收尾立即从排队队列补位，下一轮生效；批大小永不超过
  `BATCH_CAPACITY`。
- **取消即终态**：取消只在轮次边界受理（等待中的取消立即受理）。排队中被
  取消的请求不进批、零词元；在批请求取消轮已抽样的词元会被剔除，状态直接置
  为 `cancelled`，此后任何取消/补料都返回 409，状态不可能再回到 `completed`。

### 检索补料（RAG 分段续写）

- **分段提交**：`POST /requests` 带 `segment_tokens`（每段生成词元数）。
  请求每生成到段尾且尚未结束（未遇 EOS、未达 `max_tokens`）即进入 `waiting`，
  详情中 `waiting_segment` 给出 1 起的等待段号；请求暂离批，排队请求在同一轮
  收尾立即补位，**处理资料期间其他请求照常推进轮次**。
- **补料端点**：`POST /requests/{id}/material` 携带 `{segment, material}`。
  资料经与预填同构的 `TinyRNN.extend_context` 接在本段最后一个词元之后，
  **只更新模型上下文（隐状态/下一输入），不消费 RNG、不增删生成词元、不计入
  总词元上限**；成功后请求回到 `queued` 重新排队，下一轮进批。
- **预算与 RNG 连续**：续写沿用剩余的 `max_tokens` 预算和原 RNG 的随机数进度，
  因此同一组输入与补料，在独跑与混合组批（含等待/补位交错）下词元逐位一致。
- **每段只补一次 + 冲突**：每个段号只允许补料成功一次，记入 `fed_segments`。
  已用段号、过期/未来段号或请求不在 `waiting` 一律返回 **409**；未知 id 为 404。
- **失败可重试**：资料无法编码出任何词元（纯标点）返回 **422**，请求保留
  `waiting` 与原段号，可用原段号重试；失败不污染上下文，重试后结果与一次成功
  完全一致。
- **等待中可取消**：`waiting` 状态下调用取消立即受理为终态 `cancelled`，
  此后补料一律 409 拒绝。
- **总上限/EOS 优先**：段边界与 `max_tokens` 同时到达时按完成处理（`max_tokens`），
  末段可能短于 `segment_tokens`；EOS 随时提前结束，规则与不分段时完全一致。
- **每轮仍只做一次批量前向**：资料的上下文扩展在请求线程上以单条确定性前向
  完成，不进入引擎轮次、不触发额外批量前向。

## 核对

```bash
# 引擎级（无需起服务）：含 RAG 独跑等价、等待补位、冲突、失败重试、等待取消、预算/RNG 连续
python scripts/verify.py
# 含 HTTP 冒烟与并发补料（先启动服务）
python scripts/verify.py http://127.0.0.1:8000
# 手工端到端演示
bash scripts/demo.sh
```
