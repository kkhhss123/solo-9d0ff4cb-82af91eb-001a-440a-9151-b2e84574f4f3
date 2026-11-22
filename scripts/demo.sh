#!/usr/bin/env bash
# 端到端手工演示：
#   普通流程：提交 -> 轮询 -> 取消 -> 查看轮次
#   检索补料：分段提交 -> 段尾 waiting（暴露段号）-> 补料重新排队 -> 完成
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8000}"

submit() {
  curl -s -X POST "$BASE/requests" -H 'Content-Type: application/json' \
    -d "$1" \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])'
}

detail() {
  curl -s "$BASE/requests/$1" | python3 -m json.tool
}

wait_status() {
  local id="$1" target="$2"
  for _ in $(seq 1 200); do
    st=$(curl -s "$BASE/requests/$id" | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])')
    [ "$st" = "$target" ] && { echo "$st"; return 0; }
    case "$st" in completed|cancelled|failed) echo "$st"; return 0;; esac
    sleep 0.1
  done
  echo "timeout"; return 1
}

echo "== 普通流程：提交两个长请求（占满容量 4 中的 2 槽）和一个排队请求 =="
A=$(submit '{"prompt":"alpha bravo charlie delta","seed":101,"max_tokens":300}')
B=$(submit '{"prompt":"echo foxtrot golf hotel","seed":202,"max_tokens":300}')
C=$(submit '{"prompt":"india juliet kilo lima","seed":303,"max_tokens":20}')
echo "A=$A B=$B C=$C"

echo "== 立即取消 A =="
curl -s -X POST "$BASE/requests/$A/cancel"; echo

echo "== 等待 B/C 结束 =="
for id in "$B" "$C"; do
  echo "$id -> $(wait_status "$id" completed)"
done

echo "== A 的终态（应为 cancelled，重复取消返回 409） =="
detail "$A" | grep -E 'status|stop_reason|n_generated'
curl -s -o /dev/null -w '重复取消 HTTP %{http_code}\n' -X POST "$BASE/requests/$A/cancel"

echo
echo "== 检索补料流程：分段请求（每段 4 词元，总上限 14） =="
R=$(submit '{"prompt":"retrieval augmented generation","seed":777,"max_tokens":14,"segment_tokens":4}')
echo "R=$R"

seg=0
while :; do
  st=$(wait_status "$R" waiting)
  if [ "$st" != "waiting" ]; then
    echo "R 终态：$st"
    break
  fi
  seg=$(curl -s "$BASE/requests/$R" | python3 -c 'import sys,json;print(json.load(sys.stdin)["waiting_segment"])')
  echo "-- 段尾：R 进入 waiting，等待段号 $seg，详情含 waiting_segment=$seg"
  code=$(curl -s -o /tmp/rag_resp.json -w '%{http_code}' -X POST "$BASE/requests/$R/material" \
    -H 'Content-Type: application/json' \
    -d "{\"segment\":$seg,\"material\":\"retrieved evidence document $seg\"}")
  echo "-- 补料段 $seg -> HTTP $code，状态=$(python3 -c 'import json;print(json.load(open("/tmp/rag_resp.json"))["status"])')"
done

echo "== R 最终详情（状态/停止原因/补料留痕） =="
detail "$R" | grep -E 'status|stop_reason|n_generated|segments_completed|fed_segments|waiting_segment'

echo "== 补料冲突演示：错误段号返回 409 =="
S=$(submit '{"prompt":"conflict demo request","seed":888,"max_tokens":10,"segment_tokens":2}')
wait_status "$S" waiting >/dev/null
curl -s -o /dev/null -w '错误段号补料 HTTP %{http_code}\n' -X POST "$BASE/requests/$S/material" \
  -H 'Content-Type: application/json' -d '{"segment":99,"material":"wrong segment"}'
curl -s -o /dev/null -w '空资料补料 HTTP %{http_code}（保持 waiting 可重试）\n' \
  -X POST "$BASE/requests/$S/material" -H 'Content-Type: application/json' \
  -d '{"segment":1,"material":"!!!"}'
curl -s -X POST "$BASE/requests/$S/cancel" >/dev/null
curl -s -o /dev/null -w '取消后补料 HTTP %{http_code}\n' -X POST "$BASE/requests/$S/material" \
  -H 'Content-Type: application/json' -d '{"segment":1,"material":"too late"}'

echo
echo "== 最近 8 轮组批情况（含 waiting 段尾记录） =="
curl -s "$BASE/rounds?limit=8" | python3 -m json.tool
