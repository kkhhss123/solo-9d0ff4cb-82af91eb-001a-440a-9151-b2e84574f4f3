#!/usr/bin/env bash
# 端到端手工演示：提交 -> 轮询 -> 取消 -> 查看轮次
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8000}"

submit() {
  curl -s -X POST "$BASE/requests" -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$1\",\"seed\":$2,\"max_tokens\":$3}" \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])'
}

echo "== 提交两个长请求（占满容量 4 中的 2 槽）和一个排队请求 =="
A=$(submit "alpha bravo charlie delta" 101 300)
B=$(submit "echo foxtrot golf hotel" 202 300)
C=$(submit "india juliet kilo lima" 303 20)
echo "A=$A B=$B C=$C"

echo "== 立即取消 A =="
curl -s -X POST "$BASE/requests/$A/cancel"; echo

echo "== 等待 B/C 结束 =="
for id in "$B" "$C"; do
  for _ in $(seq 1 100); do
    st=$(curl -s "$BASE/requests/$id" | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])')
    [ "$st" = "completed" ] || [ "$st" = "cancelled" ] && break
    sleep 0.2
  done
  echo "$id -> $st"
done

echo "== A 的终态（应为 cancelled，重复取消返回 409） =="
curl -s "$BASE/requests/$A" | python3 -m json.tool | grep -E 'status|stop_reason|n_generated'
curl -s -o /dev/null -w '重复取消 HTTP %{http_code}\n' -X POST "$BASE/requests/$A/cancel"

echo "== 最近 5 轮组批情况 =="
curl -s "$BASE/rounds?limit=5" | python3 -m json.tool
