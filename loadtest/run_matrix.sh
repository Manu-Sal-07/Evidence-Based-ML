#!/usr/bin/env bash
# The week-12 load-test matrix: 10/50/100/250 concurrent users.
#
# Captures BOTH sides of every number, which is the point:
#
#   * client-side  — what Locust measured, i.e. what a caller experiences
#   * server-side  — what `http_request_duration_seconds` recorded inside the
#                    API process, read back out of Prometheus
#
# A gap between the two is not noise, it is the finding: it localises the
# latency to the network/connection layer rather than to request handling,
# and no single-sided load test can tell those apart. `CLAUDE.md` §4.5 wants
# a bottleneck named with evidence; this is how the evidence gets collected.
#
#   bash loadtest/run_matrix.sh
#
# Prerequisites: the dev stack is up (`docker compose up -d`), the API is
# running on :8000, and Prometheus is scraping it.

set -euo pipefail

API="${API:-http://localhost:8000}"
PROM="${PROM:-http://localhost:9090}"
RUNTIME="${RUNTIME:-2m}"
OUT="${OUT:-loadtest/results}"

mkdir -p "$OUT"

# CPU and RSS come from the OS, not from `/metrics`, and that is not a
# preference — `prometheus_client`'s `ProcessCollector` reads `/proc`, which
# does not exist on Windows, so `process_cpu_seconds_total` and
# `process_resident_memory_bytes` are simply absent on this host. Sampling
# the process directly is what makes `CONTEXT.md` §68's "measure CPU and
# Memory" answerable here instead of reported as "n/a".
API_PID="$(netstat -ano | grep ':8000 ' | grep LISTENING | awk '{print $NF}' | head -1)"
[ -n "$API_PID" ] || { echo "no process listening on :8000 — start the API first" >&2; exit 1; }
echo "sampling API pid ${API_PID}"

proc_cpu() {
  powershell -NoProfile -Command "(Get-Process -Id ${API_PID}).CPU" 2>/dev/null | tr -d '\r'
}
proc_rss_mb() {
  powershell -NoProfile -Command "[math]::Round((Get-Process -Id ${API_PID}).WorkingSet64/1MB)" 2>/dev/null | tr -d '\r'
}

# Evaluated at the end of each run, over a window that covers it.
prom() {
  local query="$1" ts="$2"
  curl -s -G "$PROM/api/v1/query" --data-urlencode "query=$query" --data-urlencode "time=$ts" \
    | python -c "import json,sys; r=json.load(sys.stdin)['data']['result']; print(r[0]['value'][1] if r else 'n/a')"
}

echo "level,client_p50_ms,client_p95_ms,client_p99_ms,client_rps,client_fail_pct,server_p50_ms,server_p95_ms,server_p99_ms,cpu_seconds,max_rss_mb" \
  > "$OUT/summary.csv"

for USERS in 10 50 100 250; do
  echo ""
  echo "=================== ${USERS} users ==================="

  # Spawn over ~10s regardless of level: a 250-user thundering herd would
  # measure connection-establishment burst, not steady-state read latency.
  SPAWN=$(python -c "print(max(1, ${USERS}//10))")

  CPU_BEFORE=$(proc_cpu)

  uv run locust -f loadtest/locustfile.py --host "$API" \
    --users "$USERS" --spawn-rate "$SPAWN" --run-time "$RUNTIME" \
    --headless --only-summary --csv "$OUT/u${USERS}" \
    > "$OUT/u${USERS}.log" 2>&1 || true

  END_TS=$(python -c "import time; print(time.time())")
  CPU_AFTER=$(proc_cpu)
  # Sampled immediately after the run rather than as a true peak: the
  # process is still holding whatever the run made it allocate, and a
  # polling loop for a max would add a sampler thread to the thing being
  # measured. Stated here so the number is read as what it is.
  RSS_MB=$(proc_rss_mb)

  # Client side, straight out of Locust's own CSV (row: Aggregated).
  read -r C_P50 C_P95 C_P99 C_RPS C_FAILPCT <<<"$(python - "$OUT/u${USERS}_stats.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as fh:
    for row in csv.DictReader(fh):
        if row["Name"] == "Aggregated":
            total = float(row["Request Count"]) or 1.0
            print(row["50%"], row["95%"], row["99%"],
                  f'{float(row["Requests/s"]):.1f}',
                  f'{100.0 * float(row["Failure Count"]) / total:.2f}')
            break
PY
)"

  # Server side, from the histogram the API records about itself.
  S_P50=$(prom "histogram_quantile(0.50, sum by (le) (rate(http_request_duration_seconds_bucket{path=~\"/api/v1/projects|/api/v1/auth/me\"}[${RUNTIME}])))" "$END_TS")
  S_P95=$(prom "histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{path=~\"/api/v1/projects|/api/v1/auth/me\"}[${RUNTIME}])))" "$END_TS")
  S_P99=$(prom "histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket{path=~\"/api/v1/projects|/api/v1/auth/me\"}[${RUNTIME}])))" "$END_TS")
  python - "$USERS" "$C_P50" "$C_P95" "$C_P99" "$C_RPS" "$C_FAILPCT" \
           "$S_P50" "$S_P95" "$S_P99" "$CPU_BEFORE" "$CPU_AFTER" "$RSS_MB" <<'PY' >> "$OUT/summary.csv"
import sys
u, cp50, cp95, cp99, crps, cfail, sp50, sp95, sp99, cpu0, cpu1, rss = sys.argv[1:]
def ms(v):
    try: return f"{float(v) * 1000:.1f}"
    except (ValueError, TypeError): return "n/a"
def delta(a, b):
    try: return f"{float(b) - float(a):.1f}"
    except (ValueError, TypeError): return "n/a"
print(f"{u},{cp50},{cp95},{cp99},{crps},{cfail},{ms(sp50)},{ms(sp95)},{ms(sp99)},{delta(cpu0, cpu1)},{rss}")
PY

  tail -1 "$OUT/summary.csv"

  # The auth limiter is 10 requests/minute/IP and each run provisions 8.
  # A gap here is what keeps the next run's setup inside that budget.
  if [ "$USERS" != "250" ]; then
    echo "--- cooling down 65s for the auth rate-limit window ---"
    sleep 65
  fi
done

echo ""
echo "=================== summary ==================="
cat "$OUT/summary.csv"
