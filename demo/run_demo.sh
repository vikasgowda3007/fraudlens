#!/usr/bin/env bash
# FraudLens live demo (Part B). Start the server first:
#   . .venv/bin/activate && uvicorn fraudlens.api.app:app --port 8000
# then run: bash demo/run_demo.sh   (dashboard: http://127.0.0.1:8000/)
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000}
post() { curl -s -X POST "$URL$1" -H 'content-type: application/json' -d "$2"; }
show() { python3 -c 'import json,sys; d=json.load(sys.stdin); [print(f"  {k}: {d[k]}") for k in ("risk_score","risk_band","flagged","score_components","phishing_context","drivers","rationale","account_pseudonym","model_source","latency_ms") if k in d]'; }

curl -s "$URL/health"; echo
echo "== Case A: full-balance TRANSFER at 3 a.m. + phishing SMS"
A=$(post /score '{"step":4,"type":"TRANSFER","amount":181000,"nameOrig":"C123456789","oldbalanceOrg":181000,"newbalanceOrig":0,"nameDest":"C987654321","oldbalanceDest":0,"newbalanceDest":0,"message":"URGENT: your account is locked. Verify your password and OTP at http://secure-bank.example.com"}')
echo "$A" | show
echo "== Case B: ordinary merchant PAYMENT"
post /score '{"step":300,"type":"PAYMENT","amount":80,"nameOrig":"C111111111","oldbalanceOrg":5000,"newbalanceOrig":4920,"nameDest":"M222222222","oldbalanceDest":0,"newbalanceDest":0}' | show
echo "== Case C: legitimate full-balance daytime CASH_OUT"
post /score '{"step":134,"type":"CASH_OUT","amount":2400,"nameOrig":"C333333333","oldbalanceOrg":2400,"newbalanceOrig":0,"nameDest":"C444444444","oldbalanceDest":15000,"newbalanceDest":17400}' | show
ID=$(echo "$A" | python3 -c 'import json,sys; print(json.load(sys.stdin)["alert_id"])')
echo "== Privacy: raw account id in response? $(echo "$A" | grep -c C123456789 || true) occurrences"
echo "== Audit trail: two verdicts on alert $ID"
post /feedback "{\"alert_id\":\"$ID\",\"verdict\":\"needs_review\",\"reviewer\":\"analyst1\"}"; echo
post /feedback "{\"alert_id\":\"$ID\",\"verdict\":\"confirmed_fraud\",\"reviewer\":\"analyst2\"}"; echo
curl -s "$URL/alerts/$ID/history"; echo
