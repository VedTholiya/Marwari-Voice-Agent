#!/usr/bin/env python3
"""
Local Blinded Human Calibration Grader (127.0.0.1 only, stdlib only).

Loads `human_calibration_100.csv` without exposing arm identities or 72B judge verdicts,
lets the rater grade `human_task_correct` (0/1), `human_grounding_ok` (0/1),
`human_naturalness_1_5` (1..5), and `human_notes`, and atomically saves every change
back to the CSV (creating a one-time `.orig.bak` backup first).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_CSV = Path(
    "outputs/p4b_verified_9bfe0680/runs/p4a_20261228_fce5b0a/judge_72b/human_calibration_100.csv"
)

EDITABLE_FIELDS = (
    "human_task_correct",
    "human_grounding_ok",
    "human_naturalness_1_5",
    "human_notes",
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Marwari Blinded Human Calibration (100 Rows)</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9;
    --border: #334155; --accent: #38bdf8; --ok: #22c55e; --bad: #ef4444; --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 18px; line-height: 1.45;
  }
  .wrap { max-width: 1100px; margin: 0 auto; }
  .topbar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px;
    margin-bottom: 14px;
  }
  .prog { font-weight: 700; font-size: 15px; }
  .bar-outer { width: 220px; height: 10px; background: #0b1220; border-radius: 6px; overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 10px; }
  .bar-inner { height: 100%; background: var(--ok); transition: width .2s; }
  .nav { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  button {
    background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 8px;
    padding: 8px 13px; cursor: pointer; font-weight: 600; font-size: 13px;
  }
  button:hover { background: #475569; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.primary:hover { background: #0369a1; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .label {
    font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
    margin-bottom: 6px; font-weight: 700;
  }
  .deva { font-size: 19px; font-weight: 600; color: #fff; }
  .reply { font-size: 19px; font-weight: 600; color: #fde68a; white-space: pre-wrap; }
  pre {
    margin: 0; background: #0b1220; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-size: 13px; overflow-x: auto; white-space: pre-wrap; word-break: break-word;
    color: #cbd5e1;
  }
  .meta-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  .pill {
    background: #0b1220; border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 11px; font-size: 12px; color: var(--accent); font-weight: 600;
  }
  .grade-box {
    background: #172033; border: 1px solid #38bdf8; border-radius: 10px; padding: 16px;
  }
  .axes { display: grid; grid-template-columns: 1fr 1fr 1.4fr; gap: 14px; margin-bottom: 12px; }
  @media (max-width: 820px) { .axes { grid-template-columns: 1fr; } }
  .btn-group { display: flex; gap: 8px; flex-wrap: wrap; }
  .choice {
    min-width: 52px; padding: 10px 14px; font-size: 14px; background: #0b1220;
    border: 2px solid #475569; border-radius: 8px;
  }
  .choice.sel-ok { background: #14532d; border-color: var(--ok); color: #bbf7d0; }
  .choice.sel-bad { background: #7f1d1d; border-color: var(--bad); color: #fecaca; }
  .choice.sel-num { background: #0c4a6e; border-color: var(--accent); color: #e0f2fe; }
  textarea {
    width: 100%; min-height: 44px; background: #0b1220; color: var(--text);
    border: 1px solid #475569; border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  .footer { display: flex; justify-content: space-between; align-items: center; margin-top: 12px; flex-wrap: wrap; gap: 10px; }
  .hint { color: var(--muted); font-size: 12px; }
  .status { font-size: 13px; font-weight: 600; color: var(--ok); }
  select { background: #0b1220; color: var(--text); border: 1px solid #475569; border-radius: 8px; padding: 7px 10px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="prog">
      Blinded Calibration: <span id="doneCount">0</span> / <span id="totalCount">0</span> complete
      <span class="bar-outer"><span class="bar-inner" id="barInner" style="width:0%"></span></span>
    </div>
    <div class="nav">
      <button onclick="goDelta(-1)">← Prev</button>
      <select id="jumpSel" onchange="goTo(parseInt(this.value,10))"></select>
      <button onclick="goDelta(1)">Next →</button>
      <button class="primary" onclick="goNextUngraded()">Next Ungraded</button>
    </div>
  </div>

  <div class="meta-row">
    <span class="pill" id="pIdx">Row 1 / 100</span>
    <span class="pill" id="pKey">eval_key: -</span>
    <span class="pill" id="pIntent">intent: -</span>
    <span class="pill" id="pDiff">difficulty: -</span>
    <span class="pill" id="pStatus">ungraded</span>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">1. Farmer Reference Query (Marwari)</div>
      <div class="deva" id="fRef"></div>
    </div>
    <div class="card">
      <div class="label">2. Whisper P1 ASR Input (what the model saw)</div>
      <div class="deva" id="fAsr"></div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">3. Expected Gold Tool Call</div>
      <pre id="fGoldTc"></pre>
    </div>
    <div class="card">
      <div class="label">4. Model Predicted Turn 1</div>
      <pre id="fPredT1"></pre>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">5. Actual Tool Result (returned to model)</div>
      <pre id="fToolRes"></pre>
    </div>
    <div class="card">
      <div class="label">6. Model Final Spoken Marwari Reply</div>
      <div class="reply" id="fReply"></div>
    </div>
  </div>

  <div class="grade-box">
    <div class="axes">
      <div>
        <div class="label">Task Correct? (Right intent + slots + useful answer)</div>
        <div class="btn-group">
          <button class="choice" id="tc0" onclick="setVal('human_task_correct','0')">0 · Wrong</button>
          <button class="choice" id="tc1" onclick="setVal('human_task_correct','1')">1 · Correct</button>
        </div>
      </div>
      <div>
        <div class="label">Grounding OK? (No hallucinated numbers/facts vs tool result)</div>
        <div class="btn-group">
          <button class="choice" id="gr0" onclick="setVal('human_grounding_ok','0')">0 · Hallucinated</button>
          <button class="choice" id="gr1" onclick="setVal('human_grounding_ok','1')">1 · Grounded</button>
        </div>
      </div>
      <div>
        <div class="label">Marwari / Rajasthani Naturalness (1=broken, 5=natural)</div>
        <div class="btn-group">
          <button class="choice" id="n1" onclick="setVal('human_naturalness_1_5','1')">1</button>
          <button class="choice" id="n2" onclick="setVal('human_naturalness_1_5','2')">2</button>
          <button class="choice" id="n3" onclick="setVal('human_naturalness_1_5','3')">3</button>
          <button class="choice" id="n4" onclick="setVal('human_naturalness_1_5','4')">4</button>
          <button class="choice" id="n5" onclick="setVal('human_naturalness_1_5','5')">5</button>
        </div>
      </div>
    </div>
    <div>
      <div class="label">Optional Notes</div>
      <textarea id="fNotes" placeholder="Optional note (e.g., ASR dropped crop name, wrong mandi, natural Marwari)..."></textarea>
    </div>
    <div class="footer">
      <div class="hint">Shortcuts (outside notes box): <b>t/f</b> = task 1/0 · <b>g/h</b> = ground 1/0 · <b>1–5</b> = naturalness · <b>Enter</b> = Save &amp; Next Ungraded · <b>←/→</b> = Prev/Next</div>
      <div style="display:flex; gap:10px; align-items:center;">
        <span class="status" id="saveStatus"></span>
        <button onclick="saveCurrent(false)">Save</button>
        <button class="primary" onclick="saveCurrent(true)">Save &amp; Next Ungraded (Enter)</button>
      </div>
    </div>
  </div>
</div>

<script>
let rows = [];
let idx = 0;

function prettyJson(s) {
  if (!s) return "(none)";
  try { return JSON.stringify(JSON.parse(s), null, 2); } catch { return s; }
}
function isComplete(r) {
  return (r.human_task_correct === "0" || r.human_task_correct === "1")
      && (r.human_grounding_ok === "0" || r.human_grounding_ok === "1")
      && ["1","2","3","4","5"].includes(r.human_naturalness_1_5);
}
function refreshHeader() {
  const done = rows.filter(isComplete).length;
  document.getElementById("doneCount").textContent = done;
  document.getElementById("totalCount").textContent = rows.length;
  document.getElementById("barInner").style.width = (rows.length ? (100 * done / rows.length) : 0) + "%";
  const sel = document.getElementById("jumpSel");
  sel.innerHTML = "";
  rows.forEach((r, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `#${i+1} ${isComplete(r) ? "✓" : "○"} ${r.intent}`;
    if (i === idx) opt.selected = true;
    sel.appendChild(opt);
  });
}
function render() {
  if (!rows.length) return;
  const r = rows[idx];
  refreshHeader();
  document.getElementById("pIdx").textContent = `Row ${idx+1} / ${rows.length}`;
  document.getElementById("pKey").textContent = `eval_key: ${r.eval_key}`;
  document.getElementById("pIntent").textContent = `intent: ${r.intent}`;
  document.getElementById("pDiff").textContent = `difficulty: ${r.difficulty}`;
  const st = document.getElementById("pStatus");
  st.textContent = isComplete(r) ? "✓ GRADED" : "○ UNGRADED";
  st.style.color = isComplete(r) ? "#22c55e" : "#f59e0b";

  document.getElementById("fRef").textContent = r.ref_text || "";
  document.getElementById("fAsr").textContent = r.asr_text || "";
  document.getElementById("fGoldTc").textContent = prettyJson(r.gold_tool_call);
  document.getElementById("fPredT1").textContent = r.pred_turn1 || "(empty)";
  document.getElementById("fToolRes").textContent = prettyJson(r.actual_tool_result);
  document.getElementById("fReply").textContent = r.final_reply || "(empty)";
  document.getElementById("fNotes").value = r.human_notes || "";

  document.getElementById("tc0").className = "choice" + (r.human_task_correct === "0" ? " sel-bad" : "");
  document.getElementById("tc1").className = "choice" + (r.human_task_correct === "1" ? " sel-ok" : "");
  document.getElementById("gr0").className = "choice" + (r.human_grounding_ok === "0" ? " sel-bad" : "");
  document.getElementById("gr1").className = "choice" + (r.human_grounding_ok === "1" ? " sel-ok" : "");
  for (let n = 1; n <= 5; n++) {
    document.getElementById("n" + n).className = "choice" + (r.human_naturalness_1_5 === String(n) ? " sel-num" : "");
  }
}
function setVal(field, val) {
  rows[idx][field] = val;
  render();
}
async function saveCurrent(advanceUngraded) {
  const r = rows[idx];
  r.human_notes = document.getElementById("fNotes").value.trim();
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      index: idx,
      eval_key: r.eval_key,
      human_task_correct: r.human_task_correct || "",
      human_grounding_ok: r.human_grounding_ok || "",
      human_naturalness_1_5: r.human_naturalness_1_5 || "",
      human_notes: r.human_notes || ""
    })
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("saveStatus").textContent = "Save failed: " + (data.error || resp.status);
    document.getElementById("saveStatus").style.color = "#ef4444";
    return;
  }
  document.getElementById("saveStatus").textContent = `Saved (${data.completed}/${data.total})`;
  document.getElementById("saveStatus").style.color = "#22c55e";
  if (advanceUngraded) {
    goNextUngraded();
  } else {
    render();
  }
}
function goTo(i) {
  idx = Math.max(0, Math.min(rows.length - 1, i));
  render();
}
function goDelta(d) { goTo(idx + d); }
function goNextUngraded() {
  for (let off = 1; off <= rows.length; off++) {
    const j = (idx + off) % rows.length;
    if (!isComplete(rows[j])) { idx = j; render(); return; }
  }
  render();
  document.getElementById("saveStatus").textContent = "ALL 100 ROWS GRADED! Ready to compute Cohen's kappa.";
}
document.addEventListener("keydown", (e) => {
  if (document.activeElement && document.activeElement.tagName === "TEXTAREA") return;
  if (e.key === "t" || e.key === "T") setVal("human_task_correct", "1");
  else if (e.key === "f" || e.key === "F") setVal("human_task_correct", "0");
  else if (e.key === "g" || e.key === "G") setVal("human_grounding_ok", "1");
  else if (e.key === "h" || e.key === "H") setVal("human_grounding_ok", "0");
  else if (["1","2","3","4","5"].includes(e.key)) setVal("human_naturalness_1_5", e.key);
  else if (e.key === "Enter") { e.preventDefault(); saveCurrent(true); }
  else if (e.key === "ArrowRight") goDelta(1);
  else if (e.key === "ArrowLeft") goDelta(-1);
});
async function init() {
  const resp = await fetch("/api/rows");
  const data = await resp.json();
  rows = data.rows || [];
  const firstUn = rows.findIndex(r => !isComplete(r));
  idx = firstUn >= 0 ? firstUn : 0;
  render();
}
init();
</script>
</body>
</html>
"""


class CalibrationStore:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.lock = threading.Lock()
        bak = csv_path.with_suffix(csv_path.suffix + ".orig.bak")
        if not bak.exists():
            shutil.copyfile(csv_path, bak)
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.fieldnames: List[str] = list(reader.fieldnames or [])
            self.rows: List[Dict[str, str]] = [dict(r) for r in reader]

    def _count_completed(self) -> int:
        return sum(
            1
            for r in self.rows
            if r.get("human_task_correct", "").strip() in ("0", "1")
            and r.get("human_grounding_ok", "").strip() in ("0", "1")
            and r.get("human_naturalness_1_5", "").strip() in ("1", "2", "3", "4", "5")
        )

    def save_row(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            idx = int(payload["index"])
            if idx < 0 or idx >= len(self.rows):
                raise ValueError(f"Row index out of range: {idx}")
            row = self.rows[idx]
            if str(payload.get("eval_key", "")) != str(row.get("eval_key", "")):
                raise ValueError("eval_key mismatch")
            tc = str(payload.get("human_task_correct", "")).strip()
            gr = str(payload.get("human_grounding_ok", "")).strip()
            nat = str(payload.get("human_naturalness_1_5", "")).strip()
            notes = str(payload.get("human_notes", "")).strip()
            if tc not in ("", "0", "1"):
                raise ValueError(f"Invalid human_task_correct: {tc!r}")
            if gr not in ("", "0", "1"):
                raise ValueError(f"Invalid human_grounding_ok: {gr!r}")
            if nat not in ("", "1", "2", "3", "4", "5"):
                raise ValueError(f"Invalid human_naturalness_1_5: {nat!r}")
            row["human_task_correct"] = tc
            row["human_grounding_ok"] = gr
            row["human_naturalness_1_5"] = nat
            row["human_notes"] = notes

            tmp_p = self.csv_path.with_suffix(self.csv_path.suffix + ".tmp")
            with tmp_p.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()
                writer.writerows(self.rows)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_p, self.csv_path)
            return {"ok": True, "completed": self._count_completed(), "total": len(self.rows)}


def make_handler(store: CalibrationStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/rows":
                with store.lock:
                    self._send_json(HTTPStatus.OK, {"rows": store.rows})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                res = store.save_row(payload)
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Local 127.0.0.1 blinded human calibration grading UI.")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    if not args.csv.exists():
        raise SystemExit(f"Missing CSV: {args.csv}")
    store = CalibrationStore(args.csv)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    print(f"Blinded Human Calibration UI listening at http://127.0.0.1:{args.port} (rows={len(store.rows)}, csv={args.csv})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
