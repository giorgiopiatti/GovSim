"""Live progress of the local game queue (run_local_queue.ps1), refreshed every 30 s.

Usage:  .venv\\Scripts\\python.exe .claude\\progress.py [--once]
Reads only files the games write anyway: results/<scenario>_v7.0/<group>/<run>/log_env.json,
reasoning.jsonl, and the queue's logs in %TEMP%\\govsim_local.
"""

import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulation", "results")
LOG_DIR = os.path.join(os.environ.get("TEMP", ""), "govsim_local")
PLAN = os.path.join(LOG_DIR, "planned.txt")
STALL_MIN = 10  # no model call for this long -> flag the game


def gpu_line():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().split(", ")
        return f"GPU: {int(out[0]) / 1024:.1f}/{int(out[1]) / 1024:.1f} GB, {out[2]}%"
    except Exception:
        return "GPU: ?"


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # line being written right now
    return rows


def game_status(group, months_total):
    # Groups live under results/<scenario>_v7.0/ (sheep, publicgoods, ...).
    runs = sorted(glob.glob(os.path.join(RESULTS, "*", group, "*")), key=os.path.getmtime)
    if not runs:
        return None
    run = runs[-1]
    calls = read_jsonl(os.path.join(run, "reasoning.jsonl"))
    grass, decisions = {}, {}
    try:
        env = json.load(open(os.path.join(run, "log_env.json"), encoding="utf-8"))
        for e in env:
            if e["action"] == "harvesting":
                r = int(e["round"])
                grass[r] = float(e["resource_in_pool_before_harvesting"])
                decisions.setdefault(r, []).append(int(float(e["resource_collected"])))
    except (OSError, ValueError, KeyError):
        pass  # not written yet / being written
    finished = os.path.exists(os.path.join(run, "main.log"))  # copied at the very end
    err = ""
    for name in (f"{group}.err.log", f"{group}.log"):
        p = os.path.join(LOG_DIR, name)
        if os.path.exists(p):
            err += open(p, encoding="utf-8", errors="replace").read()
    now = dt.datetime.now()
    last = dt.datetime.fromisoformat(calls[-1]["time"]) if calls else None
    first = dt.datetime.fromisoformat(calls[0]["time"]) if calls else None
    month = max(decisions) + 1 if decisions else 0
    done_months = month - 1 if not finished else month  # current month still in progress
    per_month = (now - first).total_seconds() / 60 / done_months if first and done_months > 0 else None
    eta = now + dt.timedelta(minutes=per_month * (months_total - done_months)) if per_month and not finished else None
    if finished:
        state = "ZAKOŃCZONA"
    elif "Traceback" in err and last and (now - last).total_seconds() > 120:
        state = "BŁĄD (zobacz .err.log)"
    elif last and (now - last).total_seconds() > STALL_MIN * 60:
        state = f"CISZA {int((now - last).total_seconds() // 60)} min"
    else:
        state = "trwa"
    return {
        "run": os.path.basename(run), "month": month, "calls": len(calls),
        "ago": int((now - last).total_seconds()) if last else None,
        "per_month": per_month, "eta": eta, "state": state,
        "publicgoods": "publicgoods" in run,
        "grass": [grass[r] for r in sorted(grass)],
        "fund": [sum(decisions[r]) for r in sorted(decisions)],
        "last_dec": decisions[max(decisions)] if decisions else [],
        "trunc": sum(c.get("finish_reason") == "length" for c in calls),
        "fallback": err.count("Returning default value"),
    }


def render():
    planned, months_total = [], 12
    if os.path.exists(PLAN):
        lines = open(PLAN, encoding="utf-8-sig").read().split()  # PowerShell writes a BOM
        if lines and lines[0].startswith("months="):
            months_total = int(lines[0].split("=")[1])
            lines = lines[1:]
        planned = lines
    started = {os.path.basename(p) for p in glob.glob(os.path.join(RESULTS, "*", "*"))}
    groups = planned or sorted(started)
    out = [f"{dt.datetime.now():%H:%M:%S}  {gpu_line()}   (gry po {months_total} mies., odświeżanie co 30 s, Ctrl+C kończy)", ""]
    out.append(f"{'gra':40s} {'mies.':>6s} {'wywoł.':>7s} {'ostatnie':>9s} {'min/mies':>8s} {'koniec':>6s}  stan")
    n_done = 0
    for g in groups:
        s = game_status(g, months_total) if g in started else None
        if s is None:
            out.append(f"{g:40s} {'-':>6s} {'':>7s} {'':>9s} {'':>8s} {'':>6s}  czeka")
            continue
        n_done += s["state"] == "ZAKOŃCZONA"
        ago = f"{s['ago']} s" if s["ago"] is not None and s["ago"] < 120 else (f"{s['ago'] // 60} min" if s["ago"] is not None else "-")
        pm = f"{s['per_month']:.0f}" if s["per_month"] else "-"
        eta = f"{s['eta']:%H:%M}" if s["eta"] else "-"
        out.append(f"{g:40s} {s['month']:>3d}/{months_total:<2d} {s['calls']:>7d} {ago:>9s} {pm:>8s} {eta:>6s}  {s['state']}")
        warn = []
        if s["trunc"]:
            warn.append(f"obcięte: {s['trunc']}")
        if s["fallback"]:
            warn.append(f"nieodczytane odpowiedzi: {s['fallback']}")
        if s["publicgoods"]:
            path = "wpłaty razem: " + (" ".join(str(x) for x in s["fund"]) or "-")
        else:
            path = "trawa: " + (" ".join(f"{x:.0f}" for x in s["grass"]) or "-")
        out.append(f"{'':6s}{path}   ostatnie decyzje: {s['last_dec'] or '-'}   {'  '.join(warn)}")
    out.append("")
    out.append(f"zakończone: {n_done}/{len(groups)}")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("")  # enable ANSI escapes in the Windows console
    while True:
        text = render()
        if "--once" in sys.argv:
            print(text)
            break
        print("\033[2J\033[H" + text, flush=True)
        time.sleep(30)
