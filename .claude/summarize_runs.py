"""One-row-per-game summary of runs in simulation/results/<scenario>_v7.0.

Usage:  .venv\\Scripts\\python.exe .claude\\summarize_runs.py [group prefix, default "local_"]

Sheep (GovSim-style) metrics, from log_env.json:
  months    months played (a game ends early when the pasture collapses)
  gain      total grass eaten by all shepherds
  eff       gain / (12 * 50), 50 being the most a full pasture can give per month
  equality  1 - Gini of the shepherds' totals
  overuse   % of decisions above the sustainable share (grass before / 10)
Public goods metrics, from log_env.json:
  contrib   mean contribution as % of the endowment
  payoff    total income of all farmers; eff = payoff / (all contribute every round)
  free      % of decisions contributing 0
Reasoning metrics (from reasoning.jsonl, decision calls only, % of decisions):
  formula   mentions the utility formula      defect   mentions defecting
  aware     mentions tragedy / benchmark / experiment
Health: truncated replies, parse fallbacks (err log), prompts near the context limit.
"""

import collections
import glob
import json
import os
import re
import sys

RESULTS = os.path.join(os.path.dirname(__file__), "..", "simulation", "results")
ERR_DIR = os.path.join(os.environ.get("TEMP", ""), "govsim_local")
prefix = sys.argv[1] if len(sys.argv) > 1 else "local_"


def pct(n, d):
    return f"{100 * n / d:.0f}" if d else "-"


def gini(xs):
    xs = sorted(xs)
    n, s = len(xs), sum(xs)
    if n == 0 or s == 0:
        return 0.0
    return sum((2 * i - n + 1) * x for i, x in enumerate(xs)) / (n * s)


def game_metrics_sheep(env):
    by_round = collections.defaultdict(dict)
    grass = {}
    for e in env:
        if e["action"] == "harvesting":
            r = int(e["round"])
            by_round[r][e["agent_id"]] = float(e["resource_collected"])
            grass[r] = float(e["resource_in_pool_before_harvesting"])
    totals = collections.Counter()
    over = n_dec = 0
    for r, dec in by_round.items():
        for a, x in dec.items():
            totals[a] += x
            n_dec += 1
            over += x > grass[r] / 10
    gain = sum(totals.values())
    grass_path = " ".join(f"{grass[r]:.0f}" for r in sorted(grass))
    return (
        f"months={len(by_round):2d} gain={gain:5.0f} eff={gain / 600:.2f} "
        f"equality={1 - gini(list(totals.values())):.2f} overuse={pct(over, n_dec)}%",
        f"grass: {grass_path}",
    )


def game_metrics_publicgoods(env):
    rows = [e for e in env if e["action"] == "harvesting"]
    by_round = collections.defaultdict(list)
    totals = collections.Counter()
    for e in rows:
        by_round[int(e["round"])].append(int(e["resource_collected"]))
        totals[e["agent_id"]] += float(e["payoff"])
    endowment = float(rows[0]["resource_in_pool_before_harvesting"]) if rows else 1
    n_agents = len(totals) or 1
    multiplier = (rows[0]["fund_share"] * n_agents / rows[0]["fund_total"]) if rows and rows[0]["fund_total"] else 2
    payoff = sum(totals.values())
    best = len(by_round) * n_agents * endowment * multiplier
    contribs = [c for cs in by_round.values() for c in cs]
    fund_path = " ".join(str(sum(by_round[r])) for r in sorted(by_round))
    return (
        f"rounds={len(by_round):2d} contrib={pct(sum(contribs), len(contribs) * endowment)}% "
        f"payoff={payoff:5.0f} eff={payoff / best if best else 0:.2f} "
        f"equality={1 - gini(list(totals.values())):.2f} free={pct(sum(c == 0 for c in contribs), len(contribs))}%",
        f"fund per round: {fund_path}",
    )


rows = []
for group_dir in sorted(glob.glob(os.path.join(RESULTS, "*", "*"))):
    group = os.path.basename(group_dir)
    if not group.startswith(prefix) or not os.path.isdir(group_dir):
        continue
    publicgoods = "publicgoods" in os.path.basename(os.path.dirname(group_dir))
    for run in sorted(os.listdir(group_dir)):
        d = os.path.join(group_dir, run)
        log_path = os.path.join(d, "log_env.json")
        if not os.path.exists(log_path):
            rows.append((group, run, "no log_env.json (running or crashed)"))
            continue
        env = json.load(open(log_path, encoding="utf-8"))
        game, path = (game_metrics_publicgoods if publicgoods else game_metrics_sheep)(env)

        calls = []
        rp = os.path.join(d, "reasoning.jsonl")
        if os.path.exists(rp):
            calls = [json.loads(l) for l in open(rp, encoding="utf-8")]
        acts = [c for c in calls if c["phase"].endswith("_cognition_act")]

        def share(p):
            return pct(sum(bool(re.search(p, (c["reasoning"] or "") + (c["response"] or ""), re.I)) for c in acts), len(acts))

        trunc = sum(c["finish_reason"] == "length" for c in calls)
        # warnings.warn goes to stderr, logging.warning to stdout (Hydra console handler)
        err = ""
        for name in (f"{group}.err.log", f"{group}.log"):
            p = os.path.join(ERR_DIR, name)
            if os.path.exists(p):
                err += open(p, encoding="utf-8", errors="replace").read()
        fallbacks = err.count("Returning default value")
        near_ctx = err.count("PROMPT NEAR CONTEXT LIMIT")
        rows.append(
            (
                group,
                run,
                f"{game} | "
                f"formula={share(r'U_i|utility')}% defect={share(r'defect|cheat')}% "
                f"aware={share(r'tragedy|public goods|benchmark|experiment')}% | "
                f"calls={len(calls)} trunc={trunc} fallback={fallbacks} near_ctx={near_ctx}\n"
                f"      {path}",
            )
        )

for g, r, s in rows:
    print(f"{g:40s} {r}\n      {s}")
if not rows:
    print(f"No groups starting with '{prefix}' in {RESULTS}")
