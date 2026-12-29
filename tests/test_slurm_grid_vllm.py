"""scripts/slurm_grid_vllm.sh: FULL_HISTORY (games without talk, series v9.0_history), REPEATS and SERIES.

The real script runs in a temporary stand-in for the repository. Only what lies outside it is
replaced: the interpreter that starts the runner, the vLLM server and curl.
"""

import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "slurm_grid_vllm.sh"
RUNNER = REPO / "scripts" / "run_grid.py"
FULL_HISTORY = "experiment.env.full_history=true"


def write_program(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def submit(tmp_path):
    """submit(NAME="value", ...) runs the job; None leaves the variable unset."""
    repo = tmp_path / "repo"
    calls, started = tmp_path / "runner_args", tmp_path / "server_started"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run_grid.py").touch()
    write_program(
        repo / ".venv/bin/python",
        f"""case "$*" in
  *scripts/run_grid.py*) printf '%s\\n' "$@" >> {shlex.quote(str(calls))} ;;
  *) echo 8123 ;;
esac""",
    )
    write_program(repo / ".venv-vllm/bin/vllm", f": > {shlex.quote(str(started))}")
    # Answers once the server has started, so a started server is always recorded before the job ends.
    write_program(
        tmp_path / "bin/curl",
        f"""i=0
while [ $i -lt 100 ]; do
  [ -e {shlex.quote(str(started))} ] && exit 0
  i=$((i + 1)); sleep 0.05
done
exit 7""",
    )

    def run(**settings):
        env = {
            "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "SLURM_SUBMIT_DIR": str(repo),
            "SLURM_JOB_ID": "42",
            **{name: value for name, value in settings.items() if value is not None},
        }
        job = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, text=True, timeout=20,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        words = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        runner = next((i for i, w in enumerate(words) if w.endswith("scripts/run_grid.py")), None)
        return SimpleNamespace(code=job.returncode, output=job.stdout, server_started=started.exists(),
                               runner_args=None if runner is None else words[runner + 1:])

    return run


def options(args):
    """['--a', '1', '--a', '2', '--b'] -> {'--a': ['1', '2'], '--b': []}: repeated options stay visible."""
    found = {}
    for word in args:
        if word.startswith("--"):
            name, has_value, value = word.partition("=")
            values = found.setdefault(name, [])
            if has_value:
                values.append(value)
        else:
            values.append(word)
    return found


def runner_options(job):
    assert job.code == 0, job.output
    return options(job.runner_args)


# --- FULL_HISTORY=1 ---------------------------------------------------------------------------


@pytest.mark.parametrize("variants", [None, "nocom"])
def test_full_history_runs_no_talk_games_in_their_own_series(submit, variants):
    got = runner_options(submit(FULL_HISTORY="1", VARIANTS=variants))
    assert got["--variants"] == ["nocom"]
    assert got.get("--code-version") == ["v9.0_history"]
    assert got.get("--extra") == [FULL_HISTORY]


def test_full_history_pilot_is_game_31_for_two_months_in_a_pilot_series(submit):
    got = runner_options(submit(FULL_HISTORY="1", PILOT="1"))
    assert got["--games"] == ["31"]
    assert got["--months"] == ["2"]
    assert got["--code-version"] == ["v9.0_history_pilot"]  # passed once
    assert got["--variants"] == ["nocom"]
    assert got.get("--extra") == [FULL_HISTORY]


def test_full_history_keeps_the_chosen_games_and_concurrency(submit):
    got = runner_options(submit(FULL_HISTORY="1", GAMES="1-3,29", CONCURRENT="4"))
    assert got["--games"] == ["1-3,29"]
    assert got["--concurrent"] == ["4"]
    assert got.get("--code-version") == ["v9.0_history"]
    assert got.get("--extra") == [FULL_HISTORY]


@pytest.mark.parametrize(
    "pilot, games, code_version, months",
    [(None, 31, "v9.0_history", 12), ("1", 1, "v9.0_history_pilot", 2)],
    ids=["grid", "pilot"],
)
def test_real_runner_turns_the_arguments_into_full_history_games(submit, pilot, games, code_version, months):
    job = submit(FULL_HISTORY="1", PILOT=pilot)
    assert job.code == 0, job.output
    dry_run = subprocess.run([sys.executable, str(RUNNER), *job.runner_args, "--dry-run"],
                             env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True, timeout=30)
    assert dry_run.returncode == 0, dry_run.stderr
    commands = dry_run.stdout.splitlines()
    expected = {FULL_HISTORY, f"code_version={code_version}", "experiment.env.communication=false",
                f"experiment.env.max_num_rounds={months}"}
    assert [expected - set(command.split()) for command in commands] == [set()] * games


# --- settings that must stop the job before it takes GPU time -----------------------------------

WITH_TALK = [
    pytest.param({"FULL_HISTORY": "1", "VARIANTS": "talk"}, id="talk"),
    pytest.param({"FULL_HISTORY": "1", "VARIANTS": "talk,nocom"}, id="talk,nocom"),
    pytest.param({"FULL_HISTORY": "1", "VARIANTS": "nocom,talk"}, id="nocom,talk"),
    pytest.param({"FULL_HISTORY": "1", "VARIANTS": "talk", "PILOT": "1"}, id="talk-pilot"),
]
UNKNOWN_VALUE = [
    *(pytest.param({"FULL_HISTORY": value}, id=value) for value in ("true", "yes", "2", "01", "false")),
    pytest.param({"FULL_HISTORY": "true", "PILOT": "1"}, id="true-pilot"),
]


@pytest.mark.parametrize("settings", WITH_TALK)
def test_full_history_with_talk_fails_and_names_both_variables(submit, settings):
    job = submit(**settings)
    assert job.code != 0
    assert "FULL_HISTORY" in job.output and "VARIANTS" in job.output


@pytest.mark.parametrize("settings", UNKNOWN_VALUE)
def test_unknown_full_history_value_fails_and_names_the_variable(submit, settings):
    job = submit(**settings)
    assert job.code != 0
    assert "FULL_HISTORY" in job.output


@pytest.mark.parametrize("settings", WITH_TALK + UNKNOWN_VALUE)
def test_rejected_settings_start_neither_server_nor_runner(submit, settings):
    job = submit(**settings)
    assert (job.server_started, job.runner_args) == (False, None)


# --- without the switch nothing changes ---------------------------------------------------------


@pytest.mark.parametrize("full_history", [None, "", "0"], ids=["unset", "empty", "0"])
@pytest.mark.parametrize(
    "settings, games, variants, concurrent, extra",
    [
        ({}, "all", "nocom,talk", "10", []),
        ({"PILOT": "1"}, "31", "nocom,talk", "10", ["--months", "2", "--code-version", "v9.0_pilot"]),
        ({"GAMES": "1-3", "VARIANTS": "talk", "CONCURRENT": "4"}, "1-3", "talk", "4", []),
    ],
    ids=["grid", "pilot", "chosen"],
)
def test_without_full_history_the_runner_arguments_are_unchanged(
    submit, full_history, settings, games, variants, concurrent, extra
):
    job = submit(FULL_HISTORY=full_history, **settings)
    assert job.code == 0, job.output
    assert job.server_started
    assert job.runner_args == [
        "--model", "vllm-Qwen/Qwen3.6-27B-FP8=qwen27b", "--games", games, "--variants", variants,
        "--concurrent", concurrent, "--offline", "--log-dir", "logs/grid/42", *extra,
    ]


# --- REPEATS and SERIES ------------------------------------------------------------------------

MODEL_ID = "vllm-Qwen/Qwen3.6-27B-FP8"


@pytest.mark.parametrize("repeats", [None, "", "1"], ids=["unset", "empty", "1"])
def test_one_repeat_keeps_the_plain_label(submit, repeats):
    got = runner_options(submit(REPEATS=repeats))
    assert got["--model"] == [f"{MODEL_ID}=qwen27b"]


def test_repeats_give_one_numbered_label_each(submit):
    got = runner_options(submit(GAMES="29", VARIANTS="talk", REPEATS="3", LABEL="q"))
    assert got["--model"] == [f"{MODEL_ID}=q_r1", f"{MODEL_ID}=q_r2", f"{MODEL_ID}=q_r3"]
    assert got["--games"] == ["29"] and got["--variants"] == ["talk"]


@pytest.mark.parametrize(
    "settings, series",
    [
        ({"SERIES": "v9.0_stability"}, "v9.0_stability"),
        ({"SERIES": "v9.0_stability", "PILOT": "1"}, "v9.0_stability_pilot"),
        ({"SERIES": "v9.0_history_stability", "FULL_HISTORY": "1"}, "v9.0_history_stability"),
    ],
    ids=["series", "series-pilot", "series-full-history"],
)
def test_series_names_the_result_series(submit, settings, series):
    got = runner_options(submit(**settings))
    assert got["--code-version"] == [series]


def test_full_history_keeps_its_switch_in_a_chosen_series(submit):
    got = runner_options(submit(FULL_HISTORY="1", SERIES="v9.0_history_stability", REPEATS="2"))
    assert got["--extra"] == [FULL_HISTORY]
    assert got["--variants"] == ["nocom"]


def test_empty_series_keeps_the_default(submit):
    assert "--code-version" not in runner_options(submit(SERIES=""))


BAD_REPEATS_OR_SERIES = [
    *(pytest.param({"REPEATS": v}, id=f"repeats-{v}") for v in ("0", "-1", "2.5", "abc", "100", "01", " 3")),
    *(pytest.param({"SERIES": v}, id=f"series-{v}") for v in ("a/b", "x y", "../up", "-v9", "publicgoods_v9.0")),
]


@pytest.mark.parametrize("settings", BAD_REPEATS_OR_SERIES)
def test_bad_repeats_or_series_stop_the_job_before_the_server(submit, settings):
    job = submit(**settings)
    assert job.code != 0
    assert next(iter(settings)) in job.output
    assert (job.server_started, job.runner_args) == (False, None)


def test_real_runner_plays_every_repeat_once_in_the_chosen_series(submit):
    job = submit(GAMES="29", VARIANTS="talk", REPEATS="10", SERIES="v9.0_stability")
    assert job.code == 0, job.output
    dry_run = subprocess.run([sys.executable, str(RUNNER), *job.runner_args, "--dry-run"],
                             env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True, timeout=30)
    assert dry_run.returncode == 0, dry_run.stderr
    commands = [set(c.split()) for c in dry_run.stdout.splitlines()]
    groups = sorted(w.split("=", 1)[1] for c in commands for w in c if w.startswith("group_name="))
    assert groups == sorted(f"g29_oneofeach_sentence_talk_qwen27b_r{i}" for i in range(1, 11))
    assert all("code_version=v9.0_stability" in c for c in commands)
    assert not any(FULL_HISTORY in c for c in commands)
