"""Gate for docker/launch_spot.sh: the launcher exits with the trainer's code, and a SIGTERM to the launcher reaches
the trainer once and waits for its save. CPU, no network, no docker: a stand-in `docker` and a trainer that takes 2 s
to save on SIGTERM. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_launch_spot_exit.py

Team 7's spot_launch.py supervise reads the launcher's exit code: 75 = start a new node and resume, 78 = hold, 0 = done.
node_agent.py sends SIGTERM to the launcher's process group on a Spot notice; the container is not in that group.
This runs the script's own lines from the trainer start to the end (needs bash with job control: Linux, macOS, Git Bash)."""
import os, shutil, subprocess, tempfile, textwrap, time

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docker", "launch_spot.sh")
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

DOCKER = r'''#!/usr/bin/env bash
# stand-in docker: the "container" is a trainer in its own process group (job control), outside the launcher's group
S=$FAKE_STATE
case "$1" in
  rm) [ -f "$S/pid" ] && kill -KILL "$(cat "$S/pid")" 2>/dev/null; rm -f "$S/pid" "$S/code"; exit 0;;
  run) [ -n "${FAKE_NOSTART:-}" ] && { echo "no such image" >&2; exit 125; }
       : > "$S/log"; bash -c 'set -m; bash "$FAKE_STATE/trainer.sh" >>"$FAKE_STATE/log" 2>&1 & echo $! > "$FAKE_STATE/pid"'
       echo deadbeef; exit 0;;
  logs) [ -f "$S/pid" ] || { echo "No such container: v5train" >&2; exit 1; }
        tail -n +1 -f "$S/log" & T=$!; while [ ! -f "$S/code" ]; do sleep 0.1; done; sleep 0.2; kill $T; exit 0;;
  wait) [ -f "$S/pid" ] || { echo "No such container: v5train" >&2; exit 1; }
        while [ ! -f "$S/code" ]; do sleep 0.1; done; cat "$S/code"; exit 0;;
  kill) echo TERM >> "$S/kills"; kill -TERM "$(cat "$S/pid")" 2>/dev/null; exit 0;;
  *) exit 0;;
esac
'''
TRAINER = r'''S=$FAKE_STATE
trap 'echo "saving"; sleep 2; echo "saved"; echo 75 > "$S/code.tmp"; mv "$S/code.tmp" "$S/code"; exit 75' TERM
sleep "${FAKE_FIRST_S:-0}"; echo FIRST_STEP_DONE
for _ in $(seq 1 $((FAKE_RUN_S * 10))); do sleep 0.1; done
echo "$FAKE_EXIT" > "$S/code.tmp"; mv "$S/code.tmp" "$S/code"; exit "$FAKE_EXIT"
'''


def launcher_tail():
    """The script's own lines: ph(), then from `docker rm -f v5train` to the end."""
    lines = open(SCRIPT, encoding="utf-8").read().splitlines()
    ph = [l for l in lines if l.startswith("ph() {")]
    start = [i for i, l in enumerate(lines) if l.startswith("docker rm -f v5train")]
    assert len(ph) == 1 and len(start) == 1
    return "\n".join(['set -uo pipefail', 'LOG="$FAKE_STATE/launch.log"; T0=0; NV="$FAKE_STATE/nv"; mkdir -p "$NV/run"',
                      'V5_IMAGE=img; V5_BUCKET=s3://b; V5_RUN_ID=r; V5_TRAIN_CMD=train; NGPU=1', ph[0]] + lines[start[0]:]) + "\n"


def run(tmp, exit_code=0, run_s=1, nostart=False, term_after=None, spot_after=None, first_s=0):
    """Start the launcher in its own process group; optionally SIGTERM that group (node_agent.py) or raise a Spot
    notice (the metadata answer the script polls). Returns (launcher exit code, TERMs the trainer got, files)."""
    stubs = os.path.join(tmp, "bin"); os.makedirs(stubs)
    for name, body in (("docker", DOCKER), ("curl", '#!/usr/bin/env bash\n[ -f "$FAKE_STATE/spot" ]\n'),
                       ("bc", "#!/usr/bin/env bash\ncat >/dev/null; echo 0\n"), ("nvidia-smi", "#!/usr/bin/env bash\n")):
        with open(os.path.join(stubs, name), "w", newline="\n") as f: f.write(body)
        os.chmod(os.path.join(stubs, name), 0o755)
    with open(os.path.join(tmp, "trainer.sh"), "w", newline="\n") as f: f.write(TRAINER)
    with open(os.path.join(tmp, "launcher.sh"), "w", newline="\n") as f: f.write(launcher_tail())
    st = tmp.replace("\\", "/")
    driver = textwrap.dedent(f'''
        B="{st}/bin"; command -v cygpath >/dev/null && B=$(cygpath -u "$B")   # Git Bash: C:/ breaks PATH
        export PATH="$B:$PATH" FAKE_STATE="{st}" FAKE_EXIT={exit_code} FAKE_RUN_S={run_s} FAKE_FIRST_S={first_s} {"FAKE_NOSTART=1" if nostart else ""}
        set -m
        bash "{st}/launcher.sh" > "{st}/out.log" 2>&1 & L=$!
        {f'sleep {spot_after}; touch "{st}/spot"' if spot_after is not None else ''}
        {f'sleep {term_after}; kill -TERM -- -$L' if term_after is not None else ''}
        wait $L; echo "LAUNCHER_EXIT=$?"
        [ -f "{st}/code" ] && echo "SAVED_BEFORE_EXIT=$(cat "{st}/code")"
    ''')
    out = subprocess.run([BASH, "-c", driver], capture_output=True, text=True, timeout=60).stdout
    got = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    kills = os.path.join(tmp, "kills")
    terms = len(open(kills).read().split()) if os.path.exists(kills) else 0
    return int(got["LAUNCHER_EXIT"]), terms, got


@pytest.fixture
def tmp():
    d = tempfile.mkdtemp(prefix="spot_exit_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("code", [0, 75, 78])
def test_the_launcher_exits_with_the_trainers_code(tmp, code):
    assert run(tmp, exit_code=code)[0] == code


def test_a_container_that_never_starts_fails_and_does_not_hang(tmp):
    t = time.time()
    assert run(tmp, nostart=True)[0] == 1
    assert time.time() - t < 20


def test_sigterm_to_the_launcher_group_reaches_the_trainer_once_and_waits_for_the_save(tmp):
    code, terms, got = run(tmp, run_s=30, term_after=2)
    assert (code, terms, got.get("SAVED_BEFORE_EXIT")) == (75, 1, "75")


def test_a_spot_notice_seen_by_both_watchers_sends_one_sigterm(tmp):
    # the script's own loop sees the notice (polls every 5 s), then node_agent.py signals the group
    code, terms, got = run(tmp, run_s=30, spot_after=1, term_after=6)
    assert (code, terms, got.get("SAVED_BEFORE_EXIT")) == (75, 1, "75")


def test_a_notice_before_the_first_step_reaches_the_trainer(tmp):
    # step 1 takes 20 s; the notice comes while the script waits for FIRST_STEP_DONE
    code, terms, got = run(tmp, run_s=30, first_s=20, term_after=3)
    assert (code, got.get("SAVED_BEFORE_EXIT")) == (75, "75") and terms == 1
