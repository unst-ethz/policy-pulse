"""
`uv run init-env` — one command from a fresh clone to a working local database.

It writes a `.env` if there isn't one, starts the local MongoDB from the repo's
`docker-compose.yml`, waits for it to be healthy, copies the dev cluster's `policy_pulse`
database into it (`PP_DEV_URI` in `.env`, a read-only user on `pp-dev`) if it is still empty, and
then connects to it through the app's own data layer (`app.un_data_stream.data.db`) and counts
the core collections. That last step is the point of the whole thing: the container can start,
report healthy and still be the wrong database, so this exits nonzero unless the rows the app
needs are really there.

`pp-dev` is a copy of production, refreshed by hand with `scripts/refresh-dev` in
policy-pulse-infra. `uv run update-db` copies it again, replacing the local data.

Deliberately dev-only. It is never imported by the app and never runs in the container — it just
lives under `app/` because that is the one package the wheel installs, which is what makes
`[project.scripts]` able to find it.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# app/dev/init_env.py -> app/dev -> app -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
ENV_FILE = REPO_ROOT / ".env"
ENV_EXAMPLE = REPO_ROOT / ".env.example"

CONTAINER_NAME = "policy-pulse-mongo"
# The database on pp-dev that is copied; locally it lands in MONGODB_DATABASE.
SOURCE_DATABASE = "policy_pulse"

# What `DataRepository` reads on startup, as {label: (collection, filter)}: the three collections,
# plus the embedded data that replaced the old vote, subject-pair, broader and closure tables. An
# empty one of those fails nothing outright — no `ancestors` silently breaks subject-hierarchy
# expansion — so each is counted on its own. `ingestion_runs` is bookkeeping, only the marker.
REQUIRED_COUNTS = {
    "member_states": ("member_states", {}),
    "resolutions": ("resolutions", {}),
    "resolutions with votes": ("resolutions", {"votes": {"$exists": True}}),
    "resolutions with subjects": ("resolutions", {"derived.subject_ids.0": {"$exists": True}}),
    "subjects": ("subjects", {}),
    "subjects with broader": ("subjects", {"broader.0": {"$exists": True}}),
    "subjects with ancestors": ("subjects", {"ancestors.0": {"$exists": True}}),
}

HEALTH_TIMEOUT_SECONDS = 60
HEALTH_POLL_SECONDS = 2


class InitEnvError(RuntimeError):
    """A failure with a message already written for the person running the command."""


def _say(message: str) -> None:
    print(message, flush=True)


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command, capturing both streams as text. Never raises on a nonzero exit."""
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True)


def _stream_run(args: list[str], cwd: Path | None = None) -> int:
    """Run a command with its output going straight to the terminal, returning the exit code.

    Used where the output is the useful part (`docker logs`), rather than something to match on.
    """
    return subprocess.run(args, cwd=cwd).returncode


def _compose(*args: str) -> list[str]:
    return ["docker", "compose", "-f", str(COMPOSE_FILE), *args]


def db_port() -> str:
    """The host port the database is published on — the same default the compose file uses."""
    return os.environ.get("POLICY_PULSE_DB_PORT", "27017")


def ensure_env_file() -> None:
    """Create `.env` from `.env.example` with the local port filled in, if it doesn't exist."""
    if ENV_FILE.exists():
        _say(f"==> {ENV_FILE.name} already exists, leaving it alone")
        return
    if not ENV_EXAMPLE.exists():
        raise InitEnvError(f"Neither {ENV_FILE} nor {ENV_EXAMPLE} exists — is this the repo root?")

    port = db_port()
    lines = []
    for line in ENV_EXAMPLE.read_text().splitlines():
        # The example's own header explains how to fill the file in by hand, which is no longer
        # the reader's situation once this has written it; the header below replaces it.
        if not lines and (line.startswith("#") or not line.strip()):
            continue
        if line.startswith("MONGODB_URI="):
            line = f"MONGODB_URI=mongodb://localhost:{port}/?directConnection=true"
        lines.append(line)
    header = (
        "# Written by `uv run init-env` for the local database (docker-compose.yml).\n"
        "# Yours to edit — it is gitignored and never committed.\n"
    )
    ENV_FILE.write_text(header + "\n".join(lines) + "\n")
    _say(f"==> Wrote {ENV_FILE.name} (local dev database on port {port})")


def check_docker() -> None:
    """Check that docker is installed and its daemon is actually reachable."""
    if shutil.which("docker") is None:
        raise InitEnvError(
            "`docker` is not installed (or not on PATH).\n"
            "Install Docker Engine or Docker Desktop, then run `uv run init-env` again."
        )
    result = _run(["docker", "info"])
    if result.returncode != 0:
        raise InitEnvError(
            "`docker info` failed — the Docker daemon is not reachable.\n"
            "Start Docker (e.g. `sudo systemctl start docker`, or open Docker Desktop) and "
            "make sure your user can talk to it, then run `uv run init-env` again.\n\n"
            f"{result.stderr.strip()}"
        )
    _say("==> Docker is available")


def compose_up() -> None:
    """Start the database, translating a busy host port into the override that fixes it."""
    port = db_port()
    _say(f"==> Starting {CONTAINER_NAME} on 127.0.0.1:{port}")
    result = _run(_compose("up", "-d"), cwd=REPO_ROOT)
    if result.returncode == 0:
        return

    stderr = result.stderr.strip()
    lowered = stderr.lower()
    if "already allocated" in lowered or "address already in use" in lowered:
        raise InitEnvError(
            f"Host port {port} is already in use — most likely by a MongoDB you already run.\n"
            "Start the local database on a different port instead:\n"
            "    POLICY_PULSE_DB_PORT=27018 uv run init-env\n"
            f"(then make sure MONGODB_URI in {ENV_FILE.name} says localhost:27018 too).\n\n"
            f"{stderr}"
        )
    raise InitEnvError(f"`docker compose up -d` failed.\n\n{stderr}")


def _health_status() -> str | None:
    """The container's healthcheck status, or None if it cannot be inspected (e.g. it is gone)."""
    result = _run(["docker", "inspect", "--format", "{{.State.Health.Status}}", CONTAINER_NAME])
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def wait_for_healthy() -> None:
    """Poll until the container's healthcheck passes.

    Healthy only means MongoDB is up; whether the data is there is `check_counts`' question.
    """
    _say(f"==> Waiting for {CONTAINER_NAME} to be healthy")
    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    status = None
    while time.monotonic() < deadline:
        status = _health_status()
        if status == "healthy":
            _say("    healthy")
            return
        if status is None:
            break
        time.sleep(HEALTH_POLL_SECONDS)

    _say(f"    last health status: {status or 'could not inspect the container'}")
    _say(f"--- last lines of `docker logs {CONTAINER_NAME}` ---")
    _stream_run(["docker", "logs", "--tail", "30", CONTAINER_NAME])
    raise InitEnvError(
        f"{CONTAINER_NAME} did not become healthy within {HEALTH_TIMEOUT_SECONDS}s.\n"
        "`docker compose down -v && uv run init-env` starts over with a fresh volume."
    )


def read_counts() -> dict[str, int]:
    """Count the core collections over the app's own connection settings.

    Going through `app.un_data_stream.data.db` rather than `docker exec ... mongosh` is the point:
    it proves the database is reachable *the way the app reaches it*, `.env` included, instead of
    only proving that something is alive inside the container.
    """
    # Imported here, not at module scope: this pulls in pandas and PyMongo, and the Docker and
    # compose steps above should be able to fail fast without paying for that.
    from app.un_data_stream.data import db

    db.load_env()
    configured_port = db.host().rpartition(":")[2]
    if configured_port != db_port():
        raise InitEnvError(
            f"MONGODB_URI in {ENV_FILE.name} points at {db.host()}, but the database is published "
            f"on port {db_port()}.\nUpdate {ENV_FILE.name} (or unset POLICY_PULSE_DB_PORT) so the "
            "app connects to the container this command started."
        )

    with db.connect_or_explain() as client:
        database = db.database(client)
        return {
            label: database[collection].count_documents(query)
            for label, (collection, query) in REQUIRED_COUNTS.items()
        }


def check_counts(previous: dict[str, int] | None = None) -> dict[str, int]:
    """Print the core document counts, with deltas when we know the old ones.

    Fails if any is zero — that is the copy from pp-dev not having worked.
    """
    _say("==> Checking the data through the app's own connection settings")
    counts = read_counts()

    width = max(len(label) for label in counts)
    for label, count in counts.items():
        line = f"    {label.ljust(width)}  {count:>9,}"
        if previous is not None:
            delta = count - previous.get(label, 0)
            line += f"   {delta:+,}" if delta else "   ="
        _say(line)

    empty = [label for label, count in counts.items() if count == 0]
    if empty:
        raise InitEnvError(
            f"These collections are empty: {', '.join(empty)}.\n"
            "The copy from pp-dev is incomplete, or pp-dev itself is. Copy it again with "
            "`uv run update-db`; if that doesn't help, pp-dev needs a refresh from production "
            "(`scripts/refresh-dev` in policy-pulse-infra)."
        )
    return counts


def _local_is_empty() -> bool:
    """True when the local database has no resolutions yet, i.e. was never copied."""
    try:
        return read_counts()["resolutions"] == 0
    except InitEnvError:
        raise
    except Exception:
        return True


def copy_from_dev() -> None:
    """Copy `policy_pulse` from pp-dev into the local database, replacing what is there.

    Runs `mongodump | mongorestore` inside the database container, which ships both tools: no
    second image, and no host networking (which behaves differently on Docker Desktop). The URI
    goes in through the environment, so it never shows up in a process list.
    """
    from app.un_data_stream.data import db

    db.load_env()
    source = os.environ.get("PP_DEV_URI", "").strip()
    if not source:
        raise InitEnvError(
            f"PP_DEV_URI is not set in {ENV_FILE.name}.\n"
            "It is the connection string of the read-only user on the dev cluster pp-dev; ask "
            f"whoever runs the infrastructure for it and add it to {ENV_FILE.name}:\n"
            "    PP_DEV_URI=mongodb+srv://pp_dev_read:<password>@<pp-dev host>/"
        )
    target_db = os.environ["MONGODB_DATABASE"]
    _say(f"==> Copying {SOURCE_DATABASE} from pp-dev into the local database {target_db}")
    script = (
        f'mongodump --uri="$PP_DEV_URI" --db={SOURCE_DATABASE} --archive --quiet'
        ' | mongorestore --uri="mongodb://localhost:27017/?directConnection=true" --archive'
        f' --drop --quiet --nsFrom="{SOURCE_DATABASE}.*" --nsTo="{target_db}.*"'
    )
    result = subprocess.run(
        [
            "docker",
            "exec",
            "-e",
            "PP_DEV_URI",
            CONTAINER_NAME,
            "sh",
            "-c",
            f"set -o pipefail; {script}",
        ],
        env={**os.environ, "PP_DEV_URI": source},
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        hint = ""
        if "authentication failed" in stderr.lower() or "bad auth" in stderr.lower():
            hint = f"pp-dev refused the user or password in PP_DEV_URI ({ENV_FILE.name}).\n"
        raise InitEnvError(f"{hint}Copying from pp-dev failed.\n\n{stderr}")


def main() -> None:
    """Entry point for `uv run init-env`."""
    try:
        ensure_env_file()
        check_docker()
        compose_up()
        wait_for_healthy()
        if _local_is_empty():
            copy_from_dev()
        else:
            _say("==> The local database already has data; `uv run update-db` copies pp-dev again")
        check_counts()
    except InitEnvError as exc:
        print(f"\ninit-env failed.\n\n{exc}", file=sys.stderr)
        raise SystemExit(1) from None

    port = db_port()
    _say("")
    _say(f"Ready. MongoDB is on localhost:{port} (database {os.environ['MONGODB_DATABASE']}).")
    _say("Start the API with `uv run start-api` — http://127.0.0.1:8000/api/docs")
    _say("The data is a copy of pp-dev; `uv run update-db` copies it again.")


def update() -> None:
    """Entry point for `uv run update-db` — copy pp-dev again, replacing the local data.

    `mongorestore --drop` replaces each collection it restores, so there is no volume to wipe;
    anything you changed in the local database is gone afterwards.
    """
    try:
        check_docker()
        compose_up()
        wait_for_healthy()
        try:
            previous: dict[str, int] | None = read_counts()
        except Exception:
            previous = None  # nothing to compare against is not a reason to refuse to update
        copy_from_dev()
        check_counts(previous=previous)
    except InitEnvError as exc:
        print(f"\nupdate-db failed.\n\n{exc}", file=sys.stderr)
        raise SystemExit(1) from None

    _say("")
    _say(f"Updated. MongoDB is on localhost:{db_port()} with a fresh copy of pp-dev.")
    _say("Restart the API (`uv run start-api`) to load it — data is read once, at import.")


if __name__ == "__main__":
    main()
