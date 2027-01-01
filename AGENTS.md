# AGENTS.md

Rules for build agents working an issue in this repo. N below is your issue's number.

## Your job

You are working exactly one GitHub issue, on branch `feat/issue-N` in your own worktree.

- Read the issue body. Its acceptance criteria are the definition of done. PLAN.md has the design and decisions.
- Touch only files the issue needs. If the issue can't be done without changes outside its scope (shared schemas,
  another slice's code), stop and say so in your final message. Don't widen the change.
- When every check below passes, open a PR with `gh pr create`. The PR body starts with `Closes #N` and lists each
  acceptance criterion with the command that proved it.
- A notebook that produces evidence for a criterion (checksums, metrics, latency) ends with
  `dbutils.notebook.exit(json.dumps(...))`, so the reviewer can read it with `databricks jobs get-run-output`.
- A reviewer agent then checks the PR independently (buildsmith's REVIEW.md). If it labels the PR
  `changes-requested`, you get a fix round: read its latest review comment, fix the blocking findings only, push,
  and set the label back to `pr-open`. Don't argue with a finding in code; if you think it's wrong, say why in a PR
  comment and leave it for the human.

## Setup

```bash
uv sync --frozen
```

## Checks (all must exit 0 before opening a PR)

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

### ML smoke tests

These run in the `pytest` command above, on the committed synthetic dataset (`tests/fixtures/tiny/`, loaded by the
`tiny` fixture in `tests/conftest.py`). They stay green on every PR.

- Tower outputs have shape `(batch, D)` and are L2-normalized (norms within 1e-5 of 1).
- Overfit one batch: loss after 10 steps is lower than at step 0.
- Retrieval: on a toy index, a planted user's own item is in its top-K.

## Databricks

- Profile: `fevm-jon`. Catalog/schema: `serverless_stable_jon_cheung_catalog.two_tower`. Pass `--profile` on every
  CLI call.
- Name anything you create with an `issueN` suffix (jobs, endpoints, tables) so it can be traced and cleaned up.
- Exception: outputs later slices build on (features and their online tables, registered models, indexes) keep the
  names from `lib/contracts.py` and PLAN.md. Tag each UC table or view among them with `slice=SN` and `issue=N`
  (`databricks entity-tag-assignments create <full_name> <key> tables --tag-value <value> --profile fevm-jon`), and
  list them as kept in the PR body.
- Tear down what you start: stop pipelines, delete serving endpoints and one-off jobs before you finish. Never
  rely on scale-to-zero. List anything you left running, and why, in the PR body. The Lakebase online store, the
  AI Search endpoint and index, and MSK are kept between sessions (PLAN.md, Billable resources).
- Use only this project's online store, `two-tower-online-store`, for materializations, spikes included. Other
  stores in the workspace (e.g. `rts-online-store`) belong to other projects.
- Run workspace jobs through the bundle, not ad hoc notebook runs: `databricks bundle validate -t dev --profile fevm-jon`,
  then deploy and run in your own slot, so agents working in parallel don't overwrite each other's deployments:
  `databricks bundle deploy -t dev --profile fevm-jon --var slot=dev-issueN`, then `databricks bundle run` with the
  job's resource key and the same flags. When you're done, remove the slot (this deletes its jobs):
  `databricks bundle destroy -t dev --profile fevm-jon --var slot=dev-issueN --auto-approve`. Never deploy without
  `--var slot=dev-issueN`; the default slot belongs to the human.
- Deploy only your own slot, from your own worktree. The bundle's local state (`.databricks/`) is per checkout: a
  checkout that deployed one slot and then deploys another takes over the first slot's resources, and destroying
  it deletes them.
- Never run the `generate_data` job: it replaces the seven tables in `two_tower`.
- Job environments in `resources/` pin every dependency with `==` to the version in `uv.lock`
  (`tests/test_job_envs.py`). Serverless jobs use environment client `"6"`; GPU training uses AI Runtime's AI v6
  environment (torch 2.11.0, pinned without its `+cu130` tag).

## Review

What the reviewer agent checks in this repo, on top of REVIEW.md:

- Protected paths (a change to any of these is blocking): `uv.lock`, `pyproject.toml`, `lib/contracts.py`,
  `lib/data/`, `snapshots/`, `tests/fixtures/tiny/`, and existing tests' assertions.
- Workspace leftovers: with N replaced by the issue number, each of these exits 0 only if the list succeeded and
  nothing named `issueN` is in it (kept resources must be listed in the PR body instead):

```bash
out=$(databricks serving-endpoints list --profile fevm-jon) && ! grep -q issueN <<<"$out"
out=$(databricks jobs list --profile fevm-jon) && ! grep -q issueN <<<"$out"
out=$(databricks pipelines list-pipelines --profile fevm-jon) && ! grep -q issueN <<<"$out"
out=$(databricks schemas list serverless_stable_jon_cheung_catalog --profile fevm-jon) && ! grep -q issueN <<<"$out"
```

## Never

- Edit the lockfile or add dependencies. If you need one, stop and say so. (Humans re-lock with
  `scripts/lock.py`, which keeps public PyPI URLs in `uv.lock`.)
- Skip, delete, loosen or `xfail` a test to get to green.
- Use `git commit --no-verify` or bypass hooks.
- Push to `main`, merge a PR, force-push, or edit other issues.
- Change the shared interfaces in `lib/contracts.py` (e.g. the input lists per ablation row, the reserved ids,
  embedding dim `D`).
- Change `lib/data/` or `snapshots/`: the generated data is checksum-verified against
  `snapshots/reference_build.json`. If the tiny fixture needs rebuilding, stop and say so.
