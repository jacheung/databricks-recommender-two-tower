"""Job environments in resources/ install exactly what uv.lock pins, so a job runs the code the tests ran."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def locked_versions(lock_path):
    packages = tomllib.loads(Path(lock_path).read_text())["package"]
    return {p["name"]: p["version"] for p in packages}


def job_dependencies(resources_dir):
    """(file, job, requirement) for every dependency of every job environment."""
    for path in sorted(Path(resources_dir).glob("*.yml")):
        jobs = (yaml.safe_load(path.read_text()) or {}).get("resources", {}).get("jobs", {})
        for job_name, job in jobs.items():
            for env in job.get("environments", []):
                for requirement in env.get("spec", {}).get("dependencies", []):
                    yield path.name, job_name, requirement


def pin_problems(resources_dir, locked):
    problems = []
    for file, job, requirement in job_dependencies(resources_dir):
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", requirement)
        if not match:
            problems.append(f"{file} {job}: {requirement!r} is not pinned with ==")
            continue
        name, version = re.sub(r"[-_.]+", "-", match[1]).lower(), match[2]
        if locked.get(name) != version:
            problems.append(f"{file} {job}: {requirement} but uv.lock has {name}=={locked.get(name)}")
    return problems


def test_job_environments_match_the_lock():
    assert pin_problems(ROOT / "resources", locked_versions(ROOT / "uv.lock")) == []


def test_a_pin_that_differs_from_the_lock_fails(tmp_path):
    (tmp_path / "x.job.yml").write_text(
        """
resources:
  jobs:
    x:
      environments:
        - environment_key: e
          spec:
            dependencies: [pyarrow==18.1.0, Torch==2.11.0, numpy>=2, missing==1.0]
"""
    )
    locked = {"pyarrow": "21.0.0", "torch": "2.11.0", "numpy": "2.3.4"}
    assert pin_problems(tmp_path, locked) == [
        "x.job.yml x: pyarrow==18.1.0 but uv.lock has pyarrow==21.0.0",
        "x.job.yml x: 'numpy>=2' is not pinned with ==",
        "x.job.yml x: missing==1.0 but uv.lock has missing==None",
    ]
