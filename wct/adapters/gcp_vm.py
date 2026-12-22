"""A spot GPU VM in the owner's GCP project that runs a built RowNet kernel unchanged (CLAUDE.md, section GCP).

The VM gets Kaggle's layout (``/kaggle/input`` -> the downloaded training data, ``/kaggle/working`` -> the run's
output folder), so the ``script.py`` that ``python -m wct build-kernel`` writes runs as it would on Kaggle. The VM
downloads the hosts' training dataset itself (``scripts/gcp/rows_job.sh``) with the owner's Kaggle token, which is
copied only when asked and deleted after the download. Every gcloud call runs as the pinned account and project,
read from ``WCT_GCP_ACCOUNT`` and ``WCT_GCP_PROJECT`` (a machine's gcloud may hold other accounts, and its active
configuration can switch), and only VMs named ``wct-*`` are touched.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from wct.domain.errors import ConfigurationError, WctError

ACCOUNT_VAR = "WCT_GCP_ACCOUNT"
PROJECT_VAR = "WCT_GCP_PROJECT"
ZONE = "us-central1-a"
PREFIX = "wct-"
GPU_IMAGE = ("deeplearning-platform-release", "common-cu129-ubuntu-2204-nvidia-580")


class GcloudError(WctError):
    """A gcloud command failed or ran as the wrong account or project."""


@dataclass(frozen=True)
class GcpTarget:
    """The account and project every gcloud call is pinned to.

    Attributes:
        account: gcloud account (an e-mail address).
        project: GCP project id.
    """

    account: str
    project: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> GcpTarget:
        """The target named by ``WCT_GCP_ACCOUNT`` and ``WCT_GCP_PROJECT``.

        Raises:
            ConfigurationError: If either is unset or empty.
        """
        account = environ.get(ACCOUNT_VAR, "").strip()
        project = environ.get(PROJECT_VAR, "").strip()
        if not account or not project:
            raise ConfigurationError(f"set {ACCOUNT_VAR} and {PROJECT_VAR} to the gcloud account and project to use")
        return cls(account, project)


Runner = Callable[[Sequence[str], Mapping[str, str], float | None], subprocess.CompletedProcess[str]]


def _run(args: Sequence[str], env: Mapping[str, str], timeout: float | None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), env=dict(env), capture_output=True, text=True, timeout=timeout, check=False)


class Gcloud:
    """Runs gcloud as the target's account in its project.

    Args:
        runner: Runs one command (tests pass a fake).
        target: Account and project; read from the environment (``GcpTarget.from_env``) when not given.
    """

    def __init__(self, runner: Runner = _run, target: GcpTarget | None = None) -> None:
        self.runner = runner
        self.target = target or GcpTarget.from_env()

    def env(self) -> dict[str, str]:
        """This process's environment with the account and project pinned."""
        return {
            **os.environ,
            "CLOUDSDK_CORE_ACCOUNT": self.target.account,
            "CLOUDSDK_CORE_PROJECT": self.target.project,
        }

    def __call__(self, *args: str, timeout: float | None = None) -> str:
        """Output of ``gcloud <args>``.

        Raises:
            GcloudError: If it exits non-zero.
        """
        done = self.runner(["gcloud", *args], self.env(), timeout)
        if done.returncode != 0:
            raise GcloudError(f"gcloud {shlex.join(args)} failed: {done.stderr.strip()[-500:]}")
        return done.stdout

    def verify(self) -> None:
        """Checks that gcloud really runs as the pinned account and project.

        Raises:
            GcloudError: If it does not.
        """
        account = self("config", "get-value", "account").strip()
        project = self("config", "get-value", "project").strip()
        want = self.target
        if (account, project) != (want.account, want.project):
            raise GcloudError(f"gcloud runs as {account} in {project}, not {want.account} in {want.project}")


@dataclass(frozen=True)
class VmSpec:
    """The VM.

    Attributes:
        name: Instance name; must start with ``wct-``.
        machine: Machine type (crops of ``rows_v2_wells`` need about 23 GB of RAM: ``n1-highmem-8`` has 52 GB).
        gpus: T4 GPUs (the project's quota is 1).
        disk_gb: Boot disk (the training dataset's zip is 91 GB, unpacked images and CSVs about as much again).
        hours: ``--max-run-duration``: the VM stops itself after this long (its disk and results stay).
    """

    name: str
    machine: str = "n1-highmem-8"
    gpus: int = 1
    disk_gb: int = 250
    hours: int = 10

    def __post_init__(self) -> None:
        if not self.name.startswith(PREFIX):
            raise ConfigurationError(f"VM {self.name!r}: only VMs named {PREFIX}* are this project's")
        if not 1 <= self.hours <= 24:
            raise ConfigurationError(f"VM run duration {self.hours} h is outside 1-24 h")

    def create_args(self) -> list[str]:
        """``gcloud`` arguments that create the VM (spot, stops itself, keeps its disk when stopped)."""
        args = [
            "compute", "instances", "create", self.name, "--zone", ZONE,
            "--machine-type", self.machine,
            "--image-project", GPU_IMAGE[0], "--image-family", GPU_IMAGE[1],
            "--provisioning-model", "SPOT", "--instance-termination-action", "STOP",
            "--max-run-duration", f"{self.hours}h", "--maintenance-policy", "TERMINATE",
            "--boot-disk-size", f"{self.disk_gb}GB",
        ]  # fmt: skip
        if self.gpus:
            args += ["--accelerator", f"type=nvidia-tesla-t4,count={self.gpus}"]
        return args


class RowsVm:
    """One VM's life: create, push a kernel and the job script, start, status, fetch, delete.

    Args:
        spec: The VM.
        gcloud: Pinned gcloud.
    """

    def __init__(self, spec: VmSpec, gcloud: Gcloud | None = None) -> None:
        self.spec = spec
        self.gcloud = gcloud or Gcloud()

    def _ssh(self, command: str, timeout: float = 120) -> str:
        return self.gcloud("compute", "ssh", self.spec.name, "--zone", ZONE, "--command", command, timeout=timeout)

    def _scp(self, *paths: str, recurse: bool = False, timeout: float | None = None) -> str:
        extra = ["--recurse"] if recurse else []
        return self.gcloud("compute", "scp", *extra, "--zone", ZONE, *paths, timeout=timeout)

    def state(self) -> str:
        """The instance's status (RUNNING, TERMINATED, ...), or ``ABSENT``."""
        found = self.gcloud(
            "compute", "instances", "list", f"--filter=name={self.spec.name}", "--format=value(status)"
        ).strip()
        return found or "ABSENT"

    def create(self) -> None:
        """Creates the VM after checking account, project and that no VM of that name exists.

        Raises:
            GcloudError: If gcloud runs as another account or the VM exists.
        """
        self.gcloud.verify()
        if self.state() != "ABSENT":
            raise GcloudError(f"VM {self.spec.name} already exists")
        self.gcloud(*self.spec.create_args(), timeout=600)

    def push(self, kernel: Path, job: Path, kaggle_token: Path | None = None) -> None:
        """Copies a built kernel folder and the job script; the Kaggle token only when given (mode 600).

        Raises:
            ConfigurationError: If the kernel folder has no ``script.py``.
        """
        if not (kernel / "script.py").exists():
            raise ConfigurationError(f"{kernel} is not a built kernel (no script.py)")
        self._ssh("mkdir -p ~/kernels ~/out ~/.kaggle && chmod 700 ~/.kaggle")
        self._scp(str(kernel), f"{self.spec.name}:~/kernels/", recurse=True, timeout=600)
        self._scp(str(job), f"{self.spec.name}:~/rows_job.sh", timeout=120)
        if kaggle_token is not None:
            self._scp(str(kaggle_token), f"{self.spec.name}:~/.kaggle/kaggle.json", timeout=120)
            self._ssh("chmod 600 ~/.kaggle/kaggle.json")

    def start(self, slug: str, stop_when_done: bool) -> None:
        """Starts the VM if it is stopped, then launches the job in the background (it resumes where it stopped)."""
        if self.state() in ("TERMINATED", "STOPPED"):
            self.gcloud("compute", "instances", "start", self.spec.name, "--zone", ZONE, timeout=600)
        stop = " stop" if stop_when_done else ""
        log = f"~/out/job_{shlex.quote(slug)}.log"
        # "[r]" keeps pgrep from matching this very command line.
        self._ssh(
            f"if pgrep -f '[r]ows_job.sh' > /dev/null; then echo 'job already running'; "
            f"else setsid nohup bash ~/rows_job.sh {shlex.quote(slug)}{stop} >> {log} 2>&1 < /dev/null & fi"
        )

    def status(self, slug: str) -> str:
        """The VM's state and, while it runs, the job log's tail, the GPU and the disk."""
        state = self.state()
        if state != "RUNNING":
            return f"{self.spec.name}: {state}"
        report = self._ssh(
            f"tail -n 15 ~/out/job_{shlex.quote(slug)}.log; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
            "free -g | sed -n 2p; df -h ~ | tail -n 1"
        )
        return f"{self.spec.name}: {state}\n{report}"

    def fetch(self, slug: str, dest: Path) -> list[Path]:
        """Copies the run's ``rownet.pt``, ``run.json`` (when written) and job log into ``dest``."""
        dest.mkdir(parents=True, exist_ok=True)
        got = []
        for remote in (f"~/out/{slug}/rownet.pt", f"~/out/{slug}/run.json", f"~/out/job_{slug}.log"):
            try:
                self._scp(f"{self.spec.name}:{remote}", str(dest), timeout=600)
            except GcloudError:
                continue
            got.append(dest / Path(remote).name)
        return got

    def delete(self) -> None:
        """Deletes the VM and its disk."""
        self.gcloud.verify()
        self.gcloud("compute", "instances", "delete", self.spec.name, "--zone", ZONE, "--quiet", timeout=600)
