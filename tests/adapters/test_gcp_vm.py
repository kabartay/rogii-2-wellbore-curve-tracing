"""The GCP VM adapter (wct.adapters.gcp_vm) against a fake gcloud: nothing reaches GCP."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from wct.adapters.gcp_vm import ACCOUNT_VAR, PROJECT_VAR, Gcloud, GcloudError, GcpTarget, RowsVm, VmSpec
from wct.domain.errors import ConfigurationError
from wct.interfaces import cli

ACCOUNT = "runner@example.com"
PROJECT = "example-project"
TARGET = GcpTarget(ACCOUNT, PROJECT)


class FakeGcloud:
    """Answers ``config get-value`` and ``instances list``; records every command with its environment."""

    def __init__(self, account: str = ACCOUNT, status: str = "") -> None:
        self.account = account
        self.status = status
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(
        self, args: Sequence[str], env: Mapping[str, str], timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(args), dict(env)))
        out = ""
        if args[1:4] == ["config", "get-value", "account"]:
            out = self.account
        elif args[1:4] == ["config", "get-value", "project"]:
            out = PROJECT
        elif args[1:4] == ["compute", "instances", "list"]:
            out = self.status
        return subprocess.CompletedProcess(args, 0, out + "\n", "")

    def commands(self) -> list[str]:
        return [" ".join(a[1:4]) for a, _ in self.calls]


def test_only_this_projects_vms_and_sane_durations():
    for name in ("d2g-0", "d2c-g0", "rows"):
        with pytest.raises(ConfigurationError, match="wct-"):
            VmSpec(name)
    with pytest.raises(ConfigurationError, match="duration"):
        VmSpec("wct-x", hours=48)


def test_create_args_make_a_spot_vm_that_stops_itself():
    args = VmSpec("wct-x", hours=8).create_args()
    joined = " ".join(args)
    for part in ("--provisioning-model SPOT", "--instance-termination-action STOP", "--max-run-duration 8h",
                 "type=nvidia-tesla-t4,count=1", "--machine-type n1-highmem-8", "--boot-disk-size 250GB"):  # fmt: skip
        assert part in joined
    assert "--accelerator" not in VmSpec("wct-x", gpus=0).create_args()


def test_every_call_runs_as_the_pinned_account_and_project():
    fake = FakeGcloud()
    vm = RowsVm(VmSpec("wct-x"), Gcloud(fake, TARGET))
    vm.create()
    assert fake.commands()[-1] == "compute instances create"
    for _, env in fake.calls:
        assert env["CLOUDSDK_CORE_ACCOUNT"] == ACCOUNT
        assert env["CLOUDSDK_CORE_PROJECT"] == PROJECT


def test_wrong_account_or_existing_vm_stop_creation_and_deletion():
    wrong = FakeGcloud(account="someone@else.example")
    with pytest.raises(GcloudError, match="not"):
        RowsVm(VmSpec("wct-x"), Gcloud(wrong, TARGET)).create()
    assert "compute instances create" not in wrong.commands()
    with pytest.raises(GcloudError, match="not"):
        RowsVm(VmSpec("wct-x"), Gcloud(wrong, TARGET)).delete()
    assert "compute instances delete" not in wrong.commands()
    existing = FakeGcloud(status="RUNNING")
    with pytest.raises(GcloudError, match="exists"):
        RowsVm(VmSpec("wct-x"), Gcloud(existing, TARGET)).create()


def test_start_restarts_a_stopped_vm_and_guards_against_a_second_job():
    fake = FakeGcloud(status="TERMINATED")
    RowsVm(VmSpec("wct-x"), Gcloud(fake, TARGET)).start("wct-rows-v2-wells", stop_when_done=True)
    assert "compute instances start" in fake.commands()
    ssh = fake.calls[-1][0]
    command = ssh[ssh.index("--command") + 1]
    assert "pgrep -f '[r]ows_job.sh'" in command
    assert "rows_job.sh wct-rows-v2-wells stop" in command


def test_push_needs_a_built_kernel_and_copies_the_token_only_when_given(tmp_path: Path):
    fake = FakeGcloud(status="RUNNING")
    vm = RowsVm(VmSpec("wct-x"), Gcloud(fake, TARGET))
    with pytest.raises(ConfigurationError, match=r"script\.py"):
        vm.push(tmp_path, tmp_path / "job.sh")
    (tmp_path / "script.py").write_text("")
    vm.push(tmp_path, tmp_path / "job.sh")
    assert not any("kaggle.json" in " ".join(a) for a, _ in fake.calls)
    vm.push(tmp_path, tmp_path / "job.sh", tmp_path / "token.json")
    assert any(a[-1] == "wct-x:~/.kaggle/kaggle.json" for a, _ in fake.calls)


def test_cli_refuses_to_create_without_the_owners_yes(monkeypatch, capsys):
    monkeypatch.setenv(ACCOUNT_VAR, ACCOUNT)
    monkeypatch.setenv(PROJECT_VAR, PROJECT)
    assert cli.main(["gcp", "create", "--name", "wct-x"]) == 2
    assert "owner's yes" in capsys.readouterr().err


def test_target_comes_from_the_environment():
    assert GcpTarget.from_env({ACCOUNT_VAR: ACCOUNT, PROJECT_VAR: PROJECT}) == TARGET
    for env in ({}, {ACCOUNT_VAR: ACCOUNT}, {ACCOUNT_VAR: " ", PROJECT_VAR: PROJECT}):
        with pytest.raises(ConfigurationError, match=ACCOUNT_VAR):
            GcpTarget.from_env(env)
