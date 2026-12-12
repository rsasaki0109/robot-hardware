# SPDX-License-Identifier: Apache-2.0
import pytest

from rhw.pipeline import run


@pytest.fixture(scope="session")
def q1_build(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    report = run("q1", out_root=out, step=True, sim=True, interference=True, ros2=True)
    return out / "q1", report
