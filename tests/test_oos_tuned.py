import json

import pytest

from brent import config as C, ms, oos, paths


@pytest.fixture
def env(tmp_path, monkeypatch, sim_panel):
    for name in ("CHECKPOINTS", "FORECASTS", "FITS", "FROZEN"):
        d = tmp_path / name.lower()
        d.mkdir()
        monkeypatch.setattr(paths, name, d)
    monkeypatch.setattr(C, "PHI_SWITCHING", False)
    monkeypatch.setattr(C, "SPEC_FROZEN", True)
    return sim_panel(n=1140, beta=1.0), [ms.make_specs(False)["M1"]], ("HAR",)


def test_tuned_run_needs_its_freeze_file(env):
    p, specs, bm = env
    late = oos.origins("2019-01-04", "2019-01-04")
    with pytest.raises(RuntimeError, match="spec_freeze_tuned"):
        oos.run_oos(p, "tuned", specs, benchmarks=bm, origins=late)
    (paths.FROZEN / "spec_freeze_tuned.json").write_text(json.dumps({"settings_hash": "deadbeef"}))
    with pytest.raises(RuntimeError, match="settings_hash"):
        oos.run_oos(p, "tuned", specs, benchmarks=bm, origins=late)


def test_freeze_tuned_writes_hash_and_weight(env):
    h = oos.settings_hash(env[1], env[2], C.IRAN_VAR)
    d = oos.freeze_tuned(h, 0.3)
    saved = json.loads((paths.FROZEN / "spec_freeze_tuned.json").read_text())
    assert saved["settings_hash"] == h and saved["combo_weight"] == 0.3 and d["git_hash"]
