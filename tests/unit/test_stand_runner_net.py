"""Stand-net runner: the agent.yaml pin, the rsl_rl shim against the real rsl_rl, the checkpoint sha check and the
golden (the smoke capture's stand rows through the runner's net path)."""
from __future__ import annotations

import hashlib
import json

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)


@pytest.fixture(scope="module")
def trainer():
    return S.trainer_fixture()


def test_agent_json_is_pinned_to_the_run_agent_yaml():
    from snr import layout

    doc = json.loads(layout.AGENT_JSON.read_text())
    assert doc["source_sha256"] == "0a183e1b322f998786ebeb082134b5363ca624e346b2285a460506e451b1c9bb"
    a = doc["agent"]
    assert a["policy"]["class_name"] == "CrabHexActorCriticRMA" and a["estimator"]["num_prop"] == 75
    assert a["estimator"]["num_scan"] == 132 and a["estimator"]["num_priv_explicit"] == 9
    assert a["policy"]["actor"]["num_hist"] == 10
    if not S.AGENT_YAML.exists():
        pytest.skip("agent.yaml not on this machine")
    raw = S.AGENT_YAML.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == doc["source_sha256"]
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(raw) == a


def test_priv_columns_from_the_cfg(trainer):
    from snr import netpath

    dc = trainer[0]
    assert dc.priv_cols(netpath.load_agent_cfg()) == (207, 216, 75, 10)


def test_shim_matches_the_real_rsl_rl():
    torch = pytest.importorskip("torch")
    from snr import netpath

    if not netpath.real_rsl_rl_available():
        pytest.skip("no real rsl_rl in this venv (the shim path is exercised by the golden test)")
    real = pytest.importorskip("rsl_rl.utils")
    names = ["elu", "selu", "relu", "crelu", "lrelu", "tanh", "sigmoid", "softplus", "gelu", "swish", "mish",
             "identity", "ELU", "Tanh"]
    x = torch.linspace(-3, 3, 41)
    for n in names:
        a, b = real.resolve_nn_activation(n), netpath.resolve_nn_activation(n)
        assert type(a) is type(b), n
        assert torch.equal(a(x), b(x)), n
    for bad in ("nope", "leaky"):
        with pytest.raises(ValueError):
            real.resolve_nn_activation(bad)
        with pytest.raises(ValueError):
            netpath.resolve_nn_activation(bad)


def test_shim_install_and_remove(monkeypatch):
    import sys

    from snr import netpath

    saved = {k: sys.modules.get(k) for k in ("rsl_rl", "rsl_rl.utils")}
    try:
        for k in saved:
            sys.modules.pop(k, None)
        assert netpath.install_rsl_rl_shim(force=True) == "shim"
        from rsl_rl.utils import resolve_nn_activation  # noqa: PLC0415

        assert resolve_nn_activation is netpath.resolve_nn_activation
        netpath.remove_rsl_rl_shim()
        assert "rsl_rl" not in sys.modules or not getattr(sys.modules["rsl_rl"], "__snr_shim__", False)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_checkpoint_sha_is_checked(trainer, tmp_path):
    from snr import netpath

    p = tmp_path / "x.pt"
    p.write_bytes(b"not a checkpoint")
    with pytest.raises(RuntimeError, match="sha256"):
        netpath.StandNet(p, "0" * 64)
    with pytest.raises(RuntimeError, match="no checkpoint sha256"):
        netpath.StandNet(p, "")


def test_golden_smoke_capture_through_the_runner_net_path(trainer):
    torch = pytest.importorskip("torch")
    if not S.CAPTURE.exists():
        pytest.skip("smoke_capture.pt not on this machine")
    from snr import netpath

    cap = torch.load(str(S.CAPTURE), map_location="cpu", weights_only=False)
    net = netpath.StandNet(cap["ckpt"], cap["ckpt_sha256"], deadband=float(cap["residual_deadband"]))
    e = cap["stand_eff"]
    assert int(e.sum()) == 570
    out = net.forward(cap["obs"][e].float(), cap["h_lim"][e], restoring=cap["restoring"][e])
    g = cap["actions_trainer"][e]
    d = (out.a_stand - g).abs()
    assert float(d[:, :6].max()) <= 1e-4 and float(d[:, 6:].max()) <= 1e-5
    zr = (out.a_stand.double() - out.q18)[:, 6:] == 0
    zg = (g.double() - out.q18)[:, 6:].abs() < 1e-7
    assert torch.equal(zr, zg)
