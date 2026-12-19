import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "trainer"))

from train import DQNAgent, OBS_DIM, featurize, parse_args  # noqa: E402


def sample_obs():
    return {
        "type": "obs", "percent": 12.5, "reward": 0.1, "done": False,
        "player": {"y": 150, "vy": 300, "vx": 311, "rotation": 45,
                   "on_ground": False, "holding": True, "ship": False},
        "objects": [[8, 2, 120, -45, 30, 30], [1, 0, 300, -75, 30, 30],
                    [36, 11, 200, 30, 30, 30]],
    }


def test_featurize_shape_and_flags():
    vec = featurize(sample_obs())
    assert vec.shape == (OBS_DIM,)
    assert np.all(np.isfinite(vec))
    # Primer objeto: pincho (hazard) a dx=120.
    base = 21
    assert vec[base] == 1.0          # presente
    assert vec[base + 5] == 1.0      # hazard
    assert vec[base + 11 + 6] == 1.0  # segundo objeto: sólido
    assert vec[base + 22 + 7] == 1.0  # tercer objeto: orbe


def test_agent_learns_and_checkpoint_roundtrip(tmp_path):
    args = parse_args(["--warmup", "10", "--batch", "16", "--train-every", "1",
                       "--checkpoint", str(tmp_path / "ckpt.npz")])
    agent = DQNAgent(args)
    rng = np.random.default_rng(0)
    for _ in range(64):
        state = rng.standard_normal(OBS_DIM).astype(np.float32)
        agent.remember(state, int(rng.integers(0, 2)), 1.0, state, False)
    agent.total_steps = 64
    loss = agent.maybe_train()
    assert loss is not None and np.isfinite(loss)

    agent.episode = 3
    agent.best_percent = 42.0
    agent.save(args.checkpoint)
    clone = DQNAgent(args)
    assert clone.load(args.checkpoint)
    assert clone.episode == 3
    assert clone.best_percent == 42.0
    for key in agent.online.params:
        assert np.allclose(agent.online.params[key], clone.online.params[key])
