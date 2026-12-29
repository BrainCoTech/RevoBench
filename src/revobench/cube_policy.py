"""Right-hand LSTM using joint feedback and measured cube geometry."""

import numpy as np

PALM_OFFSET = np.array([0.0155, 0, 0.055])
CUBE_OFFSET = np.array([0.037, 0.012, 0.045])

# Palm-up cradle in viewer order (thumb, index, middle, ring, little).
# fmt: off
HAND_INIT = np.array([
    0.583078356269, 0.0116701664688, 0.590486468022, 0.463951323755, 1.16775977431,
    1.71171779913e-6, 0.453380952228, 0.850329829885, 0.452895605323,
    1.36349624456e-5, 0.456191410351, 0.911620894699, 0.267921344306,
    2.59771987035e-5, 0.603763078248, 1.15956498145, 0.140735253622,
    1.78771481722e-5, 1.21525515950, 0.823231126211, 0.362524231294,
])
# fmt: on

# A square center sticker has four indistinguishable orientations. Sample a
# fixed set of phase origins for the six hinges, shared across all scrambles.
PHASES = np.random.default_rng(0).integers(0, 4, (24, 6)) * np.pi / 2


def phase_observations(obs):
    """Change only the absolute hinge phases in the teacher's 104 inputs."""
    batch = np.tile(obs, (len(PHASES), 1))
    angles = np.arctan2(obs[57:63], obs[63:69]) + PHASES
    batch[:, 57:63] = np.sin(angles)
    batch[:, 63:69] = np.cos(angles)
    return batch


class CubePolicy:
    """Run at 20 Hz with one recurrent state per observation stream."""

    def __init__(self, path, initial, limits):
        from pickle import UnpicklingError

        try:
            self._load(path, initial, limits)
        except (OSError, EOFError, UnpicklingError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError("Incompatible cube policy checkpoint") from exc

    def _load(self, path, initial, limits):
        import torch
        from torch import nn

        from .physics import joint_names

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        contract = checkpoint["infos"]["action_contract"]
        joints = list(joint_names("right"))[7:]
        names = contract["joint_names"]
        schema = contract["observation_schema"]
        if sorted(names) != sorted(joints) or schema != "revo3_robogym_cube_104_v3":
            raise ValueError("Incompatible cube policy checkpoint")
        self.order = [joints.index(n) for n in names]
        self.low, high = np.asarray(contract["joint_limits_rad"], dtype=float).T
        self.span = high - self.low
        self.bounds = np.asarray(limits).T
        self.target = np.array(initial, dtype=float)
        self.action = np.zeros(21)
        self.warmup = round(20 * contract["warmup_time_s"])
        self.hidden = None

        weights = checkpoint["actor_state_dict"]
        self.mean = weights["obs_normalizer._mean"].float()
        self.scale = weights["obs_normalizer._std"].float() + 0.01
        with torch.device("cpu"):
            self.rnn = nn.LSTM(104, 512)
            self.head = nn.Sequential(
                nn.Linear(512, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 42),
            )
        for module, prefix in ((self.rnn, "rnn.rnn."), (self.head, "mlp.")):
            module.load_state_dict({k: weights[prefix + k] for k in module.state_dict()})
            module.eval()

    def restart(self, q, warmup):
        """Reacquire the current grip without carrying over a stalled command."""
        self.hidden = None
        self.action.fill(0)
        self.target = np.array(q, dtype=float)
        self.warmup = warmup

    def infer(self, q, pos_palm, features, *, average_phases=False):
        import torch

        # The teacher expects middle finger first, including its action history.
        measured = 2 * (np.asarray(q, dtype=float)[self.order] - self.low) / self.span - 1
        goal = 2 * (self.target[self.order] - self.low) / self.span - 1
        obs = np.concatenate((measured, measured - goal, pos_palm, features, self.action))
        if obs.shape != (104,) or not np.isfinite(obs).all():
            raise ValueError("Invalid cube policy observation")
        if average_phases:
            obs = phase_observations(obs)
        with torch.inference_mode():
            x = (torch.from_numpy(obs.astype(np.float32)) - self.mean) / self.scale
            output, self.hidden = self.rnn(x.reshape(1, -1, 104), self.hidden)
            actions = self.head(output[0])[:, :21].numpy().astype(float)
            action = actions.mean(axis=0)
        if not np.isfinite(action).all():
            raise ValueError("Invalid cube policy joint command")
        self.action = np.clip(action, -1, 1)
        # Warm up from the measured posture on reset or after a regrasp.
        if self.warmup:
            self.warmup -= 1
        else:
            self.target[self.order] = self.low + 0.5 * (self.action + 1) * self.span
        return np.clip(self.target, *self.bounds)
