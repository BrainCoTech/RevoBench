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


class CubePolicy:
    """One recurrent state per scramble. Run at 20 Hz and hold targets for three ticks."""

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

    def infer(self, q, pos_palm, features):
        import torch

        # The teacher expects middle finger first, including its action history.
        measured = 2 * (np.asarray(q, dtype=float)[self.order] - self.low) / self.span - 1
        goal = 2 * (self.target[self.order] - self.low) / self.span - 1
        obs = np.concatenate((measured, measured - goal, pos_palm, features, self.action))
        if obs.shape != (104,) or not np.isfinite(obs).all():
            raise ValueError("Invalid cube policy observation")
        with torch.inference_mode():
            x = (torch.from_numpy(obs.astype(np.float32)) - self.mean) / self.scale
            output, self.hidden = self.rnn(x.reshape(1, 1, 104), self.hidden)
            action = self.head(output[0])[0, :21].numpy().astype(float)
        if not np.isfinite(action).all():
            raise ValueError("Invalid cube policy joint command")
        self.action = np.clip(action, -1, 1)
        # Run the LSTM for 0.4 s while maintaining the measured reset posture.
        if self.warmup:
            self.warmup -= 1
        else:
            self.target[self.order] = self.low + 0.5 * (self.action + 1) * self.span
        return np.clip(self.target, *self.bounds)
