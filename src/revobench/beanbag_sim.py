"""Standalone MuJoCo scene for the beanbag skills, with a 60 Hz RGB/touch interface."""

import lzma
from functools import wraps
from pathlib import Path

import mujoco as mj
import numpy as np

MODEL = Path(__file__).with_name("models") / "beanbag_toss.mjb.xz"
HANDS = ("right", "left")
ZONES = ("thumb", "index", "middle", "ring", "little", "palm")


def _runtime_errors(func):
    """Let the viewer offer Reset after a failed GL context or physics step."""

    @wraps(func)
    def run(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (mj.FatalError, mj.UnexpectedError, FloatingPointError, ImportError) as exc:
            raise RuntimeError(f"Beanbag simulation failed: {exc}") from exc

    return run


class BeanbagSim:
    """Keep physics diagnostics separate from the two policy observations."""

    @_runtime_errors
    def __init__(self):
        name = MODEL.stem
        with lzma.open(MODEL) as stream:
            self.model = m = mj.MjModel.from_binary_path(
                name, assets={name: stream.read()}
            )
        self.data = d = mj.MjData(m)
        joints = m.numeric("joint_ids").data.astype(int)
        self.joint_names = tuple(m.joint(i).name for i in joints)
        self._qpos = m.jnt_qposadr[joints]
        self._dof = m.jnt_dofadr[joints]
        self._ctrl = np.array([m.actuator(n).id for n in self.joint_names])
        self.lo, self.hi = m.jnt_range[joints].T
        self._speed = m.numeric("speed_limits").data
        self.home = m.numeric("home").data
        self.bag = d.joint("bag_free")
        self._bag_id = m.body("beanbag").id
        self._desk = m.geom("desk")
        self._palms = [m.body(f"{h}_hand_base_link").id for h in HANDS]
        self._mount = d.body("head_oak_link")
        self._channels = {}
        for i in range(m.nbody):
            parts = m.body(i).name.split("_", 2)
            if len(parts) != 3:
                continue
            hand, zone, _ = parts
            if zone == "hand":
                zone = "palm"
            if hand in HANDS and zone in ZONES:
                self._channels[i] = (HANDS.index(hand), ZONES.index(zone))
        self._force = np.empty(6)
        self._renderer = None
        self._options = mj.MjvOption()
        self._options.flags[mj.mjtVisFlag.mjVIS_CONVEXHULL] = True
        self.reset()

    @property
    def q(self):
        """Measured joint positions in command order, for auditing."""
        return self.data.qpos[self._qpos]

    @_runtime_errors
    def reset(self, side="right", xy=None):
        """Seat a free bag above a palm or within the reachable tabletop region."""
        if side not in (*HANDS, "table"):
            raise ValueError("Expected 'right', 'left' or 'table'")
        if side != "table" and xy is not None:
            raise ValueError("Only table starts take xy")
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[self._qpos] = d.ctrl[self._ctrl] = self.home
        mj.mj_forward(m, d)
        if side == "table":
            xy = np.asarray((0.040, 0.540) if xy is None else xy, dtype=float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError("Expected a finite pair of tabletop coordinates")
            x, y = xy
            if not (0.003 <= abs(x) <= 0.055 and 0.530 <= y <= 0.553):
                raise ValueError("Outside the reachable tabletop region")
            top = self._desk.pos[2] + self._desk.size[2]
            radius = m.geom("bag").size[0]
            self.bag.qpos[:3] = [x, y, top + radius + 0.001]
        else:
            palm = self._palms[HANDS.index(side)]
            axes = d.xmat[palm].reshape(3, 3)
            if axes[2, 0] < 0.94:
                raise ValueError("Palm is not upright")
            offset = [0.077, 0.005 if side == "right" else -0.005, 0.096]
            self.bag.qpos[:3] = d.xpos[palm] + axes @ offset
        mj.mj_forward(m, d)
        if d.ncon:
            raise ValueError("Reset placed the bag or robot in collision")
        self.surface = np.zeros((8, 3))

    def _camera(self):
        if self._renderer is None:
            quality = self.model.vis.quality
            old = quality.offsamples
            try:
                quality.offsamples = 0
                self._renderer = mj.Renderer(self.model, height=192, width=256)
            finally:
                quality.offsamples = old
        self._renderer.update_scene(self.data, scene_option=self._options)
        view = self._renderer.scene
        view.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        view.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
        pos = self._mount.xpos
        axes = self._mount.xmat.reshape(3, 3)
        top = 0.01 * 15.716 / (2 * 18.0)
        for eye in view.camera:
            eye.pos[:] = pos
            eye.forward[:] = axes[:, 0]
            eye.up[:] = axes[:, 2]
            eye.frustum_near, eye.frustum_far = 0.01, 100.0
            eye.frustum_center = 0
            eye.frustum_bottom, eye.frustum_top = -top, top
        for light in view.lights[: view.nlight]:
            if light.headlight:
                light.pos[:] = pos
                light.dir[:] = axes[:, 0]
                light.ambient[:] = 0.42
                light.diffuse[:] = 0.56
                light.specular[:] = 0.14
        return self._renderer.render()

    def _contacts(self, zones=None, row=None, surface=None):
        m, d = self.model, self.data
        for j, (a, b) in enumerate(m.geom_bodyid[d.contact.geom]):
            if self._bag_id not in (a, b):
                if row is not None and (
                    a not in self._channels
                    or b not in self._channels
                    or self._channels[a][0] != self._channels[b][0]
                ):
                    row[8] = 1
                continue
            target = self._channels.get(b if a == self._bag_id else a)
            mj.mj_contactForce(m, d, j, self._force)
            normal = max(0.0, self._force[0])
            if target is not None:
                if zones is not None:
                    zones[target] += normal
                if row is not None:
                    row[3 + target[0]] += normal
                    row[5 + target[0]] = 1
            elif row is not None:
                row[7] = 1
                if self._desk.id in d.contact.geom[j]:
                    surface[0] = 1
                    surface[1] += normal
                else:
                    surface[2] = 1

    @_runtime_errors
    def observe(self):
        """Return pre-command RGB uint8 and right/left normal loads in N by zone."""
        normal = np.zeros((2, 6))
        self._contacts(zones=normal)
        return self._camera(), normal

    @_runtime_errors
    def step(self, action):
        """Apply 56 absolute radians for eight 480 Hz ticks.

        Audit columns are bag xyz, two hand loads, two touch flags, non-hand bag
        contact, robot collision and two palm-local xyz vectors. The corresponding
        surface columns are desk touch, desk load (N), non-hand robot link touch.
        """
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (56,) or not np.isfinite(command).all():
            raise ValueError("Expected 56 finite joint targets")
        if np.any(command < self.lo - 1e-5) or np.any(command > self.hi + 1e-5):
            raise ValueError("Joint target outside limits")
        m, d = self.model, self.data
        d.ctrl[self._ctrl] = command
        trace = np.zeros((8, 15))
        self.surface = np.zeros((8, 3))
        for row, surface in zip(trace, self.surface):
            mj.mj_step(m, d)
            v = d.qvel[self._dof]
            limited = np.clip(v, -self._speed, self._speed)
            if np.any(v != limited):
                d.qpos[self._qpos] += (limited - v) * m.opt.timestep
                d.qvel[self._dof] = limited
            # Contacts and transforms left by mj_step describe the same instant.
            row[:3] = d.xpos[self._bag_id]
            delta = row[:3] - d.xpos[self._palms]
            axes = d.xmat[self._palms].reshape(2, 3, 3)
            row[9:] = np.einsum("bi,bij->bj", delta, axes).ravel()
            self._contacts(row=row, surface=surface)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("Invalid MuJoCo integration")
        mj.mj_forward(m, d)
        return trace

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
