"""Run RevoSim's MT sensors on the current USD poses, without stepping the scene."""

from types import SimpleNamespace as State

import numpy as np
import torch
import trimesh
import warp as wp
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse
from isaaclab.utils.warp import raycast_dynamic_meshes
from pxr import Gf, Usd, UsdGeom, Vt
from revosim.resources import (
    ASSETS,
    BACKEND_ORDER,
    SIDES,
    model_manifest,
    release_layout,
)
from revosim.tactile import make_tactile_cfg
from revosim.tactile.backend_cfg import build_hand
from revosim.tactile.backends import observations as obs
from revosim.tactile.backends.pressure_taxel_map import (
    PressureCalibration,
    calibrate_penetration,
)
from revosim.tactile.backends.sharpa_tacmap_link_surface import SharpaTacmapLinkSurface
from revosim.tactile.backends.utils import _triangulate_faces, create_primitive_mesh
from revosim.tactile.backends.warp_sdf_tactile_sensor import mesh_distance_kernel
from revosim.tactile.tactile_sensor import _Scene

from . import ROBOT

DEVICE = "cuda:0"


def tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def pose(matrix):
    q = matrix.ExtractRotationQuat().GetNormalized()
    return [*matrix.ExtractTranslation(), q.GetReal(), *q.GetImaginary()]


def geometry(prim):
    if prim.IsA(UsdGeom.Mesh):
        return trimesh.Trimesh(
            prim.GetAttribute("points").Get(), _triangulate_faces(prim), process=False
        )
    mesh = create_primitive_mesh(prim)
    if prim.IsA(UsdGeom.Cylinder):
        axis = prim.GetAttribute("axis").Get()
        mesh.apply_transform(
            trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)["XYZ".index(axis)])
        )
    return mesh


def gpu_mesh(mesh, winding=False):
    return wp.Mesh(
        points=wp.array(mesh.vertices, dtype=wp.vec3, device=DEVICE),
        indices=wp.array(mesh.faces.ravel(), dtype=wp.int32, device=DEVICE),
        support_winding_number=winding,
    )


class Rays(SharpaTacmapLinkSurface):
    """Use RevoSim's ray caster on a single, explicitly supplied link pose."""

    def __init__(self, cfg, links, surface):
        super().__init__(cfg)
        self.slot = links.index(cfg.prim_path.rsplit("/", 1)[1])
        self.surface = surface
        self._clear_callbacks()
        self._device, self._num_envs = DEVICE, 1
        self._view = State(count=1)
        self._mesh_views = ()
        self._initialize_rays_impl()

    def bind(self, mesh):
        self._mesh_ids_wp = wp.array2d([[mesh.id]], dtype=wp.uint64, device=DEVICE)

    def _compute_view_world_poses(self, view, env_ids):
        return view.pose.split([3, 4], -1)

    def update(self, dt=0, force_recompute=False):
        # RevoSim requests each sensor separately. Object hits are already
        # populated together for this pose. Pad references use the full caster.
        if self.surface:
            self._update_buffers_impl(self._ALL_INDICES)

    @property
    def data(self):
        return self._data


class ObjectRays:
    """Cast the five TacMap and five marker grids against one hand's target."""

    def __init__(self, rays):
        self.grids = [r for r in rays if not r.surface]
        self.max_distance = self.grids[0].cfg.max_distance
        if any(
            r.cfg.max_distance != self.max_distance
            or r.cfg.ray_hit_index != 1
            or r.cfg.use_ray_hit_index_layout
            for r in self.grids
        ):
            raise ValueError("Batched object grids require first hits at a common range")
        self.sizes = [r.num_rays for r in self.grids]
        self.starts = torch.cat([r.ray_starts_att for r in self.grids], dim=1)
        self.directions = torch.cat([r.ray_directions_att for r in self.grids], dim=1)
        self.offsets = torch.cat([r._offset_pos for r in self.grids])
        self.rotations = torch.cat([r._offset_quat for r in self.grids])
        self.slots = torch.tensor([r.slot for r in self.grids], device=DEVICE)
        self.grid_ids = torch.arange(len(self.grids), device=DEVICE).repeat_interleave(
            torch.tensor(self.sizes, device=DEVICE)
        )

    def link_origins(self):
        """Ray origins in each pad's link frame, grouped by finger slot."""
        ids = self.grid_ids
        starts = quat_apply(self.rotations[ids], self.starts) + self.offsets[ids]
        return starts[0].cpu().numpy(), self.slots[ids].cpu().numpy()

    def cast(self, states, obj):
        pads = states[self.slots]
        pos, quat = combine_frame_transforms(pads[:, :3], pads[:, 3:], self.offsets, self.rotations)
        q = quat[self.grid_ids]
        hits, depth, *_ = raycast_dynamic_meshes(
            quat_apply(q, self.starts) + pos[self.grid_ids],
            quat_apply(q, self.directions),
            mesh_ids_wp=self.grids[0]._mesh_ids_wp,
            mesh_positions_w=obj[None, None, :3],
            mesh_orientations_w=obj[None, None, 3:],
            max_dist=self.max_distance,
            return_distance=True,
        )
        # RevoSim consumes only the pose, world hits and raw metric depth
        # from object grids. Preserve its zero values for missed rays.
        finite = torch.isfinite(depth)
        hits = torch.where((finite & (depth > 0))[..., None], hits, 0)
        depth = torch.where(finite, depth, 0)
        for i, (r, points, raw) in enumerate(
            zip(self.grids, hits.split(self.sizes, 1), depth.split(self.sizes, 1))
        ):
            r.data.pos_w, r.data.quat_w = pos[i : i + 1], quat[i : i + 1]
            r.ray_hits_w = points
            r.data.output["distance_along_normal_raw"] = raw[..., None]


class Pressure:
    """RevoSim surface samples and their corresponding RevoBench MT channels."""

    def __init__(self, stage, ref, side):
        groups = release_layout(side, "MT")
        self.links, self.regions, centers, kernels = [], [], [], []
        params = model_manifest()["pressure_presets"]["diffusion"]
        self.blend = params.pop("blend")
        cache = UsdGeom.XformCache()
        for g in groups:
            name = g["link"]
            body = name.replace("_touch_link", "_Link").replace("_DIP_link", "_DIP_Link")
            if g["region"] == "palm":
                body = f"{side}_hand_base_link"
            self.links.append(stage.GetPrimAtPath(f"{ROBOT}/{body}"))
            self.regions.extend([g["region"]] * len(g["ids"]))
            # Only the 2D display uses the reference hand in its open pose.
            m = np.asarray(cache.GetLocalToWorldTransform(ref.GetPrimAtPath("/Revo3/" + name)))
            centers.append(np.asarray(g["centers_local_m"]) @ m[:3, :3] + m[3, :3])
            kernels.append(
                obs.build_pressure_rl_diffusion_kernel(
                    g["points_local_m"], g["normals_local"], device=DEVICE, **params
                )
            )
        self.centers = np.concatenate(centers)
        self.points = np.concatenate([g["points_local_m"] for g in groups])
        self.link_ids = np.repeat(np.arange(len(groups)), [len(g["ids"]) for g in groups])
        self.kernel = torch.block_diag(*kernels)
        # Preserve MT channel order. Side samples with the same parent share a channel.
        by_region = {g["region"]: g for g in groups}
        order = [
            f"{f}_{r}"
            for f in ("middle", "thumb", "index", "ring", "little")
            for r in ("tip", "pip", "mcp")
        ] + ["palm"]
        channels = {}
        self.channel = np.empty(len(self.points), dtype=int)
        for region in order:
            g = by_region[region]
            for i, name in enumerate(g["ids"], g["start"]):
                parent = name.removesuffix("_link").partition("_sub_")[0]
                self.channel[i] = channels.setdefault(parent, len(channels))
        self.counts = np.bincount(self.channel)
        if len(self.counts) != 451:
            raise ValueError(f"Unexpected MT channel count for {side}")

    def read(self, cache, inverse, mesh):
        # All links share one Warp query. Diffusion stays inside each pad.
        transforms = np.array([cache.GetLocalToWorldTransform(p) * inverse for p in self.links])
        m = transforms[self.link_ids]
        points = tensor(np.einsum("ni,nij->nj", self.points, m[:, :3, :3]) + m[:, 3, :3])
        distance = torch.empty(len(points), device=DEVICE)
        wp.launch(
            mesh_distance_kernel,
            dim=len(points),
            device=DEVICE,
            inputs=[
                wp.from_torch(points, dtype=wp.vec3),
                mesh.id,
                mesh.indices,
                mesh.points,
                0.2,
                1,
                0,
                wp.from_torch(distance),
            ],
        )
        _, raw = calibrate_penetration((-distance).clamp_min(0), PressureCalibration())
        self.samples = (
            obs.diffuse_pressure_rl_values(raw[None], self.kernel, blend=self.blend)[0]
            .cpu()
            .numpy()
        )
        return (np.bincount(self.channel, weights=self.samples) / self.counts).astype(np.float32)


class Hand:
    def __init__(self, stage, side):
        cfg = make_tactile_cfg(
            robot_prim_path=ROBOT,
            hands=(side,),
            variant="MT",
            pressure=False,
            rgb=False,
            object_sample_count=8192,
        )
        configs, self.cfg, _ = build_hand(cfg, side)
        self.links = self.cfg["hydroshear_marker_finger_link_names"]
        self.rays = {
            name: Rays(c, self.links, name.endswith("_surface")) for name, c in configs.items()
        }
        self.objects = ObjectRays(self.rays.values())
        starts, slots = self.objects.link_origins()
        self.pads, self.centers = {}, []
        self.reach = np.zeros(len(self.links))
        # The middle finger has a different rubber-link origin. Register each
        # RevoSim mesh against the identical vertices of its displayed MT pad.
        ref = Usd.Stage.Open(str(ASSETS / f"hands/revo3_{side}_bionic_silver.usda"))
        for i, link in enumerate(self.links):
            dip = stage.GetPrimAtPath(f"{ROBOT}/{link.replace('_rubber_link', '_Link')}")
            visible = dip.GetChild("mt_visuals").GetChild(link + "_0")
            rubber = ref.GetPrimAtPath("/Revo3/" + link)
            mesh = geometry(next(p for p in Usd.PrimRange(rubber) if p.IsA(UsdGeom.Mesh)))
            vertices = np.asarray(visible.GetAttribute("points").Get())
            if not np.allclose(np.ptp(vertices, axis=0), mesh.extents, atol=1e-7):
                raise ValueError(f"RevoSim pad geometry differs from {link}")
            offset = vertices.min(axis=0) - mesh.bounds[0]
            self.pads[link] = dip, Gf.Matrix4d().SetTranslate(Gf.Vec3d(*offset)), gpu_mesh(mesh)

            # Enclose the rubber and both calibrated grids. Leave a full ray
            # length beyond the pad to cover HydroShear's pre-contact history.
            points = np.vstack((mesh.vertices, starts[slots == i]))
            center = (points.min(0) + points.max(0)) / 2
            self.centers.append(Gf.Vec3d(*center))
            self.reach[i] = (
                np.linalg.norm(points - center, axis=1).max() + self.objects.max_distance
            )
        self.pressure = Pressure(stage, ref, side)

    def bind(self, target, mesh):
        scene = _Scene(self.rays)
        scene["robot"] = State(body_names=self.links, data=State())
        scene["object"] = State(cfg=State(prim_path=str(target.GetPath())), data=State())
        self.env = State(
            scene=scene,
            num_envs=1,
            device=DEVICE,
            common_step_counter=0,
            episode_length_buf=torch.zeros(1, device=DEVICE, dtype=torch.long),
        )
        for ray in self.rays.values():
            ray.bind(self.pads[self.links[ray.slot]][2] if ray.surface else mesh)

    def _adaptive_local_tacmap(self, env):
        """Build all active fingertip ROIs and cast their object rays once."""
        cfg = self.cfg
        object_names = tuple(str(name) for name in cfg.get("tacmap_sensor_names", ()))
        surface_names = tuple(
            str(name) for name in cfg.get("tacmap_surface_sensor_names", ())
        )
        finger_names = tuple(
            str(name) for name in cfg.get("hydroshear_marker_finger_link_names", ())
        )
        sensor_count = len(self.links)
        max_distance_m = float(cfg.get("local_tacmap_max_distance_m", 0.05))
        if not (
            len(object_names) == len(surface_names) == len(finger_names) == sensor_count
        ):
            raise RuntimeError(
                "Tactile TacMap sensor configuration does not cover all fingers"
            )

        obs.tacmap_rl_obs(
            env,
            tacmap_sensor_names=object_names,
            tacmap_surface_sensor_names=surface_names,
            tacmap_rows=int(cfg.get("tacmap_rows", 32)),
            tacmap_cols=int(cfg.get("tacmap_cols", 24)),
            cache_aux_fields=True,
            contact_shell_m=float(cfg.get("tacmap_contact_shell_m", 0.0)),
        )
        reset_epoch = int(getattr(env, "_rl_ours_tactile_reset_epoch", 0))
        env._rl_ours_tacmap_cache_epoch = reset_epoch
        coarse = env._rl_tacmap_penetration_m

        local_rows = int(cfg.get("local_tacmap_rows", 25))
        local_cols = int(cfg.get("local_tacmap_cols", 40))
        reference = obs._initialize_local_tacmap_reference(
            env,
            tacmap_surface_sensor_names=surface_names,
            finger_link_names=finger_names,
            marker_layout_path=cfg["hydroshear_marker_layout_path"],
            coarse_rows=int(cfg.get("tacmap_rows", 32)),
            coarse_cols=int(cfg.get("tacmap_cols", 24)),
            reference_rows=int(cfg.get("local_tacmap_reference_rows", 240)),
            reference_cols=int(cfg.get("local_tacmap_reference_cols", 320)),
            max_distance_m=max_distance_m,
        )

        local_depth = torch.zeros(
            (env.num_envs, sensor_count, local_rows, local_cols),
            device=env.device,
            dtype=torch.float32,
        )
        local_roi = torch.zeros(
            (env.num_envs, sensor_count, 4),
            device=env.device,
            dtype=torch.float32,
        )
        local_active = torch.zeros(
            (env.num_envs, sensor_count), device=env.device, dtype=torch.bool
        )
        pixel_indices = torch.zeros(
            (env.num_envs, sensor_count, local_rows, local_cols),
            device=env.device,
            dtype=torch.long,
        )

        # The coarse TacMap already contains the calibrated surface/object
        # distance difference. Transfer only five booleans to choose the
        # compact ray batch. The output tensors stay fixed-size on the GPU.
        roi_data = {}
        for finger_index in range(sensor_count):
            roi_bounds, roi_norm, active = obs._local_tacmap_contact_roi_batched(
                coarse[:, finger_index],
                reference["coarse_xy_camera_m"][finger_index],
                reference["full_camera_bounds_m"][finger_index],
                contact_threshold_m=float(
                    cfg.get("local_tacmap_contact_threshold_m", 0.02e-3)
                ),
                roi_margin_m=float(cfg.get("local_tacmap_roi_margin_m", 1.0e-3)),
            )
            local_roi[:, finger_index] = roi_norm
            local_active[:, finger_index] = active
            roi_data[finger_index] = (roi_bounds, active)
        active_ids = np.flatnonzero(local_active[0].detach().cpu().numpy()).tolist()

        ray_batches = []
        ray_counts = []
        for finger_index in active_ids:
            object_sensor = env.scene.sensors[object_names[finger_index]]
            starts_l, directions_l, surface_depth, surface_valid, indices = (
                obs._sample_local_tacmap_reference_batched(
                    reference,
                    finger_index,
                    roi_data[finger_index][0],
                    local_rows=local_rows,
                    local_cols=local_cols,
                )
            )
            starts_w, directions_w = obs._local_tacmap_rays_to_world(
                object_sensor, starts_l, directions_l
            )
            ray_batches.append(
                (finger_index, surface_depth, surface_valid, starts_w, directions_w)
            )
            ray_counts.append(int(starts_w.shape[1]))
            pixel_indices[:, finger_index] = indices.reshape(
                env.num_envs, local_rows, local_cols
            )

        if ray_batches:
            object_sensor = env.scene.sensors[object_names[ray_batches[0][0]]]
            starts_w = torch.cat([item[3] for item in ray_batches], dim=1)
            directions_w = torch.cat([item[4] for item in ray_batches], dim=1)
            _, object_distance, *_ = raycast_dynamic_meshes(
                starts_w,
                directions_w,
                mesh_ids_wp=object_sensor._mesh_ids_wp,
                max_dist=max_distance_m,
                mesh_positions_w=object_sensor._mesh_positions_w[: env.num_envs],
                mesh_orientations_w=object_sensor._mesh_orientations_w[: env.num_envs],
                return_distance=True,
                return_normal=False,
                return_mesh_id=False,
            )
            if object_distance is None:
                raise RuntimeError(
                    "Batched adaptive TacMap raycast did not return distances"
                )
            valid = (
                torch.isfinite(object_distance)
                & (object_distance > 0.0)
                & (object_distance <= max_distance_m)
            )
            object_distance = torch.where(
                valid, object_distance, torch.zeros_like(object_distance)
            )
            cursor = 0
            for (finger_index, surface_depth, surface_valid, _, _), count in zip(
                ray_batches, ray_counts, strict=True
            ):
                object_depth = object_distance[:, cursor : cursor + count]
                cursor += count
                penetration = torch.where(
                    surface_valid & valid[:, cursor - count : cursor],
                    torch.clamp(surface_depth - object_depth, min=0.0),
                    torch.zeros_like(surface_depth),
                )
                penetration = torch.where(
                    penetration
                    > float(cfg.get("local_tacmap_penetration_deadband_m", 1.0e-6)),
                    penetration,
                    torch.zeros_like(penetration),
                )
                local_depth[:, finger_index] = penetration.reshape(
                    env.num_envs, local_rows, local_cols
                )

        current_step = int(getattr(env, "common_step_counter", -1))
        env._rl_local_tacmap_depth_m = local_depth
        env._rl_local_tacmap_roi_norm = local_roi
        env._rl_local_tacmap_active = local_active
        env._rl_local_tacmap_pixel_indices = pixel_indices
        env._rl_local_tacmap_cache_step = current_step
        env._rl_ours_local_tacmap_cache_epoch = reset_epoch
        return local_depth

    def optical(self, states, obj):
        env = self.env
        env.scene["robot"].data.body_link_state_w = states[None]
        data = env.scene["object"].data
        data.root_pos_w, data.root_quat_w = obj[None].split([3, 4], -1)
        for ray in self.rays.values():
            pad = states[ray.slot]
            ray._view.pose = pad[None]
            state = pad if ray.surface else obj
            ray._mesh_positions_w, ray._mesh_orientations_w = state[None, None].split([3, 4], -1)
        self.objects.cast(states, obj)
        env.common_step_counter += 1
        self._adaptive_local_tacmap(env)
        depth = obs.ours_rl_tacmap_policy_obs(env, self.cfg).view(5, 240, 320)
        marker = obs.ours_rl_hydroshear_obs(env, self.cfg).view(5, 100, 3)
        env.episode_length_buf.fill_(1)
        local = quat_apply_inverse(states[:, None, 3:].expand(-1, 100, -1), marker)
        return depth[list(BACKEND_ORDER)].cpu().numpy(), local[list(BACKEND_ORDER)].cpu().numpy()


class Surface:
    """One identified object, in the frame used by the three contact sensors."""

    def __init__(self, target, slot):
        # A hand can grasp a housing while operating one of its moving parts.
        # Use one real object grid, keeping all the meshes in the first body's frame.
        self.bodies = target if isinstance(target, tuple) else (target,)
        self.target = target = self.bodies[0]
        cache = UsdGeom.XformCache()
        base = cache.GetLocalToWorldTransform(target).RemoveScaleShear().GetInverse()
        parts, owners = [], []
        for slot_id, body in enumerate(self.bodies):
            for p in Usd.PrimRange(body):
                # Some keyboard legends are empty Mesh prims without faces.
                if p.IsA(UsdGeom.Mesh) and not p.GetAttribute("faceVertexCounts").Get():
                    continue
                if p.IsA(UsdGeom.Gprim):
                    m = cache.GetLocalToWorldTransform(p) * base
                    parts.append(geometry(p).apply_transform(np.array(m).T))
                    owners.append(slot_id)
        combined = trimesh.util.concatenate(parts)
        self.bounds = combined.bounds
        self.mesh = gpu_mesh(combined, winding=True)
        # HydroShear samples each USD mesh separately. Use the same rigid surface
        # as Warp, so even a keyboard with hundreds of pieces is sampled once.
        stage = target.GetStage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            surface = UsdGeom.Mesh.Define(stage, f"/RevoBenchContactSurface{slot}")
            surface.CreateVisibilityAttr("invisible")
            surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(combined.vertices.astype("f")))
            surface.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(combined.faces.ravel().astype("i"))
            )
            surface.CreateFaceVertexCountsAttr(Vt.IntArray(len(combined.faces), 3))
        self.prim = surface.GetPrim()
        self.pieces = []
        if len(self.bodies) > 1:
            self.pieces = list(self.bodies)
            self.initial = self.transforms(cache)
            self.samples = []
            # Mesh vertices have exact ownership. HydroShear samples are
            # assigned by nearest triangle at bind time, not by link origins.
            self.reference = [
                gpu_mesh(
                    trimesh.util.concatenate(
                        [mesh for mesh, index in zip(parts, owners) if index == i]
                    )
                )
                for i in range(len(self.bodies))
            ]
            indices = np.repeat(owners, [len(mesh.vertices) for mesh in parts])
            self.track(wp.to_torch(self.mesh.points), torch.as_tensor(indices, device=DEVICE))
        elif target.GetName() == "cube_right":
            self.pieces = [p for p in target.GetChildren() if p.GetChild("mesh")]
            self.initial = self.transforms(cache)
            self.samples = []
            self.track(wp.to_torch(self.mesh.points))

    def transforms(self, cache):
        if len(self.bodies) > 1:
            # Geometry already includes the USD scale. Move it rigidly exactly once.
            frames = [cache.GetLocalToWorldTransform(p).RemoveScaleShear() for p in self.pieces]
            base = frames[0].GetInverse()
            return tensor(np.array([frame * base for frame in frames]))
        return tensor(np.array([cache.GetLocalTransformation(p)[0] for p in self.pieces]))

    def out_of_reach(self, hand, pads, inverse):
        if self.pieces:
            return False  # Turning cubelets invalidate the original bounds.
        centers = np.array([(p * inverse).Transform(c) for p, c in zip(pads, hand.centers)])
        nearest = np.clip(centers, *self.bounds)
        return np.all(np.linalg.norm(centers - nearest, axis=1) > hand.reach)

    def track(self, points, owner=None):
        if owner is None and len(self.bodies) > 1:
            # Reuse RevoSim's unsigned distance query on each initial mesh.
            distances = points.new_empty((len(self.reference), len(points)))
            for mesh, dst in zip(self.reference, distances):
                wp.launch(
                    mesh_distance_kernel,
                    dim=len(points),
                    device=DEVICE,
                    inputs=[
                        wp.from_torch(points, dtype=wp.vec3),
                        mesh.id,
                        mesh.indices,
                        mesh.points,
                        0.2,
                        0,
                        0,
                        wp.from_torch(dst),
                    ],
                )
            owner = distances.argmin(dim=0)
        if owner is None:
            # The congruent cubelets are centred at their local origins.
            owner = torch.cdist(points, self.initial[:, 3, :3]).argmin(dim=1)
        frame = self.initial[owner]
        local = torch.bmm(frame[:, :3, :3], (points - frame[:, 3, :3]).unsqueeze(2))
        self.samples.append((points, owner, local))

    def update(self, cache):
        frames = self.transforms(cache)
        for points, owner, local in self.samples:
            frame = frames[owner]
            points.copy_(
                torch.bmm(local.transpose(1, 2), frame[:, :3, :3]).squeeze(1) + frame[:, 3, :3]
            )
        self.mesh.refit()


class Contact:
    def __init__(self, stage):
        self.hands = {side: Hand(stage, side) for side in SIDES}

    def bind(self, target):
        pair = target if isinstance(target, tuple) else (target, target)
        surfaces = {}
        self.surfaces = {}
        for side, prim in zip(("left", "right"), pair):
            if prim not in surfaces:
                surfaces[prim] = Surface(prim, len(surfaces))
            surface = self.surfaces[side] = surfaces[prim]
            self.hands[side].bind(surface.prim, surface.mesh)

    def read(self, cache=None, sides=SIDES):
        return self._read(cache, sides, optical=True)

    def pressure(self, cache=None, sides=SIDES):
        """Read 451 MT channels per hand without advancing optical marker history."""
        return self._read(cache, sides, optical=False)

    @torch.inference_mode()
    def _read(self, cache, sides, *, optical):
        cache = cache or UsdGeom.XformCache()
        result = {}
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            for surface in {self.surfaces[side] for side in sides}:
                if surface.pieces:
                    surface.update(cache)
            for side in sides:
                hand = self.hands[side]
                surface = self.surfaces[side]
                obj = cache.GetLocalToWorldTransform(surface.target).RemoveScaleShear()
                inverse = obj.GetInverse()
                pressure = hand.pressure.read(cache, inverse, surface.mesh)
                if not optical:
                    result[side] = pressure
                    continue
                pads = [
                    offset * cache.GetLocalToWorldTransform(dip)
                    for dip, offset, _ in hand.pads.values()
                ]
                if hand.env.common_step_counter and surface.out_of_reach(hand, pads, inverse):
                    # RevoSim resets shear history on the next optical read.
                    hand.env.episode_length_buf.zero_()
                    depth = np.zeros((5, 240, 320), dtype=np.float32)
                    marker = np.zeros((5, 100, 3), dtype=np.float32)
                else:
                    depth, marker = hand.optical(tensor([pose(p) for p in pads]), tensor(pose(obj)))
                result[side] = depth, marker, pressure
                if surface.pieces and hand.env.common_step_counter == 1:
                    samples = getattr(hand.env, "_brainco_rl_hydroshear_object_samples_l", None)
                    if samples is not None:
                        surface.track(samples)
        return result
