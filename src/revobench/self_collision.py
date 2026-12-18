"""Triangle-level self-collision checks for manual, kinematic motion."""

from functools import cache
from pathlib import Path

import fcl
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


@cache
def geometry():
    """Build once from the pinned robot's collision meshes in link-local coordinates."""
    stage = Usd.Stage.Open(str(Path(__file__).with_name("models") / "revotron_physics.usdc"))
    robot = stage.GetPrimAtPath("/revotron_bimanual")
    transforms = UsdGeom.XformCache()
    neighbors = set()
    for prim in robot.GetChild("joints").GetChildren():
        joint = UsdPhysics.Joint(prim)
        bodies = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
        neighbors.add(frozenset(p.name for p in bodies))

    models, bounds = {}, []
    for link in robot.GetChildren():
        vertices, faces = [], []
        for prim in Usd.PrimRange(link):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            local = np.asarray(transforms.ComputeRelativeTransform(prim, link)[0])
            points = np.asarray(mesh.GetPointsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            faces.append(indices + sum(map(len, vertices)))
            vertices.append(points @ local[:3, :3] + local[3, :3])
        if vertices:
            points, indices = np.vstack(vertices), np.vstack(faces)
            model = fcl.BVHModel()
            model.beginModel(len(indices), len(points))
            # Use millimetres in FCL for precision around small finger clearances.
            model.addSubModel(points * 1000, indices)
            model.endModel()
            models[link.GetName()] = model
            bounds.append([points.min(0), points.max(0)])
    low, high = np.array(bounds).transpose(1, 0, 2)
    return models, neighbors, (low + high) / 2, (high - low) / 2


class SelfCollision:
    def __init__(self, robot, cache, moved, joints):
        models, neighbors, self.centers, self.sizes = geometry()
        names = list(models)
        self.objects = [fcl.CollisionObject(m) for m in models.values()]
        self.poses = np.array(
            [cache.GetLocalToWorldTransform(robot.GetChild(n)) for n in names]
        ).transpose(0, 2, 1)
        self.ids = [names.index(p.GetName()) for p in moved]
        # A wrist drag moves the entire hand rigidly. Only check pairs that move
        # relative to one another and do not share a joint.
        group = np.zeros(len(names), int)
        group[self.ids] = np.minimum(np.arange(1, len(moved) + 1), joints)
        self.a, self.b = np.array(
            [
                (i, j)
                for i, j in zip(*np.triu_indices(len(names), 1))
                if group[i] != group[j] and frozenset((names[i], names[j])) not in neighbors
            ]
        ).T
        self.overlaps = self.hits()

    def hits(self):
        rotations = self.poses[:, :3, :3]
        centers = self.poses[:, :3, 3] + np.einsum("ijk,ik->ij", rotations, self.centers)
        half = np.einsum("ijk,ik->ij", np.abs(rotations), self.sizes)
        a, b = self.a, self.b
        near = np.all(np.abs(centers[a] - centers[b]) <= half[a] + half[b], axis=1)
        a, b = a[near], b[near]
        for i in np.unique(np.r_[a, b]):
            self.objects[i].setTransform(
                fcl.Transform(rotations[i].copy(), self.poses[i, :3, 3] * 1000)
            )
        return {
            (i, j)
            for i, j in zip(a, b)
            if fcl.collide(
                self.objects[i], self.objects[j], fcl.CollisionRequest(), fcl.CollisionResult()
            )
        }

    def sweep(self, solve, offsets):
        # Allow existing grasp contacts to separate, then prevent re-entry. Only
        # commit the contact set if the whole mouse movement can be applied.
        allowed = self.overlaps
        for offset in offsets:
            poses = solve(offset)
            if poses is None:
                return None
            self.poses[self.ids] = poses
            contacts = self.hits()
            if not contacts <= allowed:
                return None
            allowed = contacts
        self.overlaps = allowed
        return poses
