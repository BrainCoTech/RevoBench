"""Show measured MuJoCo link poses in the shared RevoTron studio."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom


class BeanbagDisplay:
    def __init__(self, stage, edits, model):
        self.stage, self.edits = stage, edits
        robot = stage.GetPrimAtPath("/World/Robot/Model")
        cache = UsdGeom.XformCache()
        self.inverse = np.asarray(cache.GetLocalToWorldTransform(robot).GetInverse()).T

        # The studio's base_link includes the fixed pedestal, torso and head.
        # The connector frames differ between assets. Keep each wrist camera
        # rigidly calibrated to its hand using the studio's own mounting pose.
        links = {
            p.GetName(): p.GetAttribute("xformOp:transform")
            for p in robot.GetChildren()
            if p.IsA(UsdGeom.Xform) and p.GetName() != "base_link"
        }
        self.mounts = []
        for side in ("left", "right"):
            hand = f"{side}_hand_base_link"
            connector = f"{side}_connector_link"
            mount = cache.GetLocalToWorldTransform(robot.GetChild(connector))
            palm = cache.GetLocalToWorldTransform(robot.GetChild(hand))
            self.mounts.append(
                (links.pop(connector), hand, np.asarray(mount * palm.GetInverse()).T)
            )
        self.ids = [model.body(name).id for name in links]
        self.links = links
        bag = stage.GetPrimAtPath("/World/Objects/beanbag")
        self.bag_id = model.body("beanbag").id
        self.position = bag.GetAttribute("xformOp:translate")
        self.orientation = bag.GetAttribute("xformOp:orient")

    def show(self, data):
        world = np.tile(np.eye(4), (len(self.ids), 1, 1))
        world[:, :3, :3] = data.xmat[self.ids].reshape(-1, 3, 3)
        world[:, :3, 3] = data.xpos[self.ids]
        local = dict(zip(self.links, self.inverse @ world))
        with Usd.EditContext(self.stage, self.edits), Sdf.ChangeBlock():
            for name, attr in self.links.items():
                attr.Set(Gf.Matrix4d(local[name].T.tolist()))
            for attr, hand, mount in self.mounts:
                attr.Set(Gf.Matrix4d((local[hand] @ mount).T.tolist()))
            self.position.Set(Gf.Vec3d(*data.xpos[self.bag_id].tolist()))
            self.orientation.Set(Gf.Quatf(*data.xquat[self.bag_id].tolist()))
