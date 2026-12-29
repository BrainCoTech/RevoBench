"""Offline checks for the free easel, eraser and measured contact oracle.

Use --trace <physics.json> to replay a Kit run and run negative controls.
Use --geometry to export the comparison with the original GLBs.
"""

import argparse
import hashlib
import json
import unittest
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.erase import Erase, plan
from revobench.tabletop.safety import RIGID_MM, SHOULDER_M, require, verify_motion
from revobench.tabletop.verify_erase import (
    BOARD_START,
    CENTER,
    CENTER_Z,
    DIGITS,
    ERASER_START,
    FELT_APEX,
    INWARD,
    KEEP_ROW,
    MIN_CHALK_FRACTION,
    SLATE_MM,
    SUBSTEPS,
    TARGET,
    Chalk,
    Contact,
    Sample,
    band_cells,
    check,
    footprint,
    imprint,
    measure,
    slate,
)

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
NAME = "proposal_05_erase_board"
PAIR = ("eraser", "chalkboard")
THUMB = "right_thumb_DIP_Link"
INDEX = "right_index_DIP_Link"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_geometry():
    files = [
        MODELS / f"{NAME}.usdc",
        MODELS / f"{NAME}_physics.usdc",
        ROOT / "scenes" / f"{NAME}.usda",
        MODELS / "tabletop_revotron_physics.usdc",
    ]
    visual, sim, scene, robot = [Usd.Stage.Open(str(p)) for p in files]
    report = {"sha256": {p.name: sha(p) for p in files}}
    looks = scene.GetPrimAtPath("/World/Robot/Model/Looks/RevoSimMT")
    require(looks.IsValid(), "Missing RevoSim MT hand materials")
    textures = {}
    for shader in Usd.PrimRange(looks):
        attr = shader.GetAttribute("inputs:file")
        if not attr:
            continue
        asset = attr.Get()
        require(asset and asset.resolvedPath, f"Missing hand texture on {shader.GetPath()}")
        path = Path(asset.resolvedPath)
        textures[path.name] = sha(path)
    require(len(textures) == 20, "Incomplete hand material library")
    report["hand_texture_sha256"] = textures
    for asset in ("revotron.usdc", "revotron_physics.usdc", "studio.usdc"):
        report["sha256"][asset] = sha(MODELS / asset)
    links = [p for p in robot.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    require(
        len(links) == 66
        and all(p.GetAttribute("physxContactReport:threshold").Get() == 0 for p in links),
        "Missing robot reports",
    )
    report["reporting_links"] = len(links)
    require(not any(p.IsA(UsdPhysics.Joint) for p in sim.Traverse()), "Constrained object")
    require(
        {p.GetName() for p in sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        == {"Table", *PAIR},
        "Unexpected rigid body",
    )
    require(sum(p.IsA(UsdGeom.Gprim) for p in visual.Traverse()) == 2, "Extra geometry")
    cache = UsdGeom.XformCache()
    for name, source, digest, scale, start, mass, friction in (
        (
            "chalkboard",
            "219_mini-chalkboard",
            "3ed48d4da7a559813502ec78d1e798cdf291cd671615ab7b02baa556eb38947a",
            0.157746704884854,
            BOARD_START,
            0.35,
            [0.50, 0.40],
        ),
        (
            "eraser",
            "217_whiteboard-eraser",
            "e833d4f786fa24dda67011dbfc4ef31e223376f8955733db25393bb2542119d9",
            0.0578740238644995,
            ERASER_START,
            0.06,
            [0.65, 0.55],
        ),
    ):
        glb = MODELS / "erase_board_source" / source / "base0.glb"
        require(sha(glb) == digest, "Changed upstream GLB")
        meshes = trimesh.load(glb, force="scene")
        src = meshes.to_geometry()
        v = src.vertices[:, [0, 2, 1]] * [scale, -scale, scale]
        v[:, :2] -= (v[:, :2].max(0) + v[:, :2].min(0)) / 2
        v[:, 2] -= v[:, 2].min()
        body = sim.GetPrimAtPath("/" + name)
        require(
            body.GetAttribute("physics:rigidBodyEnabled").Get()
            and not body.GetAttribute("physics:kinematicEnabled").Get()
            and body.GetAttribute("physxRigidBody:disableGravity").Get() is False
            and body.GetAttribute("physxContactReport:threshold").Get() == 0,
            "Body must be free, under gravity, with contact reports",
        )
        np.testing.assert_allclose(body.GetAttribute("physics:mass").Get(), mass)
        col = body.GetChild("mesh")
        require(
            [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)] == [col],
            "Unexpected collider",
        )
        require(
            col.GetAttribute("physics:collisionEnabled").Get()
            and col.GetAttribute("physics:approximation").Get() == "convexDecomposition",
            "Wrong collision mesh",
        )
        offsets = [
            col.GetAttribute("physxCollision:" + att).Get()
            for att in ("contactOffset", "restOffset")
        ]
        np.testing.assert_allclose(offsets, [0.00025, 0])
        material = sim.GetPrimAtPath(
            col.GetRelationship("material:binding:physics").GetTargets()[0]
        )
        coeffs = [
            material.GetAttribute("physics:" + att).Get()
            for att in ("staticFriction", "dynamicFriction", "restitution")
        ]
        np.testing.assert_allclose(coeffs, [*friction, 0])
        mesh = scene.GetPrimAtPath("/World/Objects/" + name + "/mesh")
        mat = scene.GetPrimAtPath(mesh.GetRelationship("material:binding").GetTargets()[0])
        texture = Path(
            mat.GetChild("diffuseTexture").GetAttribute("inputs:file").Get().resolvedPath
        )
        with Image.open(texture) as tex:
            np.testing.assert_array_equal(
                tex.convert("RGB"), src.visual.material.baseColorTexture.convert("RGB")
            )
        np.testing.assert_allclose(mesh.GetAttribute("primvars:st").Get(), src.visual.uv, atol=1e-7)
        require(len(src.faces) == 60000, "Incomplete object")
        for p in (mesh, col):
            tf = np.array(cache.GetLocalToWorldTransform(p))
            np.testing.assert_allclose(tf[:3, :3], np.eye(3), atol=1e-8)
            np.testing.assert_allclose(tf[3, :3] * 1000, start, atol=1e-6, rtol=0)
            np.testing.assert_allclose(p.GetAttribute("points").Get(), v, atol=2e-8, rtol=0)
            np.testing.assert_array_equal(
                p.GetAttribute("faceVertexIndices").Get(), src.faces.ravel()
            )
            np.testing.assert_array_equal(
                p.GetAttribute("faceVertexCounts").Get(), np.full(len(src.faces), 3)
            )
        info = {
            "source": source,
            "glb_sha256": digest,
            "texture_sha256": sha(texture),
            "vertices": len(v),
            "triangles": len(src.faces),
            "size_mm": (np.ptp(v, axis=0) * 1000).tolist(),
            "initial_mm": start.tolist(),
            "mass_kg": mass,
            "material": coeffs,
            "offsets_m": offsets,
            "free": True,
            "gravity": True,
            "collision": "convexDecomposition",
        }
        if name == "chalkboard":
            subset = mesh.GetChild("writing")
            expected = np.flatnonzero((abs((v * 1000 - CENTER) @ INWARD) < 0.05)[src.faces].all(1))
            np.testing.assert_array_equal(subset.GetAttribute("indices").Get(), expected)
            material = scene.GetPrimAtPath(
                subset.GetRelationship("material:binding").GetTargets()[0]
            )
            reader = material.GetChild("stReader")
            require(reader.GetAttribute("inputs:varname").Get() == "slate", "Wrong slate UVs")
            np.testing.assert_allclose(
                mesh.GetAttribute("primvars:slate").Get(),
                (v[:, [0, 2]] * 1000 - [0, CENTER_Z]) / SLATE_MM + 0.5,
                atol=2e-7,
            )
            file = material.GetChild("diffuseTexture").GetAttribute("inputs:file").Get()
            with Image.open(file.resolvedPath) as tex:
                np.testing.assert_array_equal(tex.convert("RGBA"), Chalk().rgba())
            x, y, z = v.T * 1000
            slate = v[(abs(x) < 84) & (z > 70) & (z < 240) & (y < -4)] * 1000
            error = float(abs((slate - CENTER) @ INWARD).max())
            require(len(slate) > 800 and error < 0.016, "Writing surface changed")
            info.update(
                fit_points=len(slate),
                plane_error_mm=error,
                center_mm=CENTER.tolist(),
                inward=INWARD.tolist(),
            )
        else:
            # Use the original UVs and GLB pixels. The dome and the shell
            # have different materials even though both are in one mesh.
            texture_rgb = np.asarray(src.visual.material.baseColorTexture.convert("RGB"))
            u, w = src.visual.uv.T
            colors = texture_rgb[
                np.rint((1 - w) * (texture_rgb.shape[0] - 1)).astype(int),
                np.rint(u * (texture_rgb.shape[1] - 1)).astype(int),
            ]
            z = v[:, 2] * 1000
            dark = float(np.median(colors[z > 35]))
            light = float(np.median(colors[z < 4]))
            require(dark < 20 and light > 100, "Felt and shell reversed")
            np.testing.assert_allclose(z.max(), FELT_APEX, atol=1e-4)
            info.update(
                wiping_face="raised black felt +Z",
                grip_face="light shell -Z",
                apex_mm=float(z.max()),
                felt_median=dark,
                shell_median=light,
                vhacd={
                    k: col.GetAttribute("physxConvexDecompositionCollision:" + k).Get()
                    for k in (
                        "voxelResolution",
                        "maxConvexHulls",
                        "hullVertexLimit",
                        "errorPercentage",
                    )
                },
            )
        report[name] = info
    return report


def robot_drives():
    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    joints = stage.GetPrimAtPath("/revotron_bimanual/joints")

    def side_drives(side):
        names = [f"Joint{i}_{side[0].upper()}" for i in range(1, 8)]
        for finger in DIGITS[:5]:
            base = ("CMP", "CMR") if finger == "thumb" else ("MPR",)
            names.extend(f"{side}_{finger}_{j}_joint" for j in (*base, "MCP", "PIP", "DIP"))
        attrs = [
            "drive:angular:physics:targetPosition",
            "physics:lowerLimit",
            "physics:upperLimit",
        ]
        return [[joints.GetChild(n).GetAttribute(a).Get() for a in attrs] for n in names]

    q = np.radians([side_drives("left"), side_drives("right")])
    return SimpleNamespace(home=q[:, :, 0], bounds=q[:, :, 1:])


def fixture():
    """An idealized oracle input only. No simulator or object state is written."""

    def pose(xyz, q=(0, 0, 0, 1)):
        return (*np.asarray(xyz) / 1000, *q)

    identity = np.eye(3)

    def grip(a, b, xyz, rotation=identity):
        normal = rotation[:, 1] * (-1 if "thumb" in a else 1)
        return Contact(a, b, "soft", 0.4, 1.2, tuple(xyz / 1000), tuple(normal))

    def carry(p, rot=identity):
        return [
            grip(a, "eraser", p + rot @ [0, y, 20], rot) for a, y in [(THUMB, -27), (INDEX, 27)]
        ]

    rotation = Rotation.from_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]]).as_quat()
    brace = [
        grip("left_thumb_DIP_Link", "chalkboard", BOARD_START + [-60, -12, 259]),
        grip("left_index_DIP_Link", "chalkboard", BOARD_START + [-40, 6, 259]),
    ]
    desk = Contact("eraser", "desk", "rigid", 0.59, 0.1, (0.04, 0.44, 0.8225), (0, 0, 1))
    rows = []

    def add(label, tool, contacts):
        s = Sample(pose(BOARD_START), tool, 1.1, contacts, 60.0)
        rows.append(SimpleNamespace(label=label, samples=[s] * SUBSTEPS))

    add("Reach", pose(ERASER_START), [desk])
    raised = ERASER_START + [0, 0, 55]
    add("Turn", pose(raised), carry(raised))
    # Keep the upper edge of the domed felt below the protected heading.
    for i, z in enumerate(np.linspace(22, -22, 6)):
        for x in np.linspace(53, -53, 10) * (-1) ** i:
            tip = BOARD_START + CENTER + [x, 0, z]
            body = tip - [0, FELT_APEX, 0]
            points = [
                Contact(*PAIR, "rigid", 0.2, 0.01, tuple((tip + [dx, 0, dz]) / 1000), (0, -1, 0))
                for dx in (-7, 7)
                for dz in (-8.9, 8.9)
            ]
            add(
                "Wipe",
                pose(body, rotation),
                carry(body, Rotation.from_quat(rotation).as_matrix()) + brace + points,
            )
    add("Lower", pose(raised), carry(raised))
    for _ in range(30):
        add("Settle", pose(ERASER_START), [desk])
    return rows


def change_contact(rows, transform):
    """Edit just the working pair, retaining robot, support and time evidence."""
    trial = []
    for row in rows:
        samples = []
        for sample in row.samples:
            pair = [c for c in sample.contacts if (c.a, c.b) == PAIR]
            if pair:
                others = [c for c in sample.contacts if (c.a, c.b) != PAIR]
                sample = sample._replace(contacts=others + transform(pair))
            samples.append(sample)
        trial.append(SimpleNamespace(label=row.label, samples=samples))
    return trial


def shift_wipe(rows, *, hover=False):
    """Move the fixture's eraser, grasp and reports together in the slate frame."""
    trial = []
    for row in rows:
        if row.label != "Wipe":
            trial.append(row)
            continue
        samples = []
        for s in row.samples:
            xyz = np.array(s.eraser[:3])
            delta = (
                np.array([0, -0.0005, 0])
                if hover
                else np.array([0.027 - 0.4 * xyz[0], 0, 0.023 - 0.75 * (xyz[2] - 0.9769)])
            )
            points = [
                c._replace(point=tuple(c.point + delta)) if "eraser" in (c.a, c.b) else c
                for c in s.contacts
                if not (hover and (c.a, c.b) == PAIR)
            ]
            samples.append(s._replace(eraser=(*(xyz + delta), *s.eraser[3:]), contacts=points))
        trial.append(SimpleNamespace(label=row.label, samples=samples))
    return trial


def counterexamples(rows):
    accepted = check(rows)
    failures = {}
    stroke = [i for i, row in enumerate(rows) if row.label == "Wipe"]
    mid = stroke[len(stroke) // 2]

    def reject(name, fn, expected):
        try:
            fn()
        except RuntimeError as exc:
            if expected not in str(exc):
                raise AssertionError(f"Unexpected rejection for {name}: {exc}") from exc
            failures[name] = str(exc)
        else:
            raise AssertionError(f"False pass for {name}")

    def alter_tick(name, expected, transform, at=mid):
        trial = rows.copy()
        row = rows[at]
        trial[at] = SimpleNamespace(label=row.label, samples=[transform(s) for s in row.samples])
        reject(name, lambda: check(trial), expected)

    def drop(link):
        return lambda s: s._replace(contacts=[c for c in s.contacts if c.a != link])

    alter_tick("thumb lost during carry", "Lost right-hand", drop(THUMB))
    alter_tick("frame unsupported", "Lost left-hand", drop("left_thumb_DIP_Link"))
    alter_tick(
        "brace below the rail",
        "Lost left-hand",
        lambda s: s._replace(
            contacts=[
                c._replace(point=(0, 0.745, 0.977)) if c.a.startswith("left_") else c
                for c in s.contacts
            ]
        ),
    )
    alter_tick(
        "thumb pushing from wrong side",
        "Lost right-hand",
        lambda s: s._replace(
            contacts=[
                c._replace(normal=tuple(-np.array(c.normal))) if c.a == THUMB else c
                for c in s.contacts
            ]
        ),
    )
    alter_tick("no table support after release", "table return", drop("eraser"), -1)
    right = next(c for s in rows[mid].samples for c in s.contacts if c.a == THUMB)
    alter_tick(
        "still holding after placement",
        "table return",
        lambda s: s._replace(contacts=s.contacts + [right]),
        -1,
    )
    alter_tick(
        "translated easel",
        "Slate displacement",
        lambda s: s._replace(board=(0.021, *s.board[1:])),
    )
    tilt = Rotation.from_euler("x", 6, degrees=True).as_quat()
    alter_tick(
        "pivoting around fixed feet",
        "Slate displacement",
        lambda s: s._replace(board=(*s.board[:3], *tilt)),
    )
    alter_tick(
        "nonfinite pose", "Invalid pose", lambda s: s._replace(eraser=(np.nan, *s.eraser[1:]))
    )
    alter_tick(
        "zero quaternion",
        "Invalid rotation",
        lambda s: s._replace(board=(*s.board[:3], 0, 0, 0, 0)),
    )

    def tilt_pad(s):
        # Withdraw sufficiently to avoid confusing angle rejection with penetration.
        q = Rotation.from_quat(s.eraser[3:]) * Rotation.from_euler("x", 17, degrees=True)
        p = np.array(s.eraser[:3]) - [0, 0.02, 0]
        return s._replace(eraser=(*p, *q.as_quat()))

    alter_tick("one tilted tick", "Face angle", tilt_pad)

    def reverse_tool(s):
        q = Rotation.from_quat(s.eraser[3:]) * Rotation.from_euler("x", 180, degrees=True)
        return s._replace(eraser=(*s.eraser[:3], *q.as_quat()))

    alter_tick("flat grey back toward slate", "Face angle", reverse_tool)

    def invert_grip(s):
        ori = Rotation.from_quat(s.eraser[3:])
        new = ori * Rotation.from_euler("z", 180, degrees=True)
        turn = new * ori.inv()
        center = np.array(s.eraser[:3])
        return s._replace(
            eraser=(*center, *new.as_quat()),
            contacts=[
                c._replace(
                    point=tuple(center + turn.apply(c.point - center)),
                    normal=tuple(turn.apply(c.normal)),
                )
                if c.a.startswith("right_")
                else c
                for c in s.contacts
            ],
        )

    alter_tick("upside-down tool, correct felt", "Long edge not upright", invert_grip)
    alter_tick(
        "inverted hand, correct tool",
        "Right hand upside down",
        lambda s: s._replace(index_above_little_mm=-60.0),
    )
    alter_tick(
        "nonfinite knuckle data",
        "Invalid knuckle data",
        lambda s: s._replace(index_above_little_mm=np.nan),
    )
    alter_tick(
        "left hand takes tool",
        "Left hand touched eraser",
        lambda s: s._replace(contacts=s.contacts + [right._replace(a="left_thumb_DIP_Link")]),
        1,
    )
    alter_tick("unsupported pivot", "Lost eraser during carry", drop(INDEX), 1)
    upward = rows.copy()
    upward[stroke[0] : stroke[-1] + 1] = [rows[i] for i in reversed(stroke)]
    reject("upward wipe", lambda: check(upward), "No downward progress")
    once = [rows[i] for i in stroke]
    once.sort(key=lambda row: row.samples[0].eraser[0], reverse=True)
    one_way = rows.copy()
    one_way[stroke[0] : stroke[-1] + 1] = once
    reject("no lateral return", lambda: check(one_way), "Missing return stroke")
    alter_tick(
        "mesh crosses slate without deep report",
        "crossed the slate plane",
        lambda s: s._replace(eraser=(s.eraser[0], s.eraser[1] + 0.002, *s.eraser[2:])),
    )
    trial = rows.copy()
    trial[mid] = SimpleNamespace(label="Rest", samples=rows[mid].samples)
    reject("split stroke", lambda: check(trial), "continuous wipe")
    trial[mid] = SimpleNamespace(label="Wipe", samples=rows[mid].samples[:-1])
    reject("missing substep", lambda: check(trial), "Missing substep")
    trial = rows.copy()
    for i in stroke[::5]:
        trial[i] = change_contact([rows[i]], lambda pair: [])[0]
    reject("periodic loss of contact", lambda: check(trial), "Effective contact")

    def working(name, expected, transform):
        trial = change_contact(rows, transform)
        reject(name, lambda: check(trial), expected)

    working("pose only", "Effective contact", lambda cs: [])
    working(
        "back of slate",
        "Effective contact",
        lambda cs: [c._replace(normal=(0, 1, 0)) for c in cs],
    )
    working("unloaded reports", "Effective contact", lambda cs: [c._replace(force=0) for c in cs])
    working(
        "edge normals",
        "Effective contact",
        lambda cs: [c._replace(normal=(1, 0, 0)) for c in cs],
    )
    working(
        "contacts outside slate",
        "Effective contact",
        lambda cs: [c._replace(point=(0.13, 0.745, 1.08)) for c in cs],
    )
    working("deep report", "Eraser penetration", lambda cs: [c._replace(depth=0.501) for c in cs])
    working("nonfinite load", "Invalid contact", lambda cs: [c._replace(force=np.nan) for c in cs])
    hover = shift_wipe(rows, hover=True)
    reject("0.5 mm hover without force", lambda: check(hover), "Effective contact")
    unloaded = measure(hover)
    require(
        unloaded["covered_cells"] == unloaded["chalk_erased_pixels"] == 0, "Unloaded projection"
    )
    corner = shift_wipe(rows)
    reject("upper right corner only", lambda: check(corner), "Contact footprint")
    require(measure(corner)["contact_fraction"] == 1, "Corner test lost contact")
    reject(
        "pre-filled contact mask",
        lambda: check(rows, mask=~footprint()),
        "Invalid initial mask",
    )
    links = {THUMB, INDEX}
    for name, a, b, kind, depth, elbow, text in (
        (
            "rigid overlap",
            THUMB,
            "eraser",
            "rigid",
            RIGID_MM + 0.001,
            1.15,
            "Rigid penetration",
        ),
        ("high elbow", THUMB, "eraser", "soft", 1.0, SHOULDER_M + 0.001, "Elbow height"),
        ("self contact", THUMB, INDEX, "soft", 0, 1.15, "self-collision"),
        ("robot touches table", "desk", INDEX, "rigid", 0, 1.15, "hit the table"),
    ):
        reject(name, partial(verify_motion, elbow, {(a, b, kind): depth}, links), text)
    return {"accepted": accepted, "rejected": failures}


def replay(path):
    data = json.loads(path.read_text("utf8"))
    require(
        data["task"] == NAME and data["hz"] == 480 and data["substeps"] == SUBSTEPS,
        "Wrong task or clock",
    )
    links = set(data["robot_links"])
    rows = []
    depths = defaultdict(float)
    elbow = 0
    for frame in data["frames"]:
        require(frame["tick"] == len(rows) + 1, "Non-contiguous clock")
        samples = []
        loads = np.zeros((2, 6))
        for board, eraser, height, points, knuckles in frame["samples"]:
            contacts = [Contact(*p) for p in points]
            samples.append(Sample(board, eraser, height, contacts, knuckles))
            require(np.isfinite(height), "Nonfinite elbow")
            elbow = max(elbow, height)
            for c in contacts:
                key = c.a, c.b, c.kind
                depths[key] = max(depths[key], c.depth)
                if c.a in links and c.a.startswith(("left_", "right_")) and c.b not in links:
                    side, finger, *_ = c.a.split("_")
                    loads[
                        int(side == "right"), DIGITS.index(finger) if finger in DIGITS else 5
                    ] += c.force / SUBSTEPS
        np.testing.assert_allclose(loads, frame["loads"], rtol=0, atol=1e-9)
        rows.append(SimpleNamespace(label=frame["label"], samples=samples))
    require(depths == {(a, b, k): v for a, b, k, v in data["contacts_mm"]}, "Missing contact pair")
    require(elbow == data["elbow_max_m"] and len(links) == 66, "Incomplete safety data")
    require(data["steps"] == SUBSTEPS * len(rows), "Incomplete reports")
    require([r.label for r in rows] == [label for label, _ in plan(robot_drives())], "Wrong phases")
    np.testing.assert_allclose(data["masses_kg"], [0.35, 0.06], atol=1e-6)
    safety = verify_motion(elbow, depths, links)
    if data.get("success") is False:
        try:
            check(rows)
        except RuntimeError as exc:
            reason = str(exc)
        else:
            raise AssertionError("Failure trace unexpectedly passed")
        output = {
            "success": False,
            "rejection": reason,
            "observed": measure(rows),
            "oracle_fixture": counterexamples(fixture()),
        }
        observed = output["observed"]
    else:
        observed = check(rows)
        unloaded = measure(change_contact(rows, lambda cs: []))
        require(unloaded["covered_cells"] == unloaded["effective_steps"] == 0, "Unloaded trace")
        output = {
            "success": True,
            "accepted": observed,
            "trace_without_working_pair": unloaded,
            "oracle_fixture": counterexamples(fixture()),
        }
    observed["safety"] = safety
    require(observed.keys() == data["metrics"].keys(), "Incomplete metrics")
    for key, value in data["metrics"].items():
        if key == "safety":
            require(observed[key] == value, "Inconsistent motion check")
        else:
            np.testing.assert_allclose(observed[key], value, rtol=0, atol=1e-7)
    output["raw_trace_sha256"] = sha(path)
    return output


class TestErase(unittest.TestCase):
    def test_geometry(self):
        audit_geometry()

    def test_skill(self):
        self.assertIs(TASKS[NAME], Erase)
        self.assertIn("slide_utility_knife", TASKS)
        self.assertEqual(PAIRS[Erase.target], ("chalkboard", "eraser"))
        self.assertEqual(Erase.robot, "tabletop_revotron")
        robot = robot_drives()
        seq = plan(robot)
        # A failed skill closes its session before the next Viewer refresh.
        # Its final pose must land on a full 30 Hz frame at 60 Hz control.
        self.assertEqual(len(seq) % 2, 0)
        q = np.stack([p for _, p in seq]).reshape(-1, 2, 28)
        np.testing.assert_allclose(q[-1], robot.home)
        self.assertLess(abs(np.diff(q, axis=0)).max() * 60, 2)
        wipe = q[[label == "Wipe" for label, p in seq]]
        self.assertGreater(len(wipe), 180)
        np.testing.assert_allclose(np.ptp(wipe[:, 0], axis=0), 0)
        np.testing.assert_allclose(np.ptp(wipe[:, 1, 7:], axis=0), 0)
        self.assertGreater(np.ptp(wipe[:, 1, :7], axis=0).max(), 0.2)

    def test_rounded_start_preserves_calibrated_trajectory(self):
        robot = robot_drives()
        reference = np.stack([cmd for _, cmd in plan(robot)])
        robot.home = robot.home.astype(np.float32).astype(float)
        np.testing.assert_array_equal(np.stack([cmd for _, cmd in plan(robot)]), reference)
        robot.home[1, 0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "Unexpected starting drives"):
            plan(robot)

    def test_substep_targets_and_reporting(self):
        commands, reports = [], []

        def send(cmd, ids):
            commands.append(cmd.copy())

        skill = Erase.__new__(Erase)
        skill.robot = SimpleNamespace(
            ids=np.arange(56).reshape(2, 28),
            hand=SimpleNamespace(set_dof_position_targets=send),
        )
        skill.previous = np.zeros((2, 28))
        skill.goal = np.ones((2, 28))
        skill.part = 0
        skill.sample = lambda: reports.append(len(commands))
        for _ in range(SUBSTEPS):
            skill.before_step()
        skill.sample()
        self.assertEqual(reports, list(range(1, SUBSTEPS + 1)))
        for i, command in enumerate(commands, 1):
            np.testing.assert_allclose(command, i / SUBSTEPS)

    def test_separate_instants_do_not_fill_gaps(self):
        mask = footprint()
        imprint(mask, [(-60, 114)])
        imprint(mask, [(59, 193)])
        self.assertEqual(mask.sum(), 2)
        imprint(mask, [(0, 106), (0, 202)])
        self.assertEqual(mask.sum(), 162)
        imprint(mask, [(80, 120), (80, 180), (120, 184)])
        self.assertEqual(mask.sum(), 162)

    def test_exact_temporal_boundary(self):
        rows = fixture()
        for i in range(5, 62, 10):
            rows[i] = change_contact([rows[i]], lambda cs: [])[0]
        metrics = check(rows)
        self.assertEqual(metrics["contact_fraction"], 0.90)
        self.assertGreaterEqual(metrics["coverage"], 0.9)
        sample = rows[7].samples[0]
        rows[7].samples[0] = sample._replace(
            contacts=[c for c in sample.contacts if (c.a, c.b) != PAIR]
        )
        with self.assertRaisesRegex(RuntimeError, "Effective contact"):
            check(rows)

    def test_missed_letters_fail_despite_passing_area_and_time(self):
        rows = fixture()
        for i in range(6, 62, 10):
            rows[i] = change_contact([rows[i]], lambda cs: [])[0]
        metrics = measure(rows)
        self.assertEqual(metrics["contact_fraction"], 0.9)
        self.assertGreater(metrics["coverage"], 0.9)
        self.assertLess(metrics["chalk_erased_fraction"], MIN_CHALK_FRACTION)
        with self.assertRaisesRegex(RuntimeError, "Chalk left"):
            check(rows)

    def test_no_erasure_from_hover_unloaded_slide_or_stationary_pressure(self):
        rows = fixture()
        for trial in (
            shift_wipe(rows, hover=True),
            change_contact(rows, lambda pair: [c._replace(force=0) for c in pair]),
            [rows[6]] * 6,
        ):
            chalk = Chalk()
            before = chalk.rgba()
            for row in trial:
                for sample in row.samples:
                    chalk.update(sample)
            self.assertFalse(chalk.wiped.any())
            self.assertEqual(chalk.metrics()["chalk_erased_fraction"], 0)
            np.testing.assert_array_equal(chalk.rgba(), before)

    def test_contact_on_protected_strip_fails_even_with_complete_erase(self):
        rows = fixture()
        # Lift one loaded stroke onto the heading, with the hand and reports.
        delta = np.array([0, 0, 0.065])
        row = rows[32]
        for i, s in enumerate(row.samples):
            row.samples[i] = s._replace(
                eraser=(*(s.eraser[:3] + delta), *s.eraser[3:]),
                contacts=[
                    c._replace(point=tuple(c.point + delta)) if "eraser" in (c.a, c.b) else c
                    for c in s.contacts
                ],
            )
        metrics = measure(rows)
        self.assertEqual(metrics["chalk_erased_fraction"], 1)
        self.assertGreater(metrics["keepout_erased_fraction"], 0)
        self.assertEqual(metrics["keepout_contact_steps"], SUBSTEPS)
        with self.assertRaisesRegex(RuntimeError, "Protected header"):
            check(rows)

    def test_live_pixels_match_measured_footprint_and_reset(self):
        rows = fixture()
        chalk = Chalk()
        clean, written, ink = slate()
        for i, row in enumerate(rows):
            for sample in row.samples:
                chalk.update(sample)
            if i == 7:
                changed = np.any(chalk.rgba()[::-1] != written, axis=2)
                np.testing.assert_array_equal(changed, ink & chalk.wiped)
                self.assertTrue(0 < changed.sum() < ink[TARGET].sum())
        mask = footprint()
        result = check(rows, mask=mask)
        np.testing.assert_array_equal(chalk.wiped[TARGET], mask)
        np.testing.assert_array_equal(chalk.rgba()[::-1][TARGET], clean[TARGET])
        np.testing.assert_array_equal(chalk.rgba()[::-1][KEEP_ROW:], written[KEEP_ROW:])
        self.assertEqual(result["chalk_erased_pixels"], int(ink[TARGET].sum()))
        self.assertEqual(result["keepout_erased_fraction"], 0)
        np.testing.assert_array_equal(Chalk().rgba(), written[::-1])

    def test_loaded_mesh_and_raw_manifold_are_reported_separately(self):
        single = change_contact(fixture(), lambda cs: [cs[0]])
        result = check(single)
        self.assertEqual((result["band_mm"], result["narrow_band_mm"]), (2.0, 1.5))
        self.assertLess(result["raw_contact_coverage"], 0.01)
        self.assertLessEqual(result["narrow_coverage"], result["coverage"])
        self.assertGreaterEqual(result["coverage"], 0.90)

    def test_felt_projection_clips_each_triangle_at_the_band(self):
        sample = fixture()[2].samples[0]
        pose = Rotation.from_quat(sample.eraser[3:]).as_matrix()
        offset = CENTER - [0, FELT_APEX, 0]
        transform = np.column_stack((pose, offset))
        cells, gaps = band_cells(tuple(transform.ravel()), 0.5)
        self.assertGreater(len(cells), 0)
        self.assertGreater(np.count_nonzero(gaps > 1.5), 0)
        self.assertLessEqual(gaps.max(), 2.0)
        # Proximity alone cannot fill the 120 x 80 mm target or reach beyond 2 mm.
        self.assertLess(len(np.unique(cells)), footprint().size / 2)
        transform[:, 3] -= 2.1 * INWARD
        cells, _ = band_cells(tuple(transform.ravel()), 0.5)
        self.assertEqual(len(cells), 0)

    def test_substep_grasp_and_web_gate(self):
        for mutate in (
            lambda s: s._replace(index_above_little_mm=-1),
            lambda s: s._replace(contacts=[c for c in s.contacts if c.a != THUMB]),
            lambda s: s._replace(contacts=[c for c in s.contacts if not c.a.startswith("left_")]),
        ):
            rows = fixture()
            for row in rows:
                if row.label == "Wipe":
                    row.samples[2] = mutate(row.samples[2])
            self.assertEqual(measure(rows)["contact_fraction"], 7 / 8)

    def test_rejections(self):
        self.assertGreaterEqual(len(counterexamples(fixture())["rejected"]), 23)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--trace", type=Path)
    modes.add_argument("--geometry", action="store_true")
    parser.add_argument("--output", type=Path)
    args, remaining = parser.parse_known_args()
    if args.trace or args.geometry:
        result = replay(args.trace) if args.trace else audit_geometry()
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf8")
        else:
            print(text)
    else:
        unittest.main(argv=[__file__, *remaining])
