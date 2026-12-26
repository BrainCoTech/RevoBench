"""Audit the sweep at the solver rate in the moving scoop frame."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import require

RATE = 60
SUBSTEPS = 8
PAPERS = ("waste_1", "waste_2", "waste_3")
BODIES = ("dustpan", "brush", *PAPERS)
FINGERS = ("thumb", "index", "middle", "ring", "little")
ORIGIN = np.array([0.0, 0.60, 0.8225])
GRIP_LINKS = (
    "right_index_MPR_Link",
    "right_little_MPR_Link",
    "right_thumb_DIP_Link",
    "right_little_DIP_Link",
)


def minimum_heights(poses, meshes):
    """Lowest original mesh vertex above the desk in mm for each fetched pose."""
    poses = np.asarray(poses, float)
    require(
        poses.ndim == 3
        and poses.shape[1:] == (len(BODIES), 7)
        and len(poses) > 0
        and len(meshes) == len(BODIES)
        and np.isfinite(poses).all()
        and np.allclose(np.linalg.norm(poses[:, :, 3:], axis=2), 1, atol=1e-5),
        "Incomplete mesh pose evidence",
    )
    result = (poses[:, :, 2] - ORIGIN[2]) * 1000
    for j, vertices in enumerate(meshes):
        points = np.asarray(vertices, float)
        require(
            points.ndim == 2
            and points.shape[1] == 3
            and len(points) >= 4
            and np.isfinite(points).all(),
            "Missing object mesh",
        )
        # A linear projection reaches its minimum at an original hull vertex.
        # The hull is used only for this calculation, never for simulation.
        extrema = points[ConvexHull(points).vertices] * 1000
        vertical = Rotation.from_quat(poses[:, j, 3:]).as_matrix()[:, 2]
        for start in range(0, len(poses), 512):
            span = slice(start, start + 512)
            result[span, j] += (vertical[span] @ extrema.T).min(axis=1)
    return result


def verify_heights(poses, meshes):
    z = minimum_heights(poses, meshes)
    for j, name in enumerate(BODIES):
        step = int(z[:, j].argmin())
        require(
            z[step, j] >= -0.5,
            f"{name}: mesh below desk by {-z[step, j]:.4f} mm at step {step + 1}",
        )
    return dict(zip(BODIES, z.min(axis=0).tolist(), strict=True))


HZ = RATE * SUBSTEPS


def rotations(poses):
    require(
        np.isfinite(poses).all()
        and np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-5),
        "Invalid tracked pose",
    )
    return (
        Rotation.from_quat(poses[..., 3:].reshape(-1, 4))
        .as_matrix()
        .reshape(*poses.shape[:-1], 3, 3)
    )


def posture(palms, grip, centers, orient, held):
    """-X points out through the white back and LED, +Z runs along each hand."""
    hand = rotations(palms)
    up = -hand[:, :, 2, 0]
    require(np.all(up > 0) and np.all(up[held] > 0.7), "Palm turned up or sideways")
    mid = centers[:, :2] + np.einsum("nsij,sj->nsi", orient[:, :2], [[-182, 0, 32], [120, 0, 32]])
    offset = mid - (palms[:, :, :3] - ORIGIN) * 1000
    local = np.einsum("nsji,nsj->nsi", hand, offset)[held]
    require(
        np.all(offset[held, :, 2] < -75)
        and np.all((local > [55, -25, 90]) & (local < [125, 25, 155])),
        "Handle midpoint outside palm",
    )
    # From little finger to index knuckle and from little fingertip to thumb.
    span = np.einsum("nki,ni->nk", grip[:, ::2] - grip[:, 1::2], -orient[:, 1, :, 0]) * 1000
    require(np.all(span[held] > 15), "Reversed brush grip")
    return {
        "min_back_up": up[held].min(0).tolist(),
        "min_forward_span_mm": span[held].min(0).tolist(),
        "max_midpoint_lateral_mm": np.abs(local[:, :, 1]).max(0).tolist(),
    }


def check(rows, com_mm, robot_links):
    """Use measured geometry and signed normal loads. No phase labels are trusted."""
    n = len(rows) * SUBSTEPS
    require(n > HZ and len(robot_links) == 66, "Missing sweep history")
    poses = np.asarray([row.poses for row in rows], float)
    require(poses.shape == (len(rows), SUBSTEPS, 5, 7), "Missing object samples")
    poses = poses.reshape(n, 5, 7)
    r = rotations(poses)
    p = (poses[:, :, :3] - ORIGIN) * 1000
    pan = r[:, 0]
    brush = r[:, 1]
    com = p + np.einsum("nkij,kj->nki", r, com_mm)
    paper = np.einsum("nji,nkj->nki", pan, com[:, 2:] - p[:, :1])
    push = np.zeros((n, 3))
    support = np.zeros_like(push)
    desk = np.zeros_like(push)
    pads = np.zeros((n, 2, 5))
    grounded = np.zeros(n)
    pan_load = np.zeros(n)
    lip_load = np.zeros(n)
    ramp = np.zeros(n)
    for tick, row in enumerate(rows):
        for s, a, b, kind, f, depth, x, y, z, nx, ny, nz, ca, cb in row.contacts:
            require(
                1 <= s <= SUBSTEPS
                and np.isfinite([f, depth, x, y, z, nx, ny, nz]).all()
                and f >= 0,
                "Invalid contact",
            )
            t = tick * SUBSTEPS + s - 1
            # Order the pair as paper / robot / brush / pan / table, keeping
            # the normal pointing from the second body towards the first.
            if b in PAPERS or (
                a not in PAPERS
                and (b in robot_links or a == "desk" or (a == "dustpan" and b == "brush"))
            ):
                a, b, ca, cb = b, a, cb, ca
                nx, ny, nz = -nx, -ny, -nz
            if a in PAPERS:
                j = PAPERS.index(a)
                require(
                    b not in robot_links and not b.startswith(("left_", "right_")),
                    "Hand touched paper",
                )
                require(b not in PAPERS, "Paper collision")
                if b == "brush":
                    q = brush[t].T @ ([x, y, z] - p[t, 1])
                    require(
                        cb == "bristles"
                        and abs(q[0]) <= 1
                        and abs(q[1]) <= 45
                        and -1 <= q[2] <= 27,
                        "Non-bristle push",
                    )
                    inward = -pan[t, :, 0] @ [nx, ny, nz]
                    if inward > 0.8:
                        push[t, j] += f * inward
                elif b == "dustpan" and cb == "floor" and nz > 0.9:
                    support[t, j] += f * nz
                elif b == "desk":
                    desk[t, j] += f
            elif a in robot_links and b in BODIES[:2]:
                i = BODIES.index(b)
                require(a.startswith(("left_", "right_")[i]) and cb == "handle", "Wrong tool grip")
                if kind == "soft":
                    finger = a.split("_")[1]
                    require(finger in FINGERS and "_DIP_" in a, "Unexpected pad")
                    # Count opposing contacts on the shaft itself. The thumb
                    # has to stay in the central half of the 132 mm grip.
                    local = r[t, i].T @ ([x, y, z] - p[t, i])
                    axial = local[0] - (-182 if i == 0 else 120)
                    thumb = finger == "thumb"
                    if (
                        abs(axial) < (33 if thumb else 65)
                        and (local[1] < -4 if thumb else local[1] > 4)
                        and abs(local[2] - 32) < 11
                    ):
                        pads[t, i, FINGERS.index(finger)] += f
            elif a == "brush" and b in ("desk", "dustpan"):
                require(ca == "bristles", "Brush back on work surface")
                if b == "desk":
                    grounded[t] += f
                elif cb in ("lip", "floor"):
                    ramp[t] += f
            elif a == "dustpan" and b == "desk":
                pan_load[t] += f
                if ca == "lip":
                    lip_load[t] += f
    crossing = []
    for j, name in enumerate(PAPERS):
        x = paper[:, j, 0]
        require(x[0] > 12 and desk[:HZ, j].max() > 0, "Paper did not start on desk")
        inside = np.flatnonzero(x <= 0)
        require(len(inside) > 0, f"{name} never crossed lip")
        t = int(inside[0])
        require(abs(paper[t, j, 1]) < 60 and 0 < paper[t, j, 2] < 20, "Missed mouth")
        require(np.all(x[t:] <= 0), "Paper rollback")
        require(
            t >= 24
            and push[t, j] > 0
            and np.count_nonzero(push[t - 24 : t, j]) >= 20
            and x[t - 24] - x[t] > 1,
            "No direct bristle drive across lip",
        )
        crossing.append(t)
    first = int(np.flatnonzero(push.any(1))[0])
    last = int(np.flatnonzero(push.any(1))[-1])
    # The brush must clear the opening and stay clear, including after release.
    corners = np.array([[x, y, 0] for x in (0, 54) for y in (-44, 44)])
    tips = p[:, 1, None, :] + corners @ brush.transpose(0, 2, 1)
    clear = np.einsum("ni,nki->nk", pan[:, :, 0], tips - p[:, :1]).min(1) > 15
    end = max(last, int(np.flatnonzero(~clear)[-1]) if not clear.all() else 0) + 1
    require(n - end >= HZ, "Short retention")
    x, y, z = paper[end:].transpose(2, 0, 1)
    require(
        np.all((x < -21) & (x > -112) & (abs(y) < 71) & (z > 2) & (z < 20))
        and np.all(support[end:] > 0)
        and not desk[end:].any(),
        "Missing continuous 3/3 floor support",
    )
    active = slice(first, end)
    table = slice(first, max(crossing) + 1)
    require(np.all(brush[active, 2, 2] > 0.97), "Brush tilted off bristles")
    gap = tips[:, :, 2].min(1)
    require(np.max(gap[table]) <= 0.5 and np.all(grounded[table] > 0), "Bristles off desk")
    require(
        np.all(pan_load[active] > 0) and lip_load[table].max() > 0 and ramp[active].max() > 0,
        "No grounded scoop or ramp contact",
    )
    loads = pads.reshape(-1, SUBSTEPS, 2, 5).mean(1)[
        first // SUBSTEPS : (end + SUBSTEPS - 1) // SUBSTEPS
    ]
    require(
        np.all(loads[:, :, 0] > 0.05)
        and np.all(loads[:, 1, 1:4] > 0.03)
        and np.all((loads[:, 0, 1:] > 0.03).sum(1) >= 2),
        "Lost multi-finger pad grip",
    )
    palms = np.concatenate([row.palms for row in rows])
    grip = np.concatenate([row.right_grip for row in rows])
    require(
        palms.shape == (n, 2, 7) and grip.shape == (n, 4, 3) and np.isfinite(grip).all(),
        "Missing hand tracking",
    )
    held = pads.any((1, 2))
    held[active] = True
    # Both corners of the lip must remain seated. A scoop pivoting on its
    # back wall can still have a positive table reaction.
    lip_z = p[:, 0, 2] + 74 * np.abs(pan[:, 2, 1])
    require(np.max(lip_z[active]) <= 0.5, "Lifted scoop lip")
    posture_stats = posture(palms, grip, p, r, held)
    return dict(
        inside=3,
        hand_papers=0,
        rollbacks=0,
        table_supported=0,
        paper_collisions=0,
        crossing_steps=crossing,
        first_push_step=first,
        withdrawn_step=end,
        retained_s=(n - end) / HZ,
        crossing_force_N=push[crossing, np.arange(3)].tolist(),
        min_pad_N=loads.min(0).tolist(),
        bristle_desk_fraction=float(np.mean(grounded[table] > 0)),
        max_table_gap_mm=float(gap[table].max()),
        max_lip_height_mm=float(lip_z[active].max()),
        pan_off_table_steps=int(np.sum(pan_load[active] == 0)),
        lip_peak_N=float(lip_load[active].max()),
        ramp_peak_N=float(ramp[active].max()),
        **posture_stats,
    )


def verify_mt(samples, regions, metrics, ticks):
    """Audit the live Viewer stream alongside the solver result, at video rate."""
    require(len(samples) == ticks // 2 + 27, "Missing Viewer samples")
    times = np.array([s["tick"] for s in samples])
    require(
        all(
            s["frame"] == i
            and s["tick"] == min(ticks, 2 * max(0, i - 10))
            and s["max_stage_matrix_error"] < 2e-6
            for i, s in enumerate(samples)
        ),
        "Viewer / MT desynchronization",
    )
    active = (times * SUBSTEPS >= metrics["first_push_step"]) & (
        times * SUBSTEPS <= metrics["withdrawn_step"]
    )
    require(active.any(), "No MT stroke")
    result = {}
    for side, tool in zip(("left", "right"), BODIES[:2], strict=True):
        require(
            all(s[side]["targets"] == ["/World/Objects/" + tool] for s in samples),
            "Wrong tactile target",
        )
        depth = np.asarray([s[side]["depth_mm"] for s in samples])
        channels = np.asarray([s[side]["pressure"] for s in samples])
        labels = np.asarray(regions[side])
        require(
            depth.shape == (len(times), 5)
            and channels.shape == (len(times), 451)
            and labels.shape == (451,)
            and np.isfinite(depth).all()
            and np.isfinite(channels).all(),
            "Invalid MT data",
        )
        tips = []
        for finger in FINGERS:
            mask = labels == finger + "_tip"
            require(mask.any(), "Missing tip region")
            tips.append(channels[:, mask].max(1))
        pressure = np.column_stack(tips)
        live = (depth[active] > 0.15) & (pressure[active] > 0)
        require(live[:, 0].all() and np.all(live.sum(1) >= 3), "Lost multi-finger MT")
        result[side] = {
            "min_digits": int(live.sum(1).min()),
            "min_depth_mm": depth[active].min(0).tolist(),
            "min_tip_pressure": pressure[active].min(0).tolist(),
        }
    return result
