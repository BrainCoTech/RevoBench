"""Procedural hamburger skins, in meters. Each ring runs counterclockwise from below to above."""

import numpy as np
from pxr import UsdGeom, Vt


def mesh(parent, name, rings, colors):
    """Join and cap each set of rings, batching disconnected seeds into one mesh."""
    rings = np.asarray(rings, dtype="f")
    rows, cols = rings.shape[-3:-1]
    rings = rings.reshape(-1, rows, cols, 3)
    colors = np.broadcast_to(colors, rings.shape)
    caps = [0, -1]
    points = np.concatenate([rings.reshape(len(rings), -1, 3), rings[:, caps].mean(2)], axis=1)
    tints = np.concatenate([colors.reshape(len(rings), -1, 3), colors[:, caps].mean(2)], axis=1)
    grid = np.arange(rows * cols).reshape(rows, cols)
    a, b = grid[:-1].ravel(), np.roll(grid[:-1], -1, axis=1).ravel()
    sides = (np.c_[a, b, b + cols], np.c_[a, b + cols, a + cols])
    bottom = np.c_[b[:cols], a[:cols], np.full(cols, grid.size)]
    top = np.c_[grid[-1], np.roll(grid[-1], -1), np.full(cols, grid.size + 1)]
    faces = np.vstack((*sides, bottom, top))
    faces = faces + np.arange(len(rings))[:, None, None] * points.shape[1]
    faces = faces.reshape(-1, 3)
    points = points.reshape(-1, 3)
    i, j, k = faces.T
    normals = np.zeros_like(points)
    cross = np.cross(points[j] - points[i], points[k] - points[i])
    cross /= np.linalg.norm(cross, axis=1, keepdims=True)
    for index in (i, j, k):
        np.add.at(normals, index, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    part = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild(name))
    part.CreateSubdivisionSchemeAttr("none")
    part.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    part.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    part.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    part.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    part.SetNormalsInterpolation("vertex")
    part.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(tints.reshape(-1, 3).astype("f")))
    part.GetDisplayColorPrimvar().SetInterpolation("vertex")
    return points, faces


def seeds(parent, centers, normals, angle, size, color):
    # Orient each small teardrop in its local tangent plane.
    e = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=-1)
    v = np.cross(normals, e)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    basis = np.stack([np.cross(v, normals), v, normals], axis=1)
    z = np.linspace(-0.85, 0.85, 4)[:, None]
    t = np.arange(8) * np.pi / 4
    x = np.sqrt(1 - z**2) * np.cos(t)
    y = np.sqrt(1 - z**2) * np.sin(t) * (1 - 0.27 * x)
    shape = np.stack(np.broadcast_arrays(x, y, z), axis=-1) * size
    rings = centers[:, None, None] + np.einsum("ijc,ncd->nijd", shape, basis)
    return mesh(parent, "seeds", rings, color)[0]


def food(parent, name, radius, height):
    """Draw the layer and return its closed skin and convex collision point sets."""
    rng = np.random.default_rng(324)
    a = np.arange(112) * (2 * np.pi / 112)
    hulls = []

    def profile(*rings):
        r, z = np.asarray(rings).T
        return np.broadcast_arrays(r[:, None], z[:, None], a)[:2]

    def skin(r, z, tint, *, rims=(), stride=14):
        xy = radius * r
        xyz = np.stack([xy * np.cos(a), xy * np.sin(a), height * (z - 0.5)], axis=-1)
        points, faces = mesh(parent, "skin", xyz, np.clip(tint, 0, 1))
        rings = points[:-2].reshape(xyz.shape)
        if rims:
            # Keep a single bearing surface on each flat center. Hull the
            # intervening rim in sectors, separately above and below each fold.
            core = np.r_[0 : rims[0], rims, rims[-1] + 1 : len(rings)]
            hulls.append(rings[core].reshape(-1, 3))
            for start in range(0, len(a), stride):
                cols = (start + np.arange(stride + 1)) % len(a)
                for first, last in zip(rims, rims[1:]):
                    hulls.append(rings[first : last + 1, cols].reshape(-1, 3))
        return points, faces

    def blend(first, second, amount):
        return np.array(first) + np.clip(amount, 0, 1)[..., None] * np.subtract(second, first)

    if name in ("bottom_bun", "top_bun"):
        # A broad heel, a pale cut edge and a toasted, gently irregular brioche dome.
        top = name == "top_bun"
        if top:
            # The central sesame seed reaches the nominal top of the bun.
            dome = 0.72 - (0.00015 + 0.85 * 0.00058) / height
            u = np.linspace(0.1, np.pi / 2 - 0.05, 18)
            crown = zip(np.cos(u), 0.28 + dome * np.sin(u))
            r, z = profile((0.8, 0), (0.95, 0), (0.99, 0.064), (1, 0.28), *crown)
        else:
            r, z = profile(
                (0.7, 0),
                (0.84, 0),
                (0.94, 0.12),
                (0.99, 0.31),
                (1, 0.5),
                (1, 0.78),
                (0.98, 0.96),
                (0.96, 1),
                (0.90, 1),
                *((v, 1) for v in np.linspace(0.87, 0.04, 15)),
            )
        crust = (0.94, 0.376, 0.054)
        crumb = (1, 0.69, 0.33)
        toast = z if top else 1 - z
        tint = blend(crumb, crust, (toast - 0.04) * 3.5)
        tint = blend(tint, (0.53, 0.135, 0.019), 1.4 * (toast - 0.52))
        noise = rng.normal(0, 0.045, r.shape) + 0.054 * np.cos(7 * a + 4 * z)
        noise *= np.minimum(1, r * 2.5)
        surface = skin(
            r * (1 + 0.006 * np.sin(5 * a) + 0.027 * noise),
            z,
            tint * (1 + noise[..., None]),
            rims=() if top else (1, 7),
        )
        if top:
            i = np.arange(58)
            t = i * 2.4 + rng.uniform(-0.045, 0.045, len(i))
            q = 0.88 * np.sqrt(i / (len(i) - 1))
            x, y, h = q * np.cos(t), q * np.sin(t), np.sqrt(1 - q * q)
            normal = np.c_[x, y, h * radius / (dome * height)]
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            center = np.c_[radius * x, radius * y, height * (dome * h - 0.22)]
            sesame = seeds(
                parent,
                center + normal * 0.00015,
                normal,
                rng.uniform(0, np.pi, len(i)),
                (0.00195, 0.00093, 0.00058),
                (1, 0.825, 0.49),
            )
            points = surface[0]
            rings = points[:-2].reshape(-1, len(a), 3)
            angles = np.arctan2(sesame[:, 1], sesame[:, 0])
            crown = np.linalg.norm(sesame[:, :2], axis=1) < 0.002
            for start in range(0, len(a), 14):
                cols = (start + np.arange(15)) % len(a)
                sector = (angles - a[start]) % (2 * np.pi) <= np.pi / 4
                hulls.append(
                    np.vstack((points[-2:], rings[:, cols].reshape(-1, 3), sesame[sector | crown]))
                )

    elif name == "patty":
        edge = [(0.82, 0), (0.93, 0.04), (0.99, 0.11), (1, 0.20)]
        edge += [(1, z) for z in np.linspace(0.3, 0.8, 7)]
        r, z = profile(
            *edge, (0.99, 0.90), (0.93, 0.966), *((v, 1) for v in np.linspace(0.88, 0.025, 28))
        )
        grain = rng.normal(0, 1, r.shape)
        edge_noise = 0.008 * np.sin(11 * a) + 0.006 * np.sin(27 * a + 4 * z) + 0.005 * grain
        grill = np.exp(-14 * np.sin(10 * r * np.cos(a + 0.6)) ** 2) * (z > 0.9)
        shade = 0.58 + (0.17 * grain + 0.08 * np.cos(16 * a)) * np.minimum(1, r * 3) - 0.95 * grill
        tint = blend((0.029, 0.006, 0.003), (0.32, 0.085, 0.022), shade)
        surface = skin(r * (1 + edge_noise), z - grill * 0.026, tint, rims=(0, 13))

    elif name == "lettuce":
        # Two curled margins with fine ripples opening out from the center of the leaf.
        r, z = profile(
            (0.67, 0),
            (0.8, 0),
            (0.9, 0.14),
            (1.01, 0.19),
            (1.045, 0.22),
            (1.043, 0.31),
            (1, 0.34),
            (0.91, 0.45),
            (0.9, 0.52),
            (1.01, 0.56),
            (1.045, 0.61),
            (1.046, 0.73),
            (1, 0.78),
            (0.91, 0.84),
            (0.84, 0.95),
            (0.77, 1),
            *((v, 1) for v in np.linspace(0.72, 0.03, 10)),
        )
        edge = np.clip((r - 0.8) / 0.24, 0, 1)
        wave = 0.095 * np.sin(8 * a + 2 * r) + 0.063 * np.sin(21 * a) + 0.039 * np.sin(33 * a)
        ribs = np.cos(9 * a + r * 2)
        leaf = 0.43 + 0.27 * ribs + 0.21 * np.sin(27 * a) + 0.32 * z
        tint = blend((0.014, 0.15, 0.009), (0.25, 0.68, 0.026), leaf)
        tint = blend(tint, (0.68, 0.9, 0.22), (1 - r) * ribs**14)
        tint = blend((0.53, 0.77, 0.15), tint, r * 2.6)
        ruffle = 0.025 * np.cos(13 * a + z * 7) + 0.029 * ribs + 0.018 * np.sin(23 * a)
        surface = skin(r + edge * ruffle, z + edge * wave, tint, rims=(1, 8, 15), stride=2)

    elif name == "cheese":
        # Two thin, slightly rotated slices. The overhanging corners curl down.
        r, z = profile(
            (0.79, 0),
            (0.94, 0),
            (1, 0.06),
            (1, 0.37),
            (0.98, 0.44),
            (0.90, 0.5),
            (0.98, 0.55),
            (1, 0.6),
            (1, 0.91),
            (0.98, 0.96),
            (0.86, 1),
            (0.70, 1),
        )
        t = a - 0.24 - 0.095 * (z > 0.5)
        extent = 0.954 / (np.cos(t) ** 6 + np.sin(t) ** 6) ** (1 / 6)
        corner = np.maximum(r * extent - 0.97, 0)
        tint = blend((0.95, 0.31, 0.008), (1, 0.68, 0.038), 0.24 + 0.7 * z - 0.5 * (z == 0.5))
        surface = skin(r * extent, z - corner**2 * 3.4 * z, tint, rims=(1, 5, 10))

    elif name == "tomato":
        r, z = profile(
            (0.84, 0),
            (0.96, 0),
            (0.995, 0.074),
            (1, 0.24),
            (1, 0.89),
            (0.985, 0.975),
            *((v, 1) for v in np.linspace(0.96, 0.03, 25)),
        )
        # Five arcs of seed gel separated by ribs of lighter flesh.
        gel = np.clip((1 - ((r - 0.58) / 0.23) ** 2 - np.sin(2.5 * a) ** 2 * 1.3) * 4, 0, 1)
        gel *= z == 1
        tint = blend((0.69, 0.016, 0.005), (0.99, 0.125, 0.048), z == 1)
        tint = blend(tint, (0.53, 0.022, 0.003), gel)
        tint = blend(tint, (1, 0.52, 0.216), (0.35 - r) * 2)
        surface = skin(r * (1 + 0.011 * np.cos(5 * a)), z - 0.057 * gel, tint, rims=(1, 6))
        t = np.arange(5)[:, None] * (2 * np.pi / 5) + np.linspace(-0.235, 0.235, 5)
        t = t.ravel()
        q = rng.uniform(0.49, 0.64, len(t)) * radius
        center = np.c_[q * np.cos(t), q * np.sin(t), np.full(len(t), 0.449 * height)]
        seeds(
            parent,
            center,
            np.tile([0.0, 0.0, 1.0], (len(t), 1)),
            t,
            (0.0018, 0.00086, 0.00045),
            (1, 0.632, 0.12),
        )
    else:
        raise ValueError(f"Unknown burger layer {name}")
    return surface, hulls
