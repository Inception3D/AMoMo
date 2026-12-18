"""Point clouds, 2D overlays and viser scenes for predicted AMoMo trajectories."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Perceptual trajectory palette: Start/Contact (emerald-cyan) -> Mid (sky) -> End (coral)
_PALETTE_STOPS = np.array(
    [
        [0.0, 0x00, 0xE5, 0xA8],
        [0.45, 0x22, 0xB8, 0xF0],
        [1.0, 0xFF, 0x5E, 0x3A],
    ],
    dtype=np.float64,
)


def waypoint_colors(count=16):
    """Return [count, 3] uint8 RGB colors interpolated from start (teal) to end (coral)."""
    t = np.linspace(0.0, 1.0, count)
    stops = _PALETTE_STOPS[:, 0]
    rgb = np.column_stack(
        [np.interp(t, stops, _PALETTE_STOPS[:, c]) for c in (1, 2, 3)]
    )
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def load_rgb_and_depth_m(rgb_path, depth_path, depth_unit):
    """Load native RGB uint8 [H, W, 3] and metric float32 depth [H, W] in metres."""
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    depth_path = Path(depth_path)
    if depth_path.suffix.lower() == ".npy":
        raw = np.load(depth_path, allow_pickle=False)
    elif depth_path.suffix.lower() == ".png":
        with Image.open(depth_path) as image:
            raw = np.asarray(image)
    else:
        raise ValueError("Depth must be a .npy or .png file")
    if raw.shape != rgb.shape[:2]:
        raise ValueError(
            f"Depth shape {raw.shape} does not match RGB shape {rgb.shape[:2]}"
        )
    if depth_unit not in ("m", "mm"):
        raise ValueError("depth_unit must be 'm' or 'mm'")
    depth_m = raw.astype(np.float32) / (1000.0 if depth_unit == "mm" else 1.0)
    return rgb, depth_m


def build_scene_pointcloud(
    rgb,
    depth_m,
    intrinsics,
    *,
    trajectory_xyz=None,
    max_points=45_000,
    edge_threshold=0.04,
):
    """Unproject valid RGB-D pixels to camera-frame XYZ (X right, Y down, Z forward, metres)."""
    h, w = depth_m.shape
    fx, fy, cx, cy = (
        intrinsics[0] * w,
        intrinsics[1] * h,
        intrinsics[2] * w,
        intrinsics[3] * h,
    )
    valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 65.0)
    if edge_threshold is not None and valid.any():
        gy, gx = np.gradient(np.where(valid, depth_m.astype(np.float64), np.nan))
        rel_grad = np.hypot(gx, gy) / np.maximum(depth_m, 1e-6)
        valid &= np.isfinite(rel_grad) & (rel_grad < edge_threshold)
    if trajectory_xyz is not None and valid.any():
        traj = np.asarray(trajectory_xyz, dtype=np.float64)
        z_hi = float(traj[:, 2].max()) + max(
            1.2, 0.8 * float(traj[:, 2].max() - traj[:, 2].min())
        )
        clipped = valid & (depth_m <= max(z_hi, float(np.percentile(depth_m[valid], 85))))
        if clipped.sum() >= 500:
            valid = clipped

    yy, xx = np.mgrid[:h, :w]
    count = int(valid.sum())
    if count == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), 1
    stride = max(1, int(math.ceil(math.sqrt(count / max(1, max_points)))))
    keep = valid & (xx % stride == 0) & (yy % stride == 0)
    z = depth_m[keep].astype(np.float32)
    x = ((xx[keep].astype(np.float32) + 0.5 - cx) / fx) * z
    y = ((yy[keep].astype(np.float32) + 0.5 - cy) / fy) * z
    xyz = np.stack([x, y, z], axis=1)
    colors = rgb[keep].astype(np.uint8)
    return xyz, colors, stride


def draw_overlay(rgb, uv_normalized, *, contact_uv=None):
    """Draw the projected 16-waypoint trajectory on the RGB image."""
    image = Image.fromarray(rgb)
    w, h = image.size
    scale = 2
    canvas = image.resize((w * scale, h * scale), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(canvas)
    pts = np.asarray(uv_normalized, dtype=np.float64) * [w * scale, h * scale]
    colors = [tuple(int(c) for c in rgb_) for rgb_ in waypoint_colors(len(pts))]
    width = max(6, round(min(w, h) * 0.008 * scale))
    for i in range(len(pts) - 1):
        draw.line([tuple(pts[i]), tuple(pts[i + 1])], fill=(255, 255, 255), width=width + 4)
    for i in range(len(pts) - 1):
        draw.line([tuple(pts[i]), tuple(pts[i + 1])], fill=colors[i + 1], width=width)
    for i, (x, y) in enumerate(pts):
        r = width * (1.4 if i in (0, len(pts) - 1) else 0.7)
        draw.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill=(255, 255, 255))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colors[i])
    if contact_uv is not None:
        cx, cy = contact_uv[0] * w * scale, contact_uv[1] * h * scale
        r = width * 3
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255), width=width // 2 + 2)
    return np.asarray(canvas.resize((w, h), Image.Resampling.LANCZOS))


def add_scene(server, name, rgb, depth_m, intrinsics, prediction):
    """Add the point cloud, trajectory and input camera of one example under /<name>."""
    xyz = np.asarray(prediction["xyz_camera_m"], dtype=np.float32)
    cloud, cloud_rgb, stride = build_scene_pointcloud(
        rgb, depth_m, intrinsics, trajectory_xyz=xyz, max_points=300_000
    )
    extent = float(np.median(cloud[:, 2])) if len(cloud) else float(xyz[:, 2].mean())
    h, w = depth_m.shape
    # Match point size to the spacing of sampled pixels at the median depth.
    point_size = 2.0 * stride * extent / (intrinsics[0] * w)
    colors = waypoint_colors(len(xyz))
    root = server.scene.add_frame(f"/{name}", show_axes=False)
    handles = dict(
        root=root,
        cloud=server.scene.add_point_cloud(
            f"/{name}/cloud",
            cloud,
            cloud_rgb,
            point_size=point_size,
            point_shape="rounded",
        ),
        trajectory=server.scene.add_line_segments(
            f"/{name}/trajectory",
            np.stack([xyz[:-1], xyz[1:]], axis=1),
            np.stack([colors[1:], colors[1:]], axis=1),
            thickness=10.0,
            thickness_units="screen",
        ),
    )
    for i, point in enumerate(xyz):
        endpoint = i in (0, len(xyz) - 1)
        server.scene.add_icosphere(
            f"/{name}/waypoints/{i:02d}",
            radius=extent * (0.016 if endpoint else 0.008),
            color=tuple(int(c) for c in colors[i]),
            position=tuple(float(v) for v in point),
            cast_shadow=False,
            receive_shadow=False,
        )
    server.scene.add_label(f"/{name}/labels/start", "start", position=tuple(float(v) for v in xyz[0]))
    server.scene.add_label(f"/{name}/labels/end", "end", position=tuple(float(v) for v in xyz[-1]))
    handles["camera"] = server.scene.add_camera_frustum(
        f"/{name}/camera",
        fov=2 * math.atan(0.5 / intrinsics[1]),
        aspect=w / h,
        scale=extent * 0.06,
        image=rgb,
        format="jpeg",
        color=(120, 120, 120),
        thickness=2.0,
        thickness_units="screen",
    )
    handles["point_size"] = point_size
    return handles, extent
