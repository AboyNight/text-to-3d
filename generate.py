"""Generate a multi-part 3D character/face/weapon from a text prompt.

Usage:
    python generate.py "un personnage" -o personnage.glb
    python generate.py "un visage" --split-parts
    python generate.py "une grande épée" --preview
"""
import argparse
import os

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label
from skimage import measure
import trimesh

import dataset
from model import VAE


def load_model(path="model.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = VAE(len(ckpt["vocab"]), latent=ckpt["latent"], cond=ckpt["cond"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def clean_channel(occ, threshold=0.45, smooth=0.8):
    grid = gaussian_filter(occ, sigma=smooth)
    grid = (grid - grid.min()) / max(1e-6, grid.max() - grid.min())
    binary = grid > threshold
    if binary.any():
        labels, n = label(binary)
        if n > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            grid = grid * (labels == sizes.argmax())
    return grid, binary


def part_to_mesh(occ, threshold=0.45, smooth=0.8):
    grid, _ = clean_channel(occ, threshold, smooth)
    if grid.max() <= threshold:
        return None
    verts, faces, _, _ = measure.marching_cubes(grid, level=threshold)
    verts /= occ.shape[0]
    verts -= verts.mean(axis=0)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    trimesh.repair.fix_normals(mesh)
    return mesh


def build_parts(occ, threshold=0.45):
    parts = {}
    for i, name in enumerate(dataset.PARTS):
        if occ[i].max() < 0.85:
            continue
        mesh = part_to_mesh(occ[i].numpy(), threshold)
        if mesh is not None:
            parts[name] = mesh
    return parts


def _rgba(hex_color):
    import matplotlib.colors
    r, g, b = matplotlib.colors.to_rgb(hex_color)
    return np.array([int(r * 255), int(g * 255), int(b * 255), 255], dtype=np.uint8)


def save_scene(parts, path):
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        mesh = mesh.copy()
        mesh.visual.face_colors = _rgba(dataset.PART_COLORS.get(name, "#999999"))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(path)
    return scene


def save_combined_obj(parts, path):
    merged = trimesh.util.concatenate(list(parts.values()))
    merged.export(path)


def save_split_parts(parts, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, mesh in parts.items():
        mesh.export(os.path.join(out_dir, f"{name}.obj"))


def save_preview(occ, path, threshold=0.45):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    colors = np.zeros(occ.shape[1:] + (4,))
    for i, name in enumerate(dataset.PARTS):
        _, binary = clean_channel(occ[i].numpy(), threshold)
        m = binary.transpose(0, 2, 1)
        colors[m] = to_rgb(dataset.PART_COLORS.get(name, "#999999")) + (1.0,)
    filled = colors[..., 3] > 0
    ax.voxels(filled, facecolors=colors, edgecolors="#222222", linewidth=0.1)
    ax.view_init(elev=18, azim=-55)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    fig.savefig(path, dpi=110, bbox_inches="tight", transparent=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("-o", "--output", default="output.glb")
    ap.add_argument("-m", "--model", default="model.pt")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--split-parts", action="store_true",
                    help="écrit aussi chaque partie dans <output>_parts/*.obj")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--zs", type=float, default=0.4,
                    help="échelle du latent (0 = déterministe, plus grand = plus varié)")
    args = ap.parse_args()

    model = load_model(args.model)
    with torch.no_grad():
        occ = model.generate(args.prompt, scale=args.zs)
    parts = build_parts(occ, threshold=args.threshold)
    if not parts:
        raise SystemExit("aucune partie générée — réessaie ou baisse --threshold")

    out = args.output
    root, ext = os.path.splitext(out)
    if ext.lower() in (".glb", ".gltf"):
        save_scene(parts, out)
    else:
        save_combined_obj(parts, out)
        save_scene(parts, root + ".glb")
    print(f"Parties générées : {', '.join(parts)}")
    print(f"Saved {out}")
    if ext.lower() not in (".glb", ".gltf"):
        print(f"Saved {root}.glb")
    if args.split_parts:
        save_split_parts(parts, root + "_parts")
        print(f"Saved {root}_parts/ ({len(parts)} fichiers .obj)")
    if args.preview:
        png = root + ".png"
        save_preview(occ, png, threshold=args.threshold)
        print(f"Saved {png}")


if __name__ == "__main__":
    main()
