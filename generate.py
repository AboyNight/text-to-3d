"""Generate multi-part 3D models (characters, faces, weapons) from text.

Interactive terminal (default):
    python generate.py

Direct mode (for scripts):
    python generate.py "un visage" -o visage.glb --preview --split-parts
"""
import argparse
import datetime
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label
from skimage import measure
import trimesh

import dataset
from model import VAE

_MODEL = None


# ---------------------------------------------------------------- progress UI

def bar(pct, width=26):
    pct = max(0.0, min(1.0, pct))
    return ("#" * int(pct * width)).ljust(width, ".") + f" {int(pct * 100):3d}%"


def step(label, pct):
    print(f"  [{label}] {bar(pct)}", flush=True)


def load_model(path="model.pt", device="cpu"):
    global _MODEL
    if _MODEL is None:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = VAE(len(ckpt["vocab"]), latent=ckpt["latent"], cond=ckpt["cond"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _MODEL = model
    return _MODEL


# ---------------------------------------------------------------- mesh parts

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


def build_parts(occ, threshold=0.45, progress=False):
    parts = {}
    n = len(dataset.PARTS)
    for i, name in enumerate(dataset.PARTS):
        if occ[i].max() < 0.85:
            continue
        mesh = part_to_mesh(occ[i].numpy(), threshold)
        if mesh is not None:
            parts[name] = mesh
        if progress:
            step("maillage", (i + 1) / n)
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


# ---------------------------------------------------------------- interactive

MODELS_TABLE = []


def _build_models_table():
    for cls in dataset.CLASSES:
        words = sorted(set(dataset.FR[cls] + dataset.EN[cls]))
        MODELS_TABLE.append((cls, dataset.CLASS_PARTS[cls], words))


def print_models_list():
    print("\nModeles disponibles :")
    for cls, parts, words in MODELS_TABLE:
        print(f"\n  - {cls}")
        print(f"      parties : {', '.join(parts)}")
        print(f"      mots-cles : {', '.join(words)}")
    print("\n  + taille : petit/petite, grand/grande, small/big...")
    print("  + un prompt peut melanger francais et anglais.\n")


def print_help():
    print("""
Commandes :
  <prompt>        genere le modele (ex: "un grand personnage")
  liste           affiche tous les modeles et mots-cles reconnus
  aide            affiche cette aide
  quitter         ferme le programme

Le resultat est ecrit dans modeles/<nom>/ :
  modele.glb        a ouvrir dans Blender/Unity (parties separees, animables)
  modele.obj        modele combine
  parties/*.obj     un fichier par partie (yeux, bouche, bras...)
  apercu.png        apercu colore
  infos.txt         details de la generation
""")


def detect_size(prompt):
    small = set(dataset.SIZE_WORDS["small_fr"] + dataset.SIZE_WORDS["small_en"])
    big = set(dataset.SIZE_WORDS["big_fr"] + dataset.SIZE_WORDS["big_en"])
    if any(t in small for t in prompt.lower().split()):
        return "petite"
    if any(t in big for t in prompt.lower().split()):
        return "grande"
    return "moyenne"


def slugify(prompt):
    s = "".join(c if c.isalnum() else "_" for c in prompt.lower().strip())
    s = "_".join(s.split())[:40].strip("_")
    return s or "modele"


def next_output_dir(base="modeles"):
    os.makedirs(base, exist_ok=True)
    n = len([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]) + 1
    return f"{n:02d}"


def generate_interactive(prompt, out_dir, threshold=0.45):
    cls = dataset.infer_class(prompt)
    size = detect_size(prompt)
    print(f"\n  Analyse du prompt : classe={cls or 'inconnue'}, taille={size}")
    if cls is None:
        print("  ! Aucun mot-cle reconnu. Tapez 'liste' pour voir les mots-cles.")
        return None
    step("analyse", 1.0)

    print("  Chargement du modele IA (model.pt, 2.5 Mo)...")
    model = load_model()
    step("chargement", 1.0)

    print(f"  Generation IA de la forme '{cls}'...")
    t0 = time.time()
    with torch.no_grad():
        occ = model.generate(prompt, scale=0.4)
    step("generation IA", 1.0)
    print(f"  ... termine en {time.time() - t0:.1f}s")

    print("  Conversion en maillage 3D, partie par partie :")
    parts = build_parts(occ, threshold=threshold, progress=True)

    os.makedirs(out_dir, exist_ok=True)
    parts_dir = os.path.join(out_dir, "parties")
    print(f"  Export dans {out_dir}/ :")
    files = ["modele.glb", "modele.obj", "apercu.png", "infos.txt"]
    for i, f in enumerate(files):
        if f == "modele.glb":
            save_scene(parts, os.path.join(out_dir, f))
        elif f == "modele.obj":
            save_combined_obj(parts, os.path.join(out_dir, f))
        elif f == "apercu.png":
            save_preview(occ, os.path.join(out_dir, f), threshold=threshold)
        elif f == "infos.txt":
            with open(os.path.join(out_dir, f), "w") as fh:
                fh.write(f"prompt : {prompt}\nclasse : {cls}\ntaille : {size}\n"
                         f"parties : {', '.join(parts)}\n"
                         f"fichiers : modele.glb, modele.obj, apercu.png, parties/*.obj\n"
                         f"date : {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        save_split_parts(parts, parts_dir)
        step("export", (i + 1) / len(files))

    print(f"\n  >>> OK ! {len(parts)} parties generees : {', '.join(parts)}")
    print(f"  >>> Ouvrez {os.path.join(out_dir, 'modele.glb')} dans Blender ou Unity,")
    print("      chaque partie est un objet separe que vous pouvez animer.\n")
    return out_dir


def interactive_loop():
    print("=" * 62)
    print("  TEXT-TO-3D : generateur de modeles 3D multi-parties")
    print("  personnages, visages et armes - a partir d'un texte (FR/EN)")
    print("=" * 62)
    _build_models_table()
    print_help()
    print("  Tapez 'liste' pour voir tous les modeles possibles.\n")
    while True:
        try:
            prompt = input("Votre requete > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir !")
            break
        if not prompt:
            continue
        low = prompt.lower()
        if low in ("quitter", "exit", "q"):
            print("Au revoir !")
            break
        if low in ("aide", "help", "?"):
            print_help()
            continue
        if low in ("liste", "ls", "modeles"):
            print_models_list()
            continue
        out_dir = os.path.join("modeles", next_output_dir() + "_" + slugify(prompt))
        try:
            generate_interactive(prompt, out_dir)
        except Exception as e:
            print(f"  ! Erreur : {e}\n")


# ---------------------------------------------------------------- direct mode

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default=None,
                    help="prompt texte ; sans prompt => mode terminal interactif")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("-m", "--model", default="model.pt")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--split-parts", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--zs", type=float, default=0.4)
    args = ap.parse_args()

    if args.prompt is None:
        interactive_loop()
        return

    model = load_model(args.model)
    with torch.no_grad():
        occ = model.generate(args.prompt, scale=args.zs)
    parts = build_parts(occ, threshold=args.threshold)
    if not parts:
        raise SystemExit("aucune partie generee - reessayez ou baissez --threshold")

    out = args.output or "output.glb"
    root, ext = os.path.splitext(out)
    if ext.lower() in (".glb", ".gltf"):
        save_scene(parts, out)
    else:
        save_combined_obj(parts, out)
        save_scene(parts, root + ".glb")
    print(f"Parties generees : {', '.join(parts)}")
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
