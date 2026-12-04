"""Synthetic text-to-3D dataset: multi-part voxel shapes (characters, faces,
weapons) paired with text prompts. Each shape is split into named parts
(eyes, mouth, arms...) on separate channels so they can be animated."""
import numpy as np

GRID = 32
PARTS = [
    "head", "torso", "arm_l", "arm_r", "leg_l", "leg_r",
    "eye_l", "eye_r", "nose", "mouth",
    "blade", "guard", "handle", "arc", "string", "barrel", "grip",
]
PART_INDEX = {p: i for i, p in enumerate(PARTS)}

CLASSES = ["person", "face", "sword", "axe", "bow", "gun"]
CLASS_PARTS = {
    "person": ["head", "torso", "arm_l", "arm_r", "leg_l", "leg_r"],
    "face": ["head", "eye_l", "eye_r", "nose", "mouth"],
    "sword": ["blade", "guard", "handle"],
    "axe": ["blade", "handle"],
    "bow": ["arc", "string"],
    "gun": ["barrel", "handle", "grip", "guard"],
}

FR = {
    "person": ["personnage", "personne", "humain", "bonhomme", "guerrier"],
    "face": ["visage", "tête", "portrait"],
    "sword": ["épée", "epee", "sabre", "lame"],
    "axe": ["hache", "hachette"],
    "bow": ["arc", "archet"],
    "gun": ["pistolet", "fusil", "revolver"],
}
EN = {
    "person": ["character", "person", "human", "warrior"],
    "face": ["face", "portrait"],
    "sword": ["sword", "blade"],
    "axe": ["axe", "hatchet"],
    "bow": ["bow"],
    "gun": ["gun", "pistol", "rifle", "revolver"],
}
SIZE_WORDS = {
    "small_fr": "petit petite petits".split(),
    "big_fr": "grand grande gros grosse".split(),
    "small_en": "small tiny mini".split(),
    "big_en": "big large huge tall".split(),
}
NEUTRAL = ["", "3d", "model", "voxel", "simple", "stylized", "low poly"]

PART_COLORS = {
    "head": "#e8b98a", "torso": "#4a7fb5", "arm_l": "#e8b98a", "arm_r": "#e8b98a",
    "leg_l": "#3a3f4a", "leg_r": "#3a3f4a", "eye_l": "#ffffff", "eye_r": "#ffffff",
    "nose": "#d9a06b", "mouth": "#b5484d", "blade": "#c8ccd4", "guard": "#8a6d3b",
    "handle": "#5c4023", "arc": "#8a5a2b", "string": "#dddddd",
    "barrel": "#555b66", "grip": "#3a2a1a",
}


def _sphere(g, cx, cy, cz, r, soft=0.0):
    z, y, x = np.ogrid[:GRID, :GRID, :GRID]
    d = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    g |= d <= (r + soft) ** 2


def _box(g, x0, x1, y0, y1, z0, z1):
    g[max(0, int(x0)):max(0, int(x1)), max(0, int(y0)):max(0, int(y1)),
      max(0, int(z0)):max(0, int(z1))] = True


def build_parts(cls, rng, scale=1.0, wide=1.0):
    parts = {p: np.zeros((GRID, GRID, GRID), dtype=bool) for p in CLASS_PARTS[cls]}
    c = GRID // 2
    s = lambda v: max(1, int(round(v * scale)))
    sw = lambda v: max(1, int(round(v * scale * wide)))

    if cls == "person":
        _box(parts["leg_l"], c - 6, c - 2, 0, s(11), c - 2, c + 2)
        _box(parts["leg_r"], c + 2, c + 6, 0, s(11), c - 2, c + 2)
        _box(parts["torso"], c - sw(8), c + sw(8), s(11), s(21), c - 4, c + 4)
        _box(parts["arm_l"], c - sw(8) - s(3), c - sw(8), s(11), s(19), c - 2, c + 2)
        _box(parts["arm_r"], c + sw(8), c + sw(8) + s(3), s(11), s(19), c - 2, c + 2)
        _sphere(parts["head"], c, s(25), c, s(5))
    elif cls == "face":
        _sphere(parts["head"], c, c, c, s(12))
        _sphere(parts["eye_l"], c - s(5), c + s(3), c - s(10), s(2), soft=0.3)
        _sphere(parts["eye_r"], c + s(5), c + s(3), c - s(10), s(2), soft=0.3)
        _box(parts["nose"], c - 1, c + 1, c - s(2), c + s(3), c - s(13), c - s(10))
        _box(parts["mouth"], c - s(4), c + s(4), c - s(7), c - s(4), c - s(12), c - s(10))
    elif cls == "sword":
        _box(parts["blade"], c - 1, c + 1, s(9), s(28), c - 1, c + 1)
        _box(parts["guard"], c - s(5), c + s(5), s(7), s(9), c - 1, c + 1)
        _box(parts["handle"], c - 1, c + 1, s(1), s(7), c - 1, c + 1)
    elif cls == "axe":
        _box(parts["handle"], c - 1, c + 1, 0, s(29), c - 1, c + 1)
        _box(parts["blade"], c + 1, c + 1 + s(8), s(20), s(29), c - 1, c + 1)
        _box(parts["blade"], c - s(9), c - 1, s(20), s(29), c - 1, c + 1)
    elif cls == "bow":
        for a in np.linspace(0.15, np.pi - 0.15, 30):
            for p in ("arc",):
                _sphere(parts[p], c + s(11) * np.cos(a), c + s(11) * np.sin(a),
                        c, s(1.5), soft=0.4)
        _box(parts["string"], c - s(11), c + s(11), c - 1, c, c - 1, c)
    elif cls == "gun":
        _box(parts["barrel"], c - s(13), c + s(13), s(14), s(17), c - 2, c + 2)
        _box(parts["handle"], c - s(3), c + s(9), s(12), s(17), c - 3, c + 3)
        _box(parts["grip"], c - s(2), c + s(2), s(5), s(13), c - 2, c + 2)
        _box(parts["guard"], c + s(2), c + s(7), s(9), s(13), c - 1, c + 1)
    return parts


def build_shape_array(cls, rng, scale=1.0, wide=1.0):
    parts = build_parts(cls, rng, scale, wide)
    arr = np.zeros((len(PARTS), GRID, GRID, GRID), dtype=bool)
    for name, g in parts.items():
        arr[PART_INDEX[name]] = g
    return arr, parts


def make_prompt(cls, rng, scale):
    if rng.random() < 0.5:
        base, lang = rng.choice(FR[cls]), "fr"
    else:
        base, lang = rng.choice(EN[cls]), "en"
    if scale < 0.95:
        words = rng.choice(SIZE_WORDS["small_" + lang])
    elif scale > 1.05:
        words = rng.choice(SIZE_WORDS["big_" + lang])
    else:
        words = rng.choice(NEUTRAL)
    return f"{words} {base}".strip()


def sample_prompt_params(cls, rng):
    scale = rng.uniform(0.75, 1.25)
    if rng.random() < 0.4:
        scale = rng.uniform(0.95, 1.05)
    wide = rng.uniform(0.8, 1.2) if cls == "person" else 1.0
    return make_prompt(cls, rng, scale), scale, wide


VOCAB = sorted({w for lst in list(FR.values()) + list(EN.values()) for w in lst}
               | {w for lst in SIZE_WORDS.values() for w in lst} | set(NEUTRAL))
WORD_CLASS = {w: cls for cls in CLASSES for w in FR[cls] + EN[cls]}


def infer_class(prompt):
    for t in prompt.lower().split():
        if t in WORD_CLASS:
            return WORD_CLASS[t]
    return None


def build_batch(batch, rng):
    vox = np.zeros((batch, len(PARTS), GRID, GRID, GRID), dtype=np.float32)
    prompts = []
    class_ids = np.full(batch, -1, dtype=np.int64)
    for i in range(batch):
        cls = CLASSES[rng.integers(0, len(CLASSES))]
        p, scale, wide = sample_prompt_params(cls, rng)
        arr, _ = build_shape_array(cls, rng, scale, wide)
        vox[i] = arr
        prompts.append(p)
        class_ids[i] = CLASSES.index(cls)
    mask = np.zeros((batch, len(VOCAB)), dtype=np.float32)
    for i, p in enumerate(prompts):
        for t in p.split():
            if t in VOCAB:
                mask[i, VOCAB.index(t)] = 1.0
    return prompts, vox, mask, class_ids


def part_pos_weights(n=256, seed=42):
    rng = np.random.default_rng(seed)
    _, vox, _, _ = build_batch(n, rng)
    pw = np.ones(len(PARTS), dtype=np.float32)
    for i in range(len(PARTS)):
        occ = vox[:, i].mean()
        if occ > 1e-5:
            pw[i] = float(np.clip((1.0 - occ) / max(occ, 1e-5) / 8.0, 4.0, 40.0))
    return pw


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    t0 = time.time()
    prompts, vox, mask = build_batch(64, rng)
    print(f"batch of 64 in {time.time() - t0:.2f}s, vox {vox.shape}, vocab {len(VOCAB)}")
    for cls in CLASSES:
        p, s, w = sample_prompt_params(cls, rng)
        _, parts = build_shape_array(cls, rng, s, w)
        counts = {k: int(v.sum()) for k, v in parts.items()}
        print(f" - {cls:8s} '{p}' {counts}")
    print("pos_weights:", dict(zip(PARTS, part_pos_weights().round(1))))
