# text-to-3d — personnages, visages & armes multi-parties (PoC)

Modèle d'IA (VAE conditionnel, PyTorch) entraîné from scratch sur CPU pour générer,
à partir d'un prompt texte FR/EN, des modèles 3D **découpés en parties nommées et
animables** : personnages humains, visages (yeux, nez, bouche séparés) et armes.

- Entrée : prompt texte (ex. `un grand personnage`, `a big sword`, `un visage`)
- Sortie : **GLB avec un nœud nommé par partie** (import direct Blender/Unity,
  chaque partie = objet séparé animable) + OBJ combiné + `.obj` par partie
  (`--split-parts`) + aperçu PNG coloré par partie
- 6 classes : `person`, `face`, `sword`, `axe`, `bow`, `gun`
- 17 parties : tête, torse, bras/jambes G-D, œil G-D, nez, bouche, lame, garde,
  manche, arc, corde, canon, crosse, détente...

> Proof-of-concept voxel stylisé entraîné sur un dataset synthétique (pas de GPU
> ici, donc pas d'« ultra réaliste ») — mais la structure en parties séparées est
> exactement ce qu'il faut pour l'animation et le rigging dans un moteur 3D.
>
> Qualité mesurée (IoU par partie vs formes de référence) : moyenne **0,70** —
> visage : tête 0,86 · yeux 0,74/0,73 · nez 0,75 · bouche 0,66 ; épée : lame 0,84 ;
> arc : corde 0,94 ; pistolet : crosse 0,85. Le modèle sort exactement les bonnes
> parties pour chaque classe (personnage = 6 parties, épée = 3, etc.).

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Mode terminal interactif (recommandé)

```bash
python generate.py
```

Le programme vous guide : il analyse votre requête (classe + taille détectées),
affiche la progression en % à chaque étape (analyse → chargement IA → génération →
maillage partie par partie → export), puis crée un dossier par modèle :

```
modeles/
  01_un_grand_personnage/
    modele.glb        <- à ouvrir dans Blender/Unity (parties séparées, animables)
    modele.obj        <- modèle combiné
    parties/*.obj     <- un fichier par partie (yeux, bouche, bras...)
    apercu.png        <- aperçu coloré par partie
    infos.txt         <- prompt, classe, taille, parties, date
```

Commandes du terminal : `liste` (tous les modèles + mots-clés), `aide`, `quitter`.

### Mode direct (scripts)

```bash
python generate.py "un personnage" -o personnage.glb --preview
python generate.py "un visage" -o visage.glb --split-parts   # yeux.obj, bouche.obj...
python generate.py "une grande épée" -o epee.obj             # + .glb automatique

python train.py --steps 5000            # ré-entraîner (~45 min CPU)
python train.py --steps 3000 --resume   # continuer l'entraînement
python evaluate.py                      # IoU par partie
```

## Tous les modèles qu'il peut créer

| Modèle | Parties générées | Exemple de prompt |
|---|---|---|
| **Personnage** | tête, torse, bras G/D, jambe G/D | `un grand personnage`, `a small character` |
| **Visage** | tête, œil G/D, nez, bouche | `un visage`, `un portrait` |
| **Épée** | lame, garde, manche | `une grande épée`, `a big sword` |
| **Hache** | lame, manche | `une hache`, `une hachette` |
| **Arc** | arc, corde | `un arc`, `a bow` |
| **Pistolet** | canon, corps, crosse, détente | `un pistolet`, `un fusil`, `a gun` |

Modificateur de taille : `petit/petite`, `grand/grande`, `gros/grosse`,
`small`, `tiny`, `big`, `large`, `huge` (FR/EN mélangables).

## Mots-clés reconnus

- **FR** : personnage, personne, humain, guerrier · visage, tête, portrait ·
  épée, sabre, lame · hache · arc · pistolet, fusil, revolver
- **EN** : character, person, human, warrior · face, portrait · sword, blade ·
  axe · bow · gun, pistol, rifle
- **Taille** : petit/grand..., small/big...
- L'aperçu PNG et le GLB colorent chaque partie : peau, vêtements, yeux blancs,
  bouche rouge, métal, bois...

## Structure des parties (GLB / `--split-parts`)

| Classe | Parties |
|---|---|
| personnage | `head` `torso` `arm_l` `arm_r` `leg_l` `leg_r` |
| visage | `head` `eye_l` `eye_r` `nose` `mouth` |
| épée | `blade` `guard` `handle` |
| hache | `blade` `handle` |
| arc | `arc` `string` |
| pistolet | `barrel` `handle` `grip` `guard` |

## Fichiers

| Fichier | Rôle |
|---|---|
| `dataset.py` | Dataset synthétique multi-parties (voxels + prompts) |
| `model.py` | VAE conditionnel texte → 17 canaux de parties 32³ |
| `train.py` | Entraînement (données générées à la volée, sauvegarde `model.pt`) |
| `generate.py` | Inférence : terminal interactif ou prompt direct → GLB multi-parties + OBJ + PNG |
| `evaluate.py` | IoU par partie |
| `outputs/` | Exemples générés |
