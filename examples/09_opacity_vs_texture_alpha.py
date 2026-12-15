"""
Opacity vs texture alpha: does `opacity=0.7` replace the alpha channel of the diffuse texture?

Three orange boards in front of the plain gray background, seen from the top:
  left   : diffuse texture with a noisy alpha channel
  middle : the same texture, plus opacity=0.7
  right  : plain orange, opacity=0.7

If the opacity replaces the texture alpha, the middle board looks like the right one.
If the texture alpha survives, the middle board stays noisy.

Usage:
    uv run python examples/09_opacity_vs_texture_alpha.py
"""

import os

import numpy as np
from PIL import Image

import genesis as gs
import gs_nyx.nyx_py_renderer as npr
from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions


HERE        = os.path.dirname(__file__)
OUT_DIR     = os.path.join(HERE, "out")
NOISE_PATH  = os.path.join(OUT_DIR, "09_noisy_alpha.png")
OUTPUT_PATH = os.path.join(OUT_DIR, "09_opacity_vs_texture_alpha.png")

ORANGE     = (230, 140, 40)
OPACITY    = 0.7
BOARD_SIZE = 0.8
RES        = (1536, 512)
CAM_HEIGHT = 4.5
CAM_FOV    = 20.0


def write_noisy_alpha_texture(path):
    """Orange RGBA image whose alpha is random per 16 px block, from see-through to solid."""
    rng    = np.random.default_rng(seed=0)
    blocks = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    alpha  = np.kron(blocks, np.ones((16, 16), dtype=np.uint8))
    rgba   = np.zeros((256, 256, 4), dtype=np.uint8)
    rgba[..., :3] = ORANGE
    rgba[..., 3]  = alpha
    Image.fromarray(rgba).save(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    write_noisy_alpha_texture(NOISE_PATH)

    gs.init()

    scene = gs.Scene(show_viewer=False)

    orange   = tuple(c / 255.0 for c in ORANGE)
    surfaces = (
        gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=NOISE_PATH)),
        gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=NOISE_PATH), opacity=OPACITY),
        gs.surfaces.Rough(color=orange, opacity=OPACITY),
    )
    names = ("texture alpha", f"texture alpha + opacity={OPACITY}", f"opacity={OPACITY}")

    for i, surface in enumerate(surfaces):
        print(f"[{names[i]}] Genesis opacity_texture: {type(surface.opacity_texture).__name__}")
        scene.add_entity(
            morph=gs.morphs.Plane(
                pos=(i - 1.0, 0.0, 0.0),
                plane_size=(BOARD_SIZE, BOARD_SIZE),
                tile_size=(BOARD_SIZE, BOARD_SIZE),
                fixed=True,
            ),
            surface=surface,
        )

    # Top-down camera framing the three boards
    cam = scene.add_sensor(NyxCameraOptions(
        res         = RES,
        pos         = (0.0, 0.0, CAM_HEIGHT),
        lookat      = (0.0, 0.0, 0.0),
        up          = (0.0, 1.0, 0.0),
        fov         = CAM_FOV,
        render_mode = npr.ERenderMode.Forward,
        lights      = [{"type": "directional", "dir": (0.0, 0.0, -1.0), "intensity": 3.0}],
    ))

    scene.build(n_envs=1)
    scene.step()

    rgb = cam.read().rgb[0].cpu().numpy()
    Image.fromarray(rgb).save(OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH}")

    # A noisy board has a large spread of colors, a uniform one almost none
    width, height = RES
    pixels_per_meter = height / (2.0 * CAM_HEIGHT * np.tan(np.radians(CAM_FOV / 2.0)))
    for i, name in enumerate(names):
        center_x = width // 2 + int((i - 1.0) * pixels_per_meter)
        patch    = rgb[height // 2 - 100 : height // 2 + 100, center_x - 100 : center_x + 100].reshape(-1, 3)
        print(f"[{name}] mean color {patch.mean(axis=0).round().tolist()}, spread {patch.std(axis=0).max():.1f}")


if __name__ == "__main__":
    main()
