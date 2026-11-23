"""Light intensity, light unit and camera exposure tests, with analytic expected values.

Unlike the other suites these tests are measured, not only looked at: most panels show a grey
card, the script reads the centre of the card back, converts it to linear and prints it next to
the value the photometry predicts. A panel is "ok" when both agree within the output precision
(8-bit sRGB, about 3%).

Usage:
    python examples/light_exposure_tests/render_light_exposure_tests.py            # all tests
    python examples/light_exposure_tests/render_light_exposure_tests.py 01 10      # tests whose name contains "01" or "10"
    python examples/light_exposure_tests/render_light_exposure_tests.py exposure

Outputs, in out/:
    <test>_<n>_<mode>.png   the panels of the test side by side, each with its measured / expected value
    <test>.txt              the same numbers as a table
    panels/, profiles/      the single panels and the camera profile generated for each of them

How a test is written: a test function returns a list of scenes, a scene is a dict with its lights,
its environment and a list of panels. Every panel is a "station" 200 m away from the previous one,
with its own camera, its own camera profile (exposure) and its own local lights, so one scene can
compare several lights or several exposures. A scene is rendered in its own Python process.

How the expected values are computed:
    exposure  = 1 / (1.2 * 2^EV100),  EV100 = log2(N^2 / t * 100 / S) - compensation   (camera_utils.hlsl)
    card      = E * brdf * exposure,  E the illuminance on a plane facing the light (lux),
                brdf the Nyx diffuse + rough specular (bsdf.hlsl, F0 = 0.035), not a pure Lambert
    emissive  = L * exposure,         L the emitted luminance (cd/m2)

What the tests assume about units (the physically based reading of ELightUnit):
    directional light  intensity in lux
    point / spot light intensity in candela; a lumen value is spread over the sphere: I = lm / (4 pi)
    emissive, env map  luminance in cd/m2 (nit)
"""

import json
import math
import os
import subprocess
import sys

HERE        = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(HERE, "out")
PANEL_DIR   = os.path.join(OUT_DIR, "panels")
PROFILE_DIR = os.path.join(OUT_DIR, "profiles")
MESH_DIR    = os.path.join(OUT_DIR, "meshes")

MODES = ("Forward", "FastPathTracer", "RefPathTracer")

# Every panel looks down at 45 degrees on the centre of its station.
PANEL_RES       = (480, 360)
PANEL_FOV       = 30.0
CAM_OFFSET      = (0.0, -1.6, 1.6)
STATION_SPACING = 200.0

# Centre of the card and a corner of the image (background), as fractions of the image size.
CARD_UV = (0.5, 0.5)
SKY_UV  = (0.08, 0.1)

# Values of the Nyx shaders the expected values depend on.
SATURATION_SPEED = 78.0     # camera_utils.hlsl, SATURATION_SPEED_CONSTANT
LENS_ATTENUATION = 0.65     # camera_utils.hlsl, ATTENUATION
DIELECTRIC_F0    = 0.035    # bsdf.hlsl, DEFAULT_SPECULAR_VALUE
MIN_ISO, MAX_ISO = 50.0, 51200.0  # camera_profile_asset.h defaults

# Relative error accepted on top of the 8-bit quantisation of the output.
TOLERANCE = 0.03

# 1x1 card lying on the ground (Genesis is Z-up), facing up.
CARD_OBJ = """\
v -0.5 -0.5 0
v  0.5 -0.5 0
v  0.5  0.5 0
v -0.5  0.5 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
"""


# ---------------------------------------------------------------------------
# Photometry: the numbers the renderer is expected to produce
# ---------------------------------------------------------------------------

def exposure(f_stops, shutter, iso, compensation=0.0, tone="none"):
    """Exposure settings of a panel: aperture (f-number), shutter speed (s), ISO, compensation (stops)."""
    return {"f_stops": f_stops, "shutter": shutter, "iso": iso, "compensation": compensation, "tone": tone}


SUNNY_16 = exposure(16.0, 1.0 / 100.0, 100.0)   # EV100 14.6, a sunny day
INDOOR   = exposure(2.8, 1.0 / 60.0, 400.0)     # EV100 6.9, a lit room


def ev100(exp):
    """Exposure value at ISO 100 of the body, the ISO clamped to the range of the sensor."""
    iso = min(max(exp["iso"], MIN_ISO), MAX_ISO)
    return math.log2(exp["f_stops"] ** 2 / exp["shutter"] * 100.0 / iso)


def exposure_scale(exp):
    """Factor between the scene luminance (cd/m2) and the linear pixel value."""
    stops = ev100(exp) - exp["compensation"]
    return 1.0 / (SATURATION_SPEED / (100.0 * LENS_ATTENUATION) * 2.0 ** stops)


def normalize(v):
    length = math.sqrt(sum(c * c for c in v))
    return tuple(c / length for c in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


VIEW = normalize(CAM_OFFSET)
UP   = (0.0, 0.0, 1.0)


def brdf_cos(albedo, light_dir, view_dir=VIEW, normal=UP, roughness=1.0):
    """Nyx BSDF of a dielectric times N.L (eval_bsdf in bsdf.hlsl): radiance = E * brdf_cos."""
    n_l = dot(normal, light_dir)
    if n_l <= 0.0:
        return 0.0
    half = normalize(tuple(l + v for l, v in zip(light_dir, view_dir)))
    n_v = max(dot(normal, view_dir), 0.0)
    n_h = max(dot(normal, half), 0.0)
    l_h = max(dot(light_dir, half), 0.0)

    # GGX distribution and height-correlated Smith visibility
    a2 = (roughness * roughness) ** 2
    s = (n_h * a2 - n_h) * n_h + 1.0
    ggx_d = a2 / (s * s) / math.pi
    vis = 0.5 / (n_l * math.sqrt(a2 + (1.0 - a2) * n_v * n_v) + n_v * math.sqrt(a2 + (1.0 - a2) * n_l * n_l))

    # Schlick fresnel, F90 is 1 for the default dielectric
    x5 = (1.0 - l_h) ** 5
    fresnel = DIELECTRIC_F0 * (1.0 - x5) + x5

    return ((1.0 - fresnel) * albedo / math.pi + fresnel * ggx_d * vis) * n_l


def card_pixel(albedo, exp, sources):
    """Linear pixel value of a card lit by `sources`, a list of (illuminance in lux, direction to the light)."""
    radiance = sum(e * brdf_cos(albedo, normalize(direction)) for e, direction in sources)
    return radiance * exposure_scale(exp)


def above(candela, height, light_range=1000.0):
    """Source of a point or spot light straight above the card: inverse square and the Nyx range window."""
    window = min(max(1.0 - height / light_range, 0.0), 1.0)
    return (candela * window / (height * height), UP)


def env_card_pixel(albedo, luminance, exp, steps=64):
    """Linear pixel value of a card under a uniform environment of the given luminance."""
    total = 0.0
    for i in range(steps):
        theta = (i + 0.5) / steps * math.pi / 2.0
        for j in range(2 * steps):
            phi = (j + 0.5) / (2 * steps) * 2.0 * math.pi
            direction = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
            total += brdf_cos(albedo, direction) * math.sin(theta)
    solid_angle_step = (math.pi / 2.0 / steps) * (2.0 * math.pi / (2 * steps))
    return luminance * total * solid_angle_step * exposure_scale(exp)


def srgb_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c):
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * c ** (1.0 / 2.4) - 0.055


# ---------------------------------------------------------------------------
# Scene description helpers. Positions are relative to the station of the panel.
# ---------------------------------------------------------------------------

def card(albedo):
    """Rough grey card of the given albedo, lying on the ground."""
    return {"kind": "card", "albedo": albedo}


def emissive_ball(luminance):
    """Black sphere emitting `luminance` on the three channels, centred on the station."""
    return {"kind": "emissive_ball", "luminance": luminance}


def emissive_card(luminance):
    """Black card (a mesh) emitting `luminance` on the three channels."""
    return {"kind": "emissive", "luminance": luminance}


def floor(albedo, size=12.0):
    return {"kind": "floor", "albedo": albedo, "size": size}


def ball(color, x, roughness=0.5, radius=0.3):
    return {"kind": "ball", "color": color, "x": x, "roughness": roughness, "radius": radius}


def sun(lux, direction=(0.0, 0.0, -1.0)):
    return {"type": "directional", "dir": direction, "color": (1.0, 1.0, 1.0), "intensity": lux}


def point(intensity, height, light_range=1000.0, unit=None):
    light = {"type": "point", "pos": (0.0, 0.0, height), "color": (1.0, 1.0, 1.0),
             "intensity": intensity, "range": light_range}
    if unit is not None:
        light["unit"] = unit
    return light


def spot(intensity, height, light_range=1000.0, unit=None):
    light = {"type": "spot", "pos": (0.0, 0.0, height), "dir": (0.0, 0.0, -1.0), "color": (1.0, 1.0, 1.0),
             "intensity": intensity, "range": light_range, "inner_angle": 15.0, "outer_angle": 30.0}
    if unit is not None:
        light["unit"] = unit
    return light


def panel(label, exp, objects, lights=(), expected=None, sky=None, camera=None):
    """One station. `expected` is the linear value at the centre of the card, `sky` the one of the
    background; None means the patch is not measured. `camera` overrides (offset, lookat offset)."""
    patches = []
    if expected is not None:
        patches.append({"name": "card", "uv": CARD_UV, "expected": expected})
    if sky is not None:
        patches.append({"name": "sky", "uv": SKY_UV, "expected": sky})
    return {"label": label, "exposure": exp, "objects": list(objects), "lights": list(lights),
            "patches": patches, "camera": camera}


def scene(panels, lights=(), env=((0.0, 0.0, 0.0), 1.0)):
    """A scene: its panels, the lights shared by all of them and the (tint, multiplier) of a uniform sky."""
    return {"panels": list(panels), "lights": list(lights), "env": env}


#
# Test index (search for "# 10" etc. to jump to a test). 0x exposure, 1x analytic lights,
# 2x emissive surfaces and environment, 3x real-world values (looked at, not measured).
#
#   01   Sunny 16: 100 000 lux on 18% / 50% / 90% cards
#   02   Exposure reciprocity: same EV from five aperture / shutter / ISO triples
#   03   Exposure stops: shutter -2 .. +2 stops
#   04   Exposure compensation -2 .. +2
#   05   ISO ladder and clamp to the sensor range
#   10   Point light inverse square, with a huge and a short range
#   11   Light units: lumen vs candela, point and spot
#   12   Directional lux vs point and spot giving the same illuminance
#   13   One light vs four coincident lights of a quarter each
#   20   Emissive luminance
#   21   Emissive HDR range (10 000 .. 200 000 cd/m2)
#   22   Uniform white environment
#   30   Real-world values: sun + sky, and a 800 lm bulb
#

# ================================================================================================
# 01  | Sunny 16: 100 000 lux on 18% / 50% / 90% cards
# ================================================================================================
def sunny16_grey_cards():
    """Absolute calibration of lux and exposure together. Direct sun is about 100 000 lux and the
    "sunny 16" rule exposes it at f/16, 1/100 s, ISO 100: an 18% card must land on mid grey
    (0.18 linear, sRGB 118), the 90% card just below white."""
    lux = 100000.0
    panels = [panel("albedo %.2f" % a, SUNNY_16, [card(a)], expected=card_pixel(a, SUNNY_16, [(lux, UP)]))
              for a in (0.18, 0.5, 0.9)]
    return [scene(panels, lights=[sun(lux)])]


# ================================================================================================
# 02  | Exposure reciprocity: same EV from five aperture / shutter / ISO triples
# ================================================================================================
def exposure_reciprocity():
    """18% card under 100 000 lux. The five bodies trade aperture, shutter and ISO for the same
    EV100, so the five panels must be identical."""
    lux = 100000.0
    bodies = [("f/16 1/100 ISO100", exposure(16.0, 1.0 / 100.0, 100.0)),
              ("f/8 1/400 ISO100",  exposure(8.0, 1.0 / 400.0, 100.0)),
              ("f/4 1/1600 ISO100", exposure(4.0, 1.0 / 1600.0, 100.0)),
              ("f/16 1/200 ISO200", exposure(16.0, 1.0 / 200.0, 200.0)),
              ("f/16 1/50 ISO50",   exposure(16.0, 1.0 / 50.0, 50.0))]
    panels = [panel(label, exp, [card(0.18)], expected=card_pixel(0.18, exp, [(lux, UP)])) for label, exp in bodies]
    return [scene(panels, lights=[sun(lux)])]


# ================================================================================================
# 03  | Exposure stops: shutter -2 .. +2 stops
# ================================================================================================
def exposure_stops_shutter():
    """Same card, shutter 1/400 .. 1/25 at f/16 ISO 100: each panel must be twice as bright
    (linear) as the one on its left."""
    lux = 100000.0
    panels = []
    for stops, denominator in ((-2, 400.0), (-1, 200.0), (0, 100.0), (1, 50.0), (2, 25.0)):
        exp = exposure(16.0, 1.0 / denominator, 100.0)
        panels.append(panel("%+d stop, 1/%d s" % (stops, denominator), exp, [card(0.18)],
                            expected=card_pixel(0.18, exp, [(lux, UP)])))
    return [scene(panels, lights=[sun(lux)])]


# ================================================================================================
# 04  | Exposure compensation -2 .. +2
# ================================================================================================
def exposure_compensation():
    """Same card, f/16 1/100 ISO 100 with a compensation of -2 .. +2 stops: positive brightens,
    and the five panels must match the five of test 03."""
    lux = 100000.0
    panels = []
    for stops in (-2.0, -1.0, 0.0, 1.0, 2.0):
        exp = exposure(16.0, 1.0 / 100.0, 100.0, compensation=stops)
        panels.append(panel("compensation %+d" % stops, exp, [card(0.18)],
                            expected=card_pixel(0.18, exp, [(lux, UP)])))
    return [scene(panels, lights=[sun(lux)])]


# ================================================================================================
# 05  | ISO ladder and clamp to the sensor range
# ================================================================================================
def iso_ladder_and_clamp():
    """Same card, f/16 1/100, ISO 25 / 50 / 100 / 200 / 400. The sensor range starts at ISO 50, so
    ISO 25 is clamped and must look like ISO 50; the others double each time."""
    lux = 100000.0
    panels = []
    for iso in (25.0, 50.0, 100.0, 200.0, 400.0):
        exp = exposure(16.0, 1.0 / 100.0, iso)
        panels.append(panel("ISO %d" % iso, exp, [card(0.18)], expected=card_pixel(0.18, exp, [(lux, UP)])))
    return [scene(panels, lights=[sun(lux)])]


# ================================================================================================
# 10  | Point light inverse square, with a huge and a short range
# ================================================================================================
def point_inverse_square():
    """A 500 cd point light 1 / 2 / 4 m above a 50% card. Panels 1-3, range 1000: the illuminance
    is 500 / 125 / 31 lux, ratio 16 : 4 : 1. Panels 4-6, range 10: Nyx multiplies the inverse
    square by a linear window (1 - d / range), so they are 10% / 20% / 40% darker. The expected
    values include that window."""
    candela = 500.0
    panels = []
    for light_range in (1000.0, 10.0):
        for height in (1.0, 2.0, 4.0):
            panels.append(panel("%d m, range %d" % (height, light_range), INDOOR, [card(0.5)],
                                lights=[point(candela, height, light_range)],
                                expected=card_pixel(0.5, INDOOR, [above(candela, height, light_range)])))
    return [scene(panels)]


# ================================================================================================
# 11  | Light units: lumen vs candela, point and spot
# ================================================================================================
def units_lumen_vs_candela():
    """The same light written in two units, 1.5 m above a 50% card: 1000 lm, and 1000 / (4 pi) =
    79.6 cd. All four panels must be identical. The plugin has no "unit" key, this script adds one
    (see patch_light_units). EXPECTED TO FAIL while Nyx ignores LightAsset.unit: the lumen panels
    are then read as 1000 cd, 12.6 times too bright.
    The spot follows the "a spot is a masked point light" convention (I = lm / 4 pi), the other
    common one spreads the lumens in the cone only."""
    lumen = 1000.0
    candela = lumen / (4.0 * math.pi)
    height = 1.5
    expected = card_pixel(0.5, INDOOR, [above(candela, height)])
    panels = [panel("point 1000 lm",  INDOOR, [card(0.5)], [point(lumen, height, unit="Lumen")], expected),
              panel("point 79.6 cd",  INDOOR, [card(0.5)], [point(candela, height, unit="Candela")], expected),
              panel("spot 1000 lm",   INDOOR, [card(0.5)], [spot(lumen, height, unit="Lumen")], expected),
              panel("spot 79.6 cd",   INDOOR, [card(0.5)], [spot(candela, height, unit="Candela")], expected)]
    return [scene(panels)]


# ================================================================================================
# 12  | Directional lux vs point and spot giving the same illuminance
# ================================================================================================
def lux_match_directional_point_spot():
    """Three lights that put 250 lux on the centre of a 50% card: a 250 lux directional light, and
    a point and a spot light of 250 * 2^2 = 1000 cd, 2 m above. The centres must match (the point
    and spot cards get darker towards their edges, the directional one is flat)."""
    lux = 250.0
    height = 2.0
    candela = lux * height * height
    directional = panel("directional 250 lux", INDOOR, [card(0.5)], expected=card_pixel(0.5, INDOOR, [(lux, UP)]))
    local = card_pixel(0.5, INDOOR, [above(candela, height)])
    return [scene([directional], lights=[sun(lux)]),
            scene([panel("point 1000 cd, 2 m", INDOOR, [card(0.5)], [point(candela, height)], local),
                   panel("spot 1000 cd, 2 m",  INDOOR, [card(0.5)], [spot(candela, height)], local)])]


# ================================================================================================
# 13  | One light vs four coincident lights of a quarter each
# ================================================================================================
def one_light_vs_four_quarters():
    """500 cd 1.5 m above a 50% card, as one light and as four lights of 125 cd at the same place.
    Must be identical: the path tracers pick one light per sample and scale by the light count."""
    height = 1.5
    expected = card_pixel(0.5, INDOOR, [above(500.0, height)])
    return [scene([panel("1 x 500 cd", INDOOR, [card(0.5)], [point(500.0, height)], expected),
                   panel("4 x 125 cd", INDOOR, [card(0.5)], [point(125.0, height) for _ in range(4)], expected)])]


# ================================================================================================
# 20  | Emissive luminance
# ================================================================================================
def emissive_luminance():
    """Emissive spheres of 25 / 50 / 100, no light. If the emission is a luminance in cd/m2 the
    pixel is L * exposure, whatever the view angle: flat discs of 0.18 / 0.35 / 0.71 at the indoor
    exposure. Last panel: the same emissive surface of 50 on a mesh (the card), must match the
    second sphere."""
    panels = [panel("sphere, emissive %d" % lum, INDOOR, [emissive_ball(lum)], expected=lum * exposure_scale(INDOOR))
              for lum in (25.0, 50.0, 100.0)]
    panels.append(panel("mesh card, emissive 50", INDOOR, [emissive_card(50.0)], expected=50.0 * exposure_scale(INDOOR)))
    return [scene(panels)]


# ================================================================================================
# 21  | Emissive HDR range (10 000 .. 200 000 cd/m2)
# ================================================================================================
def emissive_hdr_range():
    """Emissive spheres of 10 000 .. 200 000 cd/m2 at f/22 1/400 ISO 100 (EV100 17.6). The exposure
    is applied after the scene is rendered to an HDR target: a sphere that comes out darker than
    expected was clipped by that target (an 11-bit float channel tops at about 65 000)."""
    exp = exposure(22.0, 1.0 / 400.0, 100.0)
    panels = [panel("emissive %d" % lum, exp, [emissive_ball(lum)], expected=lum * exposure_scale(exp))
              for lum in (10000.0, 50000.0, 100000.0, 200000.0)]
    return [scene(panels)]


# ================================================================================================
# 22  | Uniform white environment
# ================================================================================================
def env_uniform_white():
    """A uniform white sky of 70 cd/m2 (tint 1, multiplier 70, no texture), no light. The
    background must read 70 * exposure = 0.5, and each card the sky luminance times its
    directional albedo (a white furnace: slightly below albedo x sky)."""
    luminance = 70.0
    sky = luminance * exposure_scale(INDOOR)
    panels = [panel("albedo %.2f" % a, INDOOR, [card(a)], expected=env_card_pixel(a, luminance, INDOOR), sky=sky)
              for a in (0.18, 0.5, 0.8)]
    return [scene(panels, env=((1.0, 1.0, 1.0), luminance))]


# ================================================================================================
# 30  | Real-world values: sun + sky, and a 800 lm bulb
# ================================================================================================
def real_world_sun_and_bulb():
    """Not measured, to look at. Grey / white / red balls on a 30% floor, ACES tone mapper.
    Left: 100 000 lux sun and a 5000 cd/m2 blue sky at f/16 1/100 ISO 100, should look like a sunny
    day, not burnt and not dark. Right: a 800 lm bulb (63.7 cd) 1.5 m above the floor at f/2.8
    1/60 ISO 800, should look like a room lit by one bulb."""
    objects = [floor(0.3), ball((0.18, 0.18, 0.18), -0.8), ball((0.8, 0.8, 0.8), 0.0), ball((0.7, 0.05, 0.05), 0.8)]
    camera = ((0.0, -4.0, 1.6), (0.0, 0.0, 0.3))
    outdoor = exposure(16.0, 1.0 / 100.0, 100.0, tone="aces_1_3")
    indoor = exposure(2.8, 1.0 / 60.0, 800.0, tone="aces_1_3")
    bulb = point(800.0 / (4.0 * math.pi), 1.5, light_range=20.0)
    return [scene([panel("sun 100 000 lux + sky 5000", outdoor, objects, camera=camera)],
                  lights=[sun(100000.0, (0.4, 0.5, -0.76))], env=((0.55, 0.7, 1.0), 5000.0)),
            scene([panel("bulb 800 lm at 1.5 m", indoor, objects, lights=[bulb], camera=camera)])]


TESTS = [
    # exposure
    ("01_sunny16_grey_cards",               sunny16_grey_cards),
    ("02_exposure_reciprocity",             exposure_reciprocity),
    ("03_exposure_stops_shutter",           exposure_stops_shutter),
    ("04_exposure_compensation",            exposure_compensation),
    ("05_iso_ladder_and_clamp",             iso_ladder_and_clamp),
    # analytic lights
    ("10_point_inverse_square",             point_inverse_square),
    ("11_units_lumen_vs_candela",           units_lumen_vs_candela),
    ("12_lux_match_directional_point_spot", lux_match_directional_point_spot),
    ("13_one_light_vs_four_quarters",       one_light_vs_four_quarters),
    # emissive surfaces and environment
    ("20_emissive_luminance",               emissive_luminance),
    ("21_emissive_hdr_range",               emissive_hdr_range),
    ("22_env_uniform_white",                env_uniform_white),
    # real-world values
    ("30_real_world_sun_and_bulb",          real_world_sun_and_bulb),
]


# ---------------------------------------------------------------------------
# Worker: renders one scene of one test in this process
# ---------------------------------------------------------------------------

def panel_png(name, scene_idx, panel_idx, mode):
    return os.path.join(PANEL_DIR, "%s_s%d_p%d_%s.png" % (name, scene_idx, panel_idx, mode))


def scene_json(name, scene_idx):
    return os.path.join(PANEL_DIR, "%s_s%d.json" % (name, scene_idx))


def patch_light_units(nps):
    """Let a light dict carry a "unit" key (a name of nps.ELightUnit). The plugin sets the unit
    from the light type and has no option for it, so the conversion is wrapped here."""
    from gs_nyx_plugin.nyx_camera_sensor import NyxCameraSensor

    convert = NyxCameraSensor._convert_light_dict_to_asset

    def convert_with_unit(self, light_dict):
        light = convert(self, light_dict)
        if "unit" in light_dict:
            light.unit = getattr(nps.ELightUnit, light_dict["unit"])
        return light

    NyxCameraSensor._convert_light_dict_to_asset = convert_with_unit


def write_profile(nps, path, exp):
    """Camera profile of a panel: its exposure, the panel fov, and nothing else (no vignette, grain or DoF)."""
    profile = nps.CameraProfileAsset()
    profile.set_fov_y(math.radians(PANEL_FOV))
    profile.lens.aperture.apertureFStops = exp["f_stops"]
    profile.sensor.exposure.shutterSpeed = exp["shutter"]
    profile.sensor.exposure.iso = exp["iso"]
    profile.sensor.exposure.exposureCompensation = exp["compensation"]
    tone_mappers = {"none": "Off", "reinhard": "Reinhard", "neutral": "Neutral", "aces_1_3": "ACES_1_3"}
    profile.colorManagement.toneMapper = getattr(nps.EToneMapper, tone_mappers[exp["tone"]])
    nps.export_camera_profile_file(path, profile)


def add_object(gs, gs_scene, obj, x):
    """Add one object of a panel at the station `x`."""
    card_mesh = os.path.join(MESH_DIR, "card.obj")
    kind = obj["kind"]
    if kind == "card":
        a = obj["albedo"]
        morph = gs.morphs.Mesh(file=card_mesh, pos=(x, 0.0, 0.0), fixed=True, collision=False)
        surface = gs.surfaces.Default(color=(a, a, a), roughness=1.0, metallic=0.0)
    elif kind == "emissive":
        lum = obj["luminance"]
        morph = gs.morphs.Mesh(file=card_mesh, pos=(x, 0.0, 0.0), fixed=True, collision=False)
        surface = gs.surfaces.Default(color=(0.0, 0.0, 0.0), emissive=(lum, lum, lum))
    elif kind == "emissive_ball":
        lum = obj["luminance"]
        morph = gs.morphs.Sphere(pos=(x, 0.0, 0.0), radius=0.4, fixed=True, collision=False)
        surface = gs.surfaces.Default(color=(0.0, 0.0, 0.0), emissive=(lum, lum, lum))
    elif kind == "floor":
        a = obj["albedo"]
        morph = gs.morphs.Mesh(file=card_mesh, pos=(x, 0.0, 0.0), scale=obj["size"], fixed=True, collision=False)
        surface = gs.surfaces.Default(color=(a, a, a), roughness=1.0, metallic=0.0)
    else:
        radius = obj["radius"]
        morph = gs.morphs.Sphere(pos=(x + obj["x"], 0.0, radius), radius=radius, fixed=True, collision=False)
        surface = gs.surfaces.Default(color=obj["color"], roughness=obj["roughness"], metallic=0.0)
    gs_scene.add_entity(morph=morph, surface=surface)


def measure(image, uv):
    """Mean linear value of a small patch of an 8-bit sRGB image, centred on `uv`."""
    height, width = image.shape[0], image.shape[1]
    half = max(2, int(0.03 * height))
    cx, cy = int(uv[0] * width), int(uv[1] * height)
    patch = image[cy - half:cy + half, cx - half:cx + half, :3]
    total = 0.0
    for value in patch.reshape(-1):
        total += srgb_to_linear(float(value) / 255.0)
    return total / patch.size


def render(name, scene_idx):
    import genesis as gs
    import gs_nyx.nyx_py_renderer as npr
    import gs_nyx.nyx_py_sdk as nps
    from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions
    from PIL import Image

    spec = dict(TESTS)[name]()[scene_idx]

    gs.init()
    patch_light_units(nps)
    gs_scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)

    # Objects and lights of every station
    lights = list(spec["lights"])
    for i, p in enumerate(spec["panels"]):
        x = i * STATION_SPACING
        for obj in p["objects"]:
            add_object(gs, gs_scene, obj, x)
        for light in p["lights"]:
            placed = dict(light)
            placed["pos"] = (light["pos"][0] + x, light["pos"][1], light["pos"][2])
            lights.append(placed)

    # Uniform sky: an environment map with no texture is a solid colour, tint x multiplier
    tint, multiplier = spec["env"]
    env_map = nps.EnvironmentMapAsset()
    env_map.tint = nps.float3(*tint)
    env_map.multiplier = multiplier

    # One camera per station, each with its own exposure. The scene lights go on the first one.
    cams = []
    for i, p in enumerate(spec["panels"]):
        x = i * STATION_SPACING
        offset, lookat = CAM_OFFSET, (0.0, 0.0, 0.0)
        if p["camera"] is not None:
            offset, lookat = p["camera"]
        profile = os.path.join(PROFILE_DIR, "%s_s%d_p%d.json" % (name, scene_idx, i)).replace("\\", "/")
        write_profile(nps, profile, p["exposure"])
        options = {"res": PANEL_RES, "pos": (x + offset[0], offset[1], offset[2]),
                   "lookat": (x + lookat[0], lookat[1], lookat[2]), "spp": 64, "denoise": False,
                   "render_mode": getattr(npr.ERenderMode, MODES[0]), "camera_profile": profile}
        if i == 0:
            options["lights"] = lights
            options["env_maps"] = (env_map,)
        cams.append(gs_scene.add_sensor(NyxCameraOptions(**options)))
    gs_scene.build(n_envs=1)

    # Render every mode, save the panels and measure their patches
    results = []
    for m, mode in enumerate(MODES):
        if m > 0:
            cams[0]._shared_metadata.renderer._renderer.set_render_mode(getattr(npr.ERenderMode, mode))
        gs_scene.step()  # the cameras render during step
        for i, p in enumerate(spec["panels"]):
            image = cams[i].read().rgb[0].cpu().numpy()
            Image.fromarray(image).save(panel_png(name, scene_idx, i, mode))
            measured = [measure(image, patch["uv"]) for patch in p["patches"]]
            results.append({"mode": mode, "panel": i, "measured": measured})

    with open(scene_json(name, scene_idx), "w") as f:
        json.dump(results, f)


# ---------------------------------------------------------------------------
# Report: stitches the panels of a test and compares measured to expected
# ---------------------------------------------------------------------------

def verdict(measured, expected):
    """ok / FAIL of a patch, within TOLERANCE plus one 8-bit sRGB step. Returns (text, ratio)."""
    if expected >= 1.0:
        if measured >= 0.98:
            return "ok (saturated)", None
        return "FAIL (should saturate)", None
    step = srgb_to_linear(min(linear_to_srgb(expected) + 1.0 / 255.0, 1.0)) - expected
    ratio = measured / expected
    if abs(measured - expected) <= TOLERANCE * expected + step:
        return "ok", ratio
    return "FAIL", ratio


def report(name, test_idx):
    """Write <test>_<n>_<mode>.png and <test>.txt from the panels the workers left in out/panels."""
    from PIL import Image, ImageDraw

    scenes = dict(TESTS)[name]()
    lines = [name]
    for m, mode in enumerate(MODES):
        lines.append("  %s" % mode)
        tiles = []
        for s, spec in enumerate(scenes):
            if not os.path.exists(scene_json(name, s)):
                lines.append("    scene %d was not rendered" % s)
                continue
            with open(scene_json(name, s)) as f:
                results = [r for r in json.load(f) if r["mode"] == mode]
            for r in results:
                p = spec["panels"][r["panel"]]
                captions = [p["label"]]
                for patch, measured in zip(p["patches"], r["measured"]):
                    text, ratio = verdict(measured, patch["expected"])
                    line = "%-4s measured %.4f  expected %.4f" % (patch["name"], measured, patch["expected"])
                    if ratio is not None:
                        line += "  x%.2f" % ratio
                    captions.append("%s  %s" % (line, text))
                    lines.append("    %-26s %s  %s" % (p["label"], line, text))

                # Panel with its captions on a strip below
                image = Image.open(panel_png(name, s, r["panel"], mode)).convert("RGB")
                tile = Image.new("RGB", (image.width, image.height + 46), (24, 24, 24))
                tile.paste(image, (0, 0))
                draw = ImageDraw.Draw(tile)
                for k, caption in enumerate(captions):
                    draw.text((6, image.height + 3 + 14 * k), caption, fill=(230, 230, 230))
                tiles.append(tile)
        if not tiles:
            continue

        # Panels side by side
        sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height), (0, 0, 0))
        x = 0
        for tile in tiles:
            sheet.paste(tile, (x, 0))
            x += tile.width
        sheet.save(os.path.join(OUT_DIR, "%s_%d_%s.png" % (name, m + 1, mode)))

    text = "\n".join(lines)
    with open(os.path.join(OUT_DIR, name + ".txt"), "w") as f:
        f.write(text + "\n")
    print(text)


def main():
    tests = dict(TESTS)
    if len(sys.argv) > 3 and sys.argv[1] == "--worker":  # internal: render one scene in this process
        render(sys.argv[2], int(sys.argv[3]))
        return
    filters = sys.argv[1:]
    names = [n for n, _ in TESTS if not filters or any(p in n for p in filters)]
    if not names:
        sys.exit("No test matches %s. Available:\n  %s" % (filters, "\n  ".join(n for n, _ in TESTS)))

    for folder in (PANEL_DIR, PROFILE_DIR, MESH_DIR):
        os.makedirs(folder, exist_ok=True)
    with open(os.path.join(MESH_DIR, "card.obj"), "w") as f:
        f.write(CARD_OBJ)

    for n in names:
        print("==>", n)
        for s in range(len(tests[n]())):
            if os.path.exists(scene_json(n, s)):
                os.remove(scene_json(n, s))
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", n, str(s)]).returncode != 0:
                print("    FAILED: %s, scene %d" % (n, s))
        report(n, [t for t, _ in TESTS].index(n))


if __name__ == "__main__":
    main()
