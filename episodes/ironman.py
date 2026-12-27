"""GANESHSPACE: hard-surface Mark III Iron Man helmet built from faceted plates."""
import numpy as np

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi


def skull_z(x, y):
    """Hard-surface front-to-back curvature matching Photo 1 & Photo 3."""
    # Flat-sided shield face gently curving back along X and wrapping crown/chin along Y
    nx = np.abs(x) / 0.72
    ny = (y + 0.05) / 0.92
    # Slightly boxy flat front face (exponent 2.4 avoids beach-ball puffiness!)
    curve_x = np.maximum(1.0 - np.clip(nx, 0.0, 1.0) ** 2.6, 0.0) ** 0.52
    curve_y = lerp(0.84, 1.00, smooth(-0.90, -0.10, y)) * lerp(1.0, 0.68, smooth(0.45, 0.90, y))
    z = 0.78 * curve_x * curve_y
    # Slight determined forward cant of the chin bar (Photo 3 profile!)
    chin_fwd = 0.10 * smooth(-0.20, -0.82, y) * smooth(0.65, 0.15, nx)
    return z + chin_fwd


def mask_poly_x(y):
    """Exact half-width of the Mark III gold faceplate traced from Photo 1."""
    # Control table (y, half_width) from flat squared chin up to brow wings
    pts_y = np.array([-0.80, -0.66, -0.52, -0.34, -0.06, 0.14, 0.44, 0.66, 0.72])
    pts_w = np.array([ 0.25,  0.34,  0.32,  0.48,  0.62, 0.60, 0.56, 0.52, 0.46])
    return np.interp(y, pts_y, pts_w)


def mask_top_y(ax):
    """Exact top edge with the wide flat center RED U-NOTCH (Photo 1 & 3!)."""
    # ax in [0, 1] normalized half-width:
    # Center slot (ax < 0.36): drops cleanly down to y = 0.42
    # Outer wings (0.36 < ax < 0.92): broad flat horizontal crown at y = 0.69!
    notch = smooth(0.44, 0.32, ax)
    wing_drop = smooth(0.84, 1.0, ax) * 0.08
    return lerp(0.69, 0.41, notch) - wing_drop


def forge_faceplate(nu=86, nv=64):
    """Hard-surface Mark III gold faceplate with crisp flat brow, cheeks & chin."""
    tx = np.linspace(-1.0, 1.0, nu)[:, None]
    vn = np.linspace(0.0, 1.0, nv)[None, :]
    ax = np.abs(tx)

    y_bot = lerp(-0.78, -0.64, smooth(0.55, 0.92, ax))
    y_top = mask_top_y(ax)
    y = lerp(y_bot, y_top, vn)
    x = tx * mask_poly_x(y)
    z = skull_z(x, y)

    # ---- Hard-surface sculptural armor relief (sharp, angular, zero puffiness!) ----
    # 1. Flat angular brow bar sloping down fiercely toward the nose center
    eye_y = 0.04 + 0.032 * ax
    brow_bar = 0.055 * np.exp(-((y - (eye_y + 0.068)) / 0.028) ** 2) * smooth(0.98, 0.10, ax)
    # 2. Deeply recessed sharp horizontal trapezoid eye cavity
    eye_rec = -0.105 * (
        np.exp(-((y - eye_y) / 0.034) ** 2)
        * smooth(0.14, 0.24, ax)
        * smooth(0.92, 0.78, ax)
    )
    # 3. Sleek beveled shield midface (very subtle flat center plane)
    cheek_bevel = 0.042 * np.exp(-((ax - 0.66) / 0.18) ** 2) * smooth(-0.48, -0.12, y) * smooth(0.10, -0.10, y)
    # 4. Crisp stepped horizontal mouth slit + proud chiseled chin plate (Photo 1 & 3!)
    mouth_y = -0.51 - 0.08 * smooth(0.46, 0.76, ax)
    mouth_cut = -0.072 * np.exp(-((y - mouth_y) / 0.018) ** 2) * smooth(0.92, 0.68, ax)
    chin_bar = 0.044 * smooth(mouth_y, mouth_y - 0.028, y) * smooth(0.88, 0.45, ax)
    # 5. Crisp hard-edge bevel framing the U-notch forehead cutout
    notch_lip = 0.025 * np.exp(-((y - (y_top - 0.022)) / 0.020) ** 2)

    relief = 0.085 + brow_bar + eye_rec + cheek_bevel + mouth_cut + chin_bar + notch_lip
    return np.stack([x, y, z + relief], -1)[None]


def forge_eyes(nu=28, nv=6):
    """Crisp icy blue-white trapezoid eye slits matching Photo 1 & 3."""
    s = np.linspace(0.0, 1.0, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]
    out = []
    for side in (-1.0, 1.0):
        ax = lerp(0.22, 0.80, s)
        eye_y = 0.04 + 0.032 * ax
        half_h = lerp(0.034, 0.024, s) * (1.0 - 0.15 * (2.0 * s - 1.0) ** 4)
        y = eye_y + v * half_h
        x = side * ax * mask_poly_x(y)
        z = skull_z(x, y) + 0.098
        out.append(np.stack([x, y, z], -1))
    return np.stack(out)


def forge_helmet_shell(nu=124, nv=54):
    """Flat-sided angular crimson Mark III cranial shell (NO puffy beach ball!)."""
    u = np.linspace(-np.pi, np.pi, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]

    # Map v in [0, 1] from squared bottom jaw (y=-0.84) to low rounded crown (y=0.90)
    phi = lerp(-0.46 * np.pi, 0.50 * np.pi, v)
    cp, sp = np.cos(phi), np.sin(phi)

    # Boxier masculine profile: flat vertical temple sides, angled diagonal jaw!
    jaw_w = lerp(0.46, 0.72, smooth(0.0, 0.36, v))
    crown_w = lerp(1.0, 0.82, smooth(0.72, 0.98, v))
    # Flatten side walls cleanly around |u| ~ pi/2
    su, cu = np.sin(u), np.cos(u)
    side_box = (np.abs(su) ** 2.6 + np.abs(cu) ** 2.6) ** (-1.0 / 2.6)
    rx = jaw_w * crown_w * (0.65 + 0.35 * side_box)
    rz = lerp(0.68, 0.92, smooth(0.0, 0.42, v)) * (0.72 + 0.28 * side_box)

    # Sleek tailored helmet shell hugging tightly behind the faceplate (Photo 1!)
    x = rx * cp * su * 0.94
    y = 0.88 * sp + 0.02
    # Crisp flat bottom jaw & low arched crown
    y = np.where(v < 0.14, lerp(-0.84, y, smooth(0.0, 0.14, v) ** 0.8), y)
    z = rz * cp * cu * 0.92

    # Push the front bed cleanly behind the faceplate while keeping the center
    # red forehead U-notch tab flush and visible between the two gold wings!
    in_front = (cu > 0.15) & (y > -0.82) & (y < 0.72)
    half_mask = mask_poly_x(np.clip(y, -0.80, 0.72)) + 0.02
    in_notch = (np.abs(x) < 0.21) & (y > 0.42) & (y < 0.76) & (cu > 0.35)
    z_out = np.where(in_front & (~in_notch) & (np.abs(x) < half_mask), z - 0.16, z)
    return np.stack([x, np.broadcast_to(y, x.shape), z_out], -1)[None]


def forge_ears(nu=44, nv=10):
    """Flat recessed crimson circular side ear hinges (Photo 2 & 3)."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    out = []
    for side in (-1.0, 1.0):
        r = lerp(0.05, 0.24, v)
        depth = 0.028 * np.sin(np.pi * v) + 0.015 * smooth(0.68, 0.85, v)
        x = np.broadcast_to(side * (0.64 + depth), (nu, nv))
        y = -0.06 + r * np.sin(a)
        z = -0.06 + r * np.cos(a)
        out.append(np.stack([x, y, z], -1))
    return np.stack(out)


def forge_hud_rings(nu=90, nv=3):
    """Subtle Stark holographic rings orbiting around the helmet."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]
    sheets = []
    for r, y0 in ((1.42, 0.06), (1.26, -0.34)):
        rr = r + v * 0.016
        sheets.append(np.stack([rr * np.cos(a), np.full((nu, nv), y0), rr * np.sin(a)], -1))
    return np.stack(sheets)


def slide_in(t, offset, start, dur=1.25):
    k = smooth(start, start + dur, t)
    hover = 0.020 * np.sin(1.8 * t + 3.0 * np.linalg.norm(offset))
    return np.asarray(offset) * (1.0 - k) + np.array([0.0, hover, 0.0]) * (1.0 - k)


class IronMan(Episode):
    title = "ironman"
    duration = 15.0
    fov = 26.0
    parts = [
        Part("dome", "red", glyph=0.027, density=1.18, lift=0.96, gloss=0.84),
        Part("faceplate", "gold", glyph=0.022, density=1.26, lift=0.82, gloss=0.92),
        Part("ears", "red", glyph=0.023, density=1.22, lift=0.92, gloss=0.84),
        Part("eyes", "cyan", glyph=0.018, density=1.45, lift=3.20, thin=True),
        Part("hud", "cyan", glyph=0.028, density=0.72, lift=0.52, thin=True),
    ]
    palette = {
        "red": ((0.14, 0.008, 0.010), (0.76, 0.042, 0.045), (1.00, 0.34, 0.26)),
        "gold": ((0.14, 0.070, 0.012), (0.86, 0.60, 0.16), (1.00, 0.90, 0.56)),
        "cyan": ((0.06, 0.38, 0.68), (0.30, 0.90, 1.00), (1.00, 1.00, 1.00)),
    }
    lights = Lights(key=(-0.55, 0.72, 0.95), key_gain=0.90, ambient=0.38, rim=0.96)
    light_target = (0.0, 0.0, 0.0)
    rest_time = 12.0
    fill = 0.12
    glow, halo = 0.22, 0.95
    drift_from, drift_until, drift_share = 10.6, 14.8, 0.014

    def __init__(self):
        self._dome = forge_helmet_shell()
        self._faceplate = forge_faceplate()
        self._ears = forge_ears()
        self._eyes = forge_eyes()
        self._hud = forge_hud_rings()

    def cues(self):
        return [
            Cue(0.0, forge_helmet_shell, "shaping cranium"),
            Cue(1.8, forge_faceplate, "forging gold mask"),
            Cue(3.6, forge_ears, "mounting ear hinges"),
            Cue(6.2, slide_in, "locking faceplate"),
            Cue(8.4, forge_eyes, "igniting optics"),
            Cue(11.0, particles.drift, "stabilizing hud"),
            Cue(12.8, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        face_off = slide_in(t, [0.0, 0.22, 0.85], 6.2, 1.45)
        ear_dx = slide_in(t, [0.58, 0.0, 0.0], 6.5, 1.15)
        ears = self._ears.copy()
        ears[0] += ear_dx * [-1, 1, 1]
        ears[1] += ear_dx

        hud = rotate(self._hud, "y", 0.40 * t)
        hud[0] = rotate(hud[0], "x", 0.32)
        hud[1] = rotate(hud[1], "z", -0.26)

        parts = {
            "dome": self._dome,
            "faceplate": self._faceplate + face_off,
            "ears": ears,
            "eyes": self._eyes + face_off,
            "hud": hud,
        }

        yaw = lerp(-0.52, 0.36, smooth(0.5, 11.4, t))
        yaw += lerp(0.0, -0.24, smooth(11.4, 15.0, t))
        pitch = lerp(0.06, -0.04, smooth(3.0, 11.5, t))
        return {name: rotate(rotate(p, "x", pitch), "y", yaw) for name, p in parts.items()}

    def births(self):
        def sweep(shape, start, au, av):
            n, nu, nv, _ = shape
            u = np.linspace(0.0, 1.0, nu)[None, :, None]
            v = np.linspace(0.0, 1.0, nv)[None, None, :]
            return start + au * u + av * v + np.zeros((n, nu, nv))

        return {
            "dome": sweep(self._dome.shape, 0.0, 1.6, 0.8),
            "ears": sweep(self._ears.shape, 2.2, 0.7, 0.4),
            "faceplate": sweep(self._faceplate.shape, 2.2, 1.0, 0.8),
            "eyes": sweep(self._eyes.shape, 7.6, 0.4, 0.1),
            "hud": sweep(self._hud.shape, 3.8, 1.2, 0.1),
        }

    def tones(self):
        _, fnu, fnv, _ = self._faceplate.shape
        tx = np.linspace(-1.0, 1.0, fnu)[None, :, None]
        vn = np.linspace(0.0, 1.0, fnv)[None, None, :]
        ax = np.abs(tx)
        y_bot = lerp(-0.78, -0.64, smooth(0.55, 0.92, ax))
        y_top = mask_top_y(ax)
        y = lerp(y_bot, y_top, vn)

        eye_y = 0.04 + 0.032 * ax
        eye_seam = np.exp(-((y - eye_y) / 0.038) ** 2) * smooth(0.12, 0.22, ax) * smooth(0.94, 0.78, ax)
        mouth_y = -0.51 - 0.08 * smooth(0.46, 0.76, ax)
        mouth_seam = np.exp(-((y - mouth_y) / 0.022) ** 2) * smooth(0.94, 0.68, ax)
        rim_seam = smooth(0.92, 1.0, ax) + smooth(0.93, 1.0, vn)
        brow_hi = np.exp(-((y - (eye_y + 0.072)) / 0.055) ** 2)
        cheek_hi = np.exp(-((ax - 0.62) / 0.20) ** 2) * np.exp(-((y + 0.26) / 0.18) ** 2)
        face_tone = np.clip(0.42 + 0.34 * cheek_hi + 0.28 * brow_hi - 0.72 * rim_seam - 1.35 * mouth_seam - 1.50 * eye_seam, -0.95, 1.0)

        ev = np.linspace(0.0, 1.0, 10)[None, None, :]
        ear_groove = np.exp(-((ev - 0.70) / 0.08) ** 2)
        ear_tone = np.broadcast_to(np.clip(0.58 - 0.95 * ear_groove, -0.7, 1.0), self._ears.shape[:3]).copy()

        return {
            "dome": np.full(self._dome.shape[:3], 0.54),
            "faceplate": face_tone,
            "ears": ear_tone,
            "eyes": np.full(self._eyes.shape[:3], 1.0),
            "hud": np.full(self._hud.shape[:3], 0.62),
        }

    def finish(self, t, gain, loose):
        eye_on = smooth(7.9, 8.3, t) * (0.4 + 0.6 * smooth(8.6, 8.95, t))
        flicker = 1.0 - 0.45 * np.exp(-((t - 8.45) / 0.08) ** 2)
        out = gain.copy()
        if hasattr(self, "_eye_mask"):
            out[self._eye_mask] *= (0.12 + 1.15 * eye_on * flicker)
        return out, loose

    def tint(self, t, tone, text):
        if not hasattr(self, "_eye_mask"):
            self._eye_mask = text.part == 3
        return tone

    def camera(self, t):
        dist = lerp(8.2, 9.8, smooth(0.0, 5.5, t))
        dist = lerp(dist, 8.8, smooth(7.5, 13.5, t))
        aim = np.array([0.0, 0.0, 0.0])
        azimuth = lerp(-0.18, 0.14, smooth(0.0, 15.0, t))
        elev = lerp(0.06, 0.02, smooth(0.0, 12.0, t))
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
