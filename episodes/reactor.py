"""GANESHSPACE: Mark I/II Arc Reactor with 10 copper coils and heartbeat core."""
import numpy as np

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi
COILS = 10


def lathe_z(profile, flutes=0, fdepth=0.0, nu=120):
    """Revolve a (radius, z) profile around the optical Z axis."""
    r, z = np.asarray(profile, float).T
    fine = np.linspace(0.0, len(r) - 1, 14)
    r = np.interp(fine, np.arange(len(r)), r)[None, :]
    z = np.interp(fine, np.arange(len(z)), z)[None, :]
    a = np.linspace(0.0, TAU, nu)[:, None]
    rr = r + fdepth * np.cos(flutes * a)
    return np.stack([rr * np.cos(a), rr * np.sin(a), np.broadcast_to(z, (nu, 14))], -1)


def forge_coils(nu=30, nv=14):
    """10 dense copper-wound electromagnetic coils clamping the plasma ring."""
    # Each coil is a small rectangular-oval loop wrapping radially around r in [0.70, 1.06]
    u = np.linspace(0.0, TAU, nu)[:, None]     # around the coil wrap cross-section
    v = np.linspace(-1.0, 1.0, nv)[None, :]    # tangential width of each coil
    # Slightly squircle loop hugging the circular plasma torus
    cu, su = np.cos(u), np.sin(u)
    norm = (np.abs(cu) ** 3.2 + np.abs(su) ** 3.2) ** (1.0 / 3.2)
    r_local = 0.89 + 0.21 * cu / norm
    z_local = 0.06 + 0.145 * su / norm
    w_local = v * 0.115
    sheets = []
    for k in range(COILS):
        ang = k * TAU / COILS
        ca, sa = np.cos(ang), np.sin(ang)
        x = r_local * ca - w_local * sa
        y = r_local * sa + w_local * ca
        sheets.append(np.stack([x, y, np.broadcast_to(z_local, x.shape)], -1))
    return np.stack(sheets)


def forge_plasma_ring(nu=140, nv=14):
    """Glowing circular cyan-white palladium plasma torus inside the 10 coils."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, TAU, nv)[None, :]
    r_major, r_minor = 0.89, 0.115
    r = r_major + r_minor * np.cos(v)
    z = 0.06 + r_minor * np.sin(v)
    return np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to(z, (nu, nv))], -1)[None]


def forge_core_disk(nu=80, nv=16):
    """Blazing central fusion disk seated behind the triad spider cage."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = 0.44 * v
    dome = 0.08 * np.cos(0.5 * np.pi * v)
    return np.stack([r * np.cos(a), r * np.sin(a), 0.10 + dome + 0 * a], -1)[None]


def forge_spider(nu=140, nv=8):
    """Inner machined dark-steel circular collar + 3 sleek curved radial struts."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    # Inner chamfered collar ring
    r = lerp(0.36, 0.48, v)
    z = 0.18 + 0.03 * np.sin(np.pi * v)
    collar = np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to(z, (nu, nv))], -1)
    # 3 wide radial spider brackets anchoring collar to outer housing
    su = np.linspace(0.0, 1.0, 28)[:, None]
    sv = np.linspace(-1.0, 1.0, 8)[None, :]
    struts = []
    for k in range(3):
        ang = k * TAU / 3.0 + np.pi / 6.0
        rr = lerp(0.42, 0.96, su)
        ww = lerp(0.095, 0.065, su) * sv
        ca, sa = np.cos(ang), np.sin(ang)
        x = rr * ca - ww * sa
        y = rr * sa + ww * ca
        zz = 0.21 - 0.04 * (1.0 - su) ** 2 + 0.025 * (1.0 - sv * sv)
        struts.append(np.stack([x, y, zz], -1))
    return collar[None], np.stack(struts)


def forge_bolts(nu=24, nv=6):
    """10 machined hex socket bolts around the outer titanium bezel."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    sheets = []
    for k in range(COILS):
        ang = (k + 0.5) * TAU / COILS
        cx, cy = 1.15 * np.cos(ang), 1.15 * np.sin(ang)
        r = 0.042 * np.sin(0.5 * np.pi * v) ** 0.4
        z = 0.145 + 0.035 * v
        sheets.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.broadcast_to(z, (nu, nv))], -1))
    return np.stack(sheets)


def forge_sparks(n=48):
    """Floating electric cyan energy motes drifting off the pulsing reactor."""
    rng = np.random.default_rng(77)
    u = np.linspace(-0.01, 0.01, 3)[:, None]
    sheets = []
    for _ in range(n):
        ang = rng.uniform(0.0, TAU)
        r = lerp(0.35, 1.55, rng.random() ** 0.7)
        z = rng.uniform(-0.3, 0.75)
        sz = rng.uniform(0.012, 0.024)
        v = np.linspace(-sz, sz, 3)[None, :]
        sheets.append(np.stack([r * np.cos(ang) + u + 0 * v,
                                r * np.sin(ang) + v + 0 * u,
                                np.full((3, 3), z)], -1))
    return np.stack(sheets)


def slide(t, dist, start, dur=1.25):
    k = smooth(start, start + dur, t)
    hover = 0.022 * np.sin(1.8 * t + 3.0 * dist)
    return (dist + hover) * (1.0 - k)


class ArcReactor(Episode):
    title = "reactor"
    duration = 15.0
    fov = 26.0
    parts = [
        Part("housing", "titanium", glyph=0.029, density=1.16, lift=0.75, gloss=0.72),
        Part("bezel", "steel", glyph=0.026, density=1.18, lift=0.60, gloss=0.90),
        Part("coils", "copper", glyph=0.024, density=1.24, lift=0.98, gloss=0.92),
        Part("plasma", "cyan", glyph=0.024, density=1.22, lift=1.55),
        Part("core", "cyan", glyph=0.025, density=1.22, lift=1.75),
        Part("collar", "steel", glyph=0.024, density=1.20, lift=0.62, gloss=0.88),
        Part("struts", "steel", glyph=0.025, density=1.18, lift=0.60, gloss=0.85),
        Part("bolts", "brass", glyph=0.020, density=1.22, lift=1.08, gloss=0.92),
        Part("sparks", "cyan", glyph=0.028, density=1.0, lift=1.30, single=True),
    ]
    palette = {
        "titanium": ((0.04, 0.045, 0.055), (0.24, 0.27, 0.32), (0.64, 0.68, 0.76)),
        "steel": ((0.07, 0.08, 0.10), (0.46, 0.50, 0.56), (0.94, 0.96, 1.00)),
        "copper": ((0.16, 0.055, 0.012), (0.88, 0.42, 0.12), (1.00, 0.78, 0.46)),
        "brass": ((0.16, 0.10, 0.02), (0.86, 0.64, 0.20), (1.00, 0.90, 0.58)),
        "cyan": ((0.04, 0.30, 0.58), (0.20, 0.88, 1.00), (1.00, 1.00, 1.00)),
    }
    lights = Lights(key=(-0.50, 0.72, 0.95), key_gain=0.90, ambient=0.38, rim=0.95)
    light_target = (0.0, 0.0, 0.05)
    rest_time = 12.0
    fill = 0.12
    glow, halo = 0.24, 0.98
    drift_from, drift_until, drift_share = 10.6, 14.8, 0.020

    def __init__(self):
        self._housing = lathe_z([
            (0.28, -0.34), (0.88, -0.34), (1.18, -0.26), (1.26, -0.06), (1.24, 0.08)
        ], flutes=20, fdepth=0.012, nu=128)[None]
        self._bezel = lathe_z([
            (1.24, 0.06), (1.22, 0.14), (1.08, 0.17), (1.04, 0.09), (1.02, -0.02)
        ], flutes=10, fdepth=0.006, nu=120)[None]
        self._coils = forge_coils()
        self._plasma = forge_plasma_ring()
        self._core = forge_core_disk()
        self._collar, self._struts = forge_spider()
        self._bolts = forge_bolts()
        self._sparks = forge_sparks()

    def cues(self):
        return [
            Cue(0.0, lathe_z, "machining housing"),
            Cue(1.8, forge_plasma_ring, "charging torus"),
            Cue(3.2, forge_coils, "winding copper coils"),
            Cue(5.0, forge_spider, "milling triad cage"),
            Cue(6.4, slide, "locking assembly"),
            Cue(9.0, ArcReactor.finish, "heartbeat pulse"),
            Cue(11.2, particles.drift, "venting ions"),
            Cue(12.8, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        # Exploded radial coil lock-in + Z-axis spider cage slide
        r_push = slide(t, 0.36, 6.2, 1.25)
        coils = self._coils.copy()
        for k in range(COILS):
            ang = k * TAU / COILS
            coils[k] += [r_push * np.cos(ang), r_push * np.sin(ang), slide(t, 0.22, 6.4, 1.2)]

        dz_cage = slide(t, 0.72, 6.6, 1.3)
        dz_core = slide(t, -0.26, 6.1, 1.1)
        dz_bezel = slide(t, 0.42, 6.3, 1.2)
        dz_bolts = slide(t, 0.85, 6.8, 1.2)

        sparks = rotate(self._sparks, "z", 0.35 * t)

        parts = {
            "housing": self._housing,
            "bezel": self._bezel + [0.0, 0.0, dz_bezel],
            "coils": coils,
            "plasma": self._plasma,
            "core": self._core + [0.0, 0.0, dz_core],
            "collar": self._collar + [0.0, 0.0, dz_cage],
            "struts": self._struts + [0.0, 0.0, dz_cage],
            "bolts": self._bolts + [0.0, 0.0, dz_bolts],
            "sparks": sparks,
        }

        yaw = lerp(-0.55, 0.36, smooth(0.4, 10.6, t))
        yaw += lerp(0.0, -0.24, smooth(10.6, 15.0, t))
        pitch = lerp(0.28, 0.14, smooth(2.0, 12.0, t))
        out = {}
        for name, p in parts.items():
            out[name] = rotate(rotate(p, "x", pitch), "y", yaw)
        return out

    def births(self):
        def sweep(shape, start, au, av):
            n, nu, nv, _ = shape
            u = np.linspace(0.0, 1.0, nu)[None, :, None]
            v = np.linspace(0.0, 1.0, nv)[None, None, :]
            return start + au * u + av * v + np.zeros((n, nu, nv))

        return {
            "housing": sweep(self._housing.shape, 0.0, 1.5, 0.5),
            "bezel": sweep(self._bezel.shape, 1.2, 1.2, 0.4),
            "plasma": sweep(self._plasma.shape, 1.8, 1.4, 0.3),
            "core": sweep(self._core.shape, 2.2, 1.0, 0.5),
            "coils": sweep(self._coils.shape, 2.8, 0.7, 0.2) + 0.08 * np.arange(COILS)[:, None, None],
            "collar": sweep(self._collar.shape, 4.0, 0.8, 0.2),
            "struts": sweep(self._struts.shape, 4.4, 0.6, 0.2),
            "bolts": sweep(self._bolts.shape, 4.8, 0.4, 0.1),
            "sparks": sweep(self._sparks.shape, 5.2, 1.2, 0.0),
        }

    def tones(self):
        # Fine copper wire winding texture along each coil!
        _, cnu, cnv, _ = self._coils.shape
        cv = np.linspace(0.0, 1.0, cnv)[None, None, :]
        wire = 0.45 + 0.48 * np.sin(cv * TAU * 7.0) ** 2
        coil_tone = np.broadcast_to(wire, (COILS, cnu, cnv)).copy()

        # Core disk: blinding white-hot center fading to vivid electric cyan
        _, knu, knv, _ = self._core.shape
        kv = np.linspace(0.0, 1.0, knv)[None, None, :]
        core_tone = np.broadcast_to(np.clip(1.0 - 0.55 * kv ** 1.3, 0.0, 1.0), (1, knu, knv)).copy()

        return {
            "housing": np.full(self._housing.shape[:3], 0.44),
            "bezel": np.full(self._bezel.shape[:3], 0.68),
            "coils": coil_tone,
            "plasma": np.full(self._plasma.shape[:3], 0.90),
            "core": core_tone,
            "collar": np.full(self._collar.shape[:3], 0.58),
            "struts": np.full(self._struts.shape[:3], 0.54),
            "bolts": np.full(self._bolts.shape[:3], 0.86),
            "sparks": np.full(self._sparks.shape[:3], 0.92),
        }

    def finish(self, t, gain, loose):
        # Iconic Tony Stark double-beat heartbeat glow on plasma & core!
        phase = (t * 0.92) % 1.0
        beat1 = np.exp(-((phase - 0.16) / 0.055) ** 2)
        beat2 = 0.65 * np.exp(-((phase - 0.34) / 0.065) ** 2)
        heart = 0.85 + 0.55 * (beat1 + beat2)
        out = gain.copy()
        if hasattr(self, "_glow_mask"):
            out[self._glow_mask] *= heart
        return out, loose

    def tint(self, t, tone, text):
        if not hasattr(self, "_glow_mask"):
            self._glow_mask = (text.part == 3) | (text.part == 4)
        return tone

    def camera(self, t):
        dist = lerp(8.4, 11.8, smooth(0.0, 5.4, t))
        dist = lerp(dist, 10.6, smooth(7.5, 14.0, t))
        aim = np.array([0.0, 0.0, 0.05])
        azimuth = lerp(-0.22, 0.18, smooth(0.0, 15.0, t))
        elev = lerp(0.14, 0.04, smooth(2.0, 12.0, t))
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
