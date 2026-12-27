"""GANESHSPACE: Gargantua black hole — silky concentric lensing rings & amber disk."""
import numpy as np

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi
R_VOID = 0.74         # pitch-black event horizon sphere
R_DISK_IN = 0.76
R_DISK_OUT = 2.55     # wide feathering amber-bronze disk wings
TILT_X = -0.15        # classic Interstellar inclination showing dark underside
ROLL_Z = -0.16        # subtle diagonal cant matching reference


def horizon_sphere(nu=72, nv=36):
    """Pitch-black solid event horizon sphere hiding the rear disk."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    b = np.linspace(-np.pi / 2, np.pi / 2, nv)[None, :]
    x = R_VOID * np.cos(b) * np.cos(a)
    y = R_VOID * np.sin(b) + 0 * a
    z = R_VOID * np.cos(b) * np.sin(a)
    return np.stack([x, y, z], -1)[None]


def core_veil(nu=56, nv=14):
    """Ultra-subtle deep midnight-blue abyssal shimmer inside the upper void."""
    a = np.linspace(0.10, np.pi - 0.10, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = R_VOID * lerp(0.15, 0.90, v)
    return np.stack([r * np.cos(a), r * np.sin(a) * 0.92, np.full((nu, nv), 0.75)], -1)[None]


def photon_ring(nu=180, nv=4):
    """Razor-thin pure-white Einstein photon ring hugging the black void."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = lerp(0.755, 0.790, v)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full((nu, nv), 0.06)], -1)[None]


def lensed_rings(sign=1.0, nu=160, nv=3):
    """Five silky separated concentric white-champagne lensing rings over/under the void."""
    # Taper softly right where the rings sweep smoothly back behind the equatorial disk
    phi = np.linspace(0.0, np.pi, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]
    s = np.sin(phi)
    c = np.cos(phi)

    # Distinct radii with crisp dark space between them (matches reference halo!)
    specs = [
        (0.83, 0.022),
        (0.92, 0.032),
        (1.03, 0.040),
        (1.14, 0.036),
        (1.23, 0.026),
    ]
    sheets = []
    y_scale = 1.00 if sign > 0 else 0.96
    for idx, (r_mid, half_w) in enumerate(specs):
        # Smooth organic trumpet flare where outer rings meet the disk wings
        flare = (0.04 + 0.09 * (idx / 4.0)) * np.exp(-((s) / 0.24) ** 2)
        r = r_mid + flare + v * half_w
        x = r * c
        y = sign * r * s * y_scale
        z = -0.10 - 0.16 * (1.0 - s)
        sheets.append(np.stack([x, y, np.broadcast_to(z, x.shape)], -1))
    return np.stack(sheets)


def accretion_disk(t, nu=200, nv=16):
    """Wide sparkling amber-gold accretion disk tapering smoky thin at both wings."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = lerp(R_DISK_IN, R_DISK_OUT, v ** 1.32)
    omega = 0.72 * (R_DISK_IN / np.maximum(r, 0.2)) ** 1.35
    theta = a + omega * t

    sheets = []
    # Top glowing plane + warm bronze-umber underside
    for k, side in enumerate((1.0, -1.0)):
        thick = 0.008 + 0.036 * v ** 1.45
        ripple = 0.012 * v * np.sin(theta * 4.0 - 8.5 * v + k * 1.8)
        y = side * thick + ripple
        x = r * np.cos(a)
        z = r * np.sin(a)
        sheets.append(np.stack([np.broadcast_to(x, y.shape), y, np.broadcast_to(z, y.shape)], -1))
    return np.stack(sheets)


def flare_nodes(nu=30, nv=10):
    """Twin blinding pure-white lensing flare nodes seated cleanly on the disk edges."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    sheets = []
    for side in (-1.0, 1.0):
        cx = side * 0.84
        rx = lerp(0.02, 0.24, v)
        ry = lerp(0.02, 0.13, v)
        x = cx + rx * np.cos(a)
        y = ry * np.sin(a)
        z = np.broadcast_to(0.18 + 0.06 * (1.0 - v), (nu, nv))
        sheets.append(np.stack([x, y, z], -1))
    return np.stack(sheets)


def wing_shoulders(nu=70, nv=8):
    """Wispy light curtains sweeping smoothly from disk wings up into the lensing halo."""
    u = np.linspace(0.0, 1.0, nu)[:, None]    # disk wing -> halo shoulder
    v = np.linspace(-1.0, 1.0, nv)[None, :]
    sheets = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            # Smooth exponential curve hugging the outside of the circular halo
            x = sx * lerp(1.62, 1.08, u ** 0.72) + sx * v * 0.08 * (1.0 - u)
            y = sy * lerp(0.03, 0.56, u ** 1.35) + v * 0.02
            z = np.full((nu, nv), -0.14)
            sheets.append(np.stack([x, y, z], -1))
    return np.stack(sheets)


def disk_dust(count=260):
    """Fine sparkling amber stardust feathering off the wide disk wings + deep stars."""
    rng = np.random.default_rng(19)
    u = np.linspace(-0.008, 0.008, 3)[:, None]
    sheets = []
    for i in range(count):
        if i < 200:
            side = -1.0 if i % 2 == 0 else 1.0
            r = lerp(0.86, 2.95, rng.random() ** 0.80)
            ang = (0.0 if side > 0 else np.pi) + rng.normal(0.0, 0.28)
            cx = r * np.cos(ang)
            cz = r * np.sin(ang)
            cy = rng.normal(0.0, 0.04 + 0.08 * (r / 2.9))
            sz = rng.uniform(0.008, 0.016)
        else:
            ang = rng.uniform(0.0, TAU)
            dist = lerp(1.75, 4.10, rng.random() ** 0.7)
            cx = dist * np.cos(ang)
            cy = dist * np.sin(ang)
            cz = rng.uniform(-2.8, -1.4)
            sz = rng.uniform(0.009, 0.014)
        v = np.linspace(-sz, sz, 3)[None, :]
        sheets.append(np.stack([cx + u + 0 * v, cy + v + 0 * u, np.full((3, 3), cz)], -1))
    return np.stack(sheets)


class BlackHole(Episode):
    title = "blackhole"
    duration = 18.0
    fov = 26.0
    parts = [
        Part("shadow", "void", glyph=0.06, density=0.4, lift=0.0, chars=" "),
        Part("veil", "navy", glyph=0.036, density=0.78, lift=0.72),
        Part("photon", "white", glyph=0.025, density=1.20, lift=2.25, thin=True),
        Part("halo_top", "champagne", glyph=0.030, density=1.12, lift=0.82, thin=True),
        Part("halo_bot", "champagne", glyph=0.030, density=1.10, lift=0.78, thin=True),
        Part("shoulders", "champagne", glyph=0.032, density=1.10, lift=1.05, thin=True),
        Part("disk", "amber", glyph=0.030, density=1.06, lift=1.78),
        Part("nodes", "white", glyph=0.024, density=1.18, lift=2.85),
        Part("dust", "amber", glyph=0.026, density=1.0, lift=1.55, single=True),
    ]
    palette = {
        "void": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "navy": ((0.005, 0.012, 0.032), (0.03, 0.06, 0.14), (0.09, 0.15, 0.28)),
        "white": ((0.18, 0.17, 0.14), (0.86, 0.80, 0.68), (1.00, 0.99, 0.95)),
        "champagne": ((0.07, 0.06, 0.045), (0.50, 0.44, 0.36), (0.98, 0.94, 0.84)),
        "amber": ((0.04, 0.018, 0.006), (0.48, 0.25, 0.065), (1.00, 0.84, 0.46)),
    }
    lights = Lights(key=(0.0, 0.35, 0.92), key_gain=0.95, ambient=0.72, rim=0.95)
    light_target = (0.0, 0.0, 0.0)
    rest_time = 10.0
    fill = 0.0
    glow, halo = 0.44, 1.24
    settle = (0.0, 0.08)     # Event horizon hides rear disk from frame 0
    drift_from, drift_until, drift_share = 13.2, 17.8, 0.015

    def __init__(self):
        self._shadow = horizon_sphere()
        self._veil = core_veil()
        self._photon = photon_ring()
        self._halo_top = lensed_rings(1.0)
        self._halo_bot = lensed_rings(-1.0)
        self._shoulders = wing_shoulders()
        self._nodes = flare_nodes()
        self._dust = disk_dust()

    def cues(self):
        return [
            Cue(0.0, horizon_sphere, "curving spacetime"),
            Cue(1.2, photon_ring, "igniting photon ring"),
            Cue(3.2, accretion_disk, "spinning amber disk"),
            Cue(5.6, lensed_rings, "bending starlight"),
            Cue(8.0, wing_shoulders, "flaring horizon"),
            Cue(10.6, flare_nodes, "doppler nodes"),
            Cue(13.2, particles.drift, "hawking mist"),
            Cue(15.2, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        lens_open = lerp(0.18, 1.0, smooth(3.6, 9.6, t))
        tilt = TILT_X + 0.025 * np.sin(0.4 * t)
        roll = ROLL_Z + 0.020 * np.sin(0.28 * t)

        disk = rotate(rotate(accretion_disk(t), "x", tilt), "z", roll)
        dust = rotate(rotate(self._dust, "x", tilt), "z", roll)
        nodes = rotate(rotate(self._nodes, "x", tilt), "z", roll)

        halo_top = self._halo_top.copy()
        halo_bot = self._halo_bot.copy()
        halo_top[..., 1] *= lens_open
        halo_bot[..., 1] *= lens_open
        halo_top = rotate(halo_top, "z", roll)
        halo_bot = rotate(halo_bot, "z", roll)

        shoulders = self._shoulders.copy()
        shoulders[..., 1] *= lens_open
        shoulders = rotate(shoulders, "z", roll)

        return {
            "shadow": self._shadow,
            "veil": rotate(self._veil, "z", roll),
            "photon": rotate(self._photon, "z", roll),
            "halo_top": halo_top,
            "halo_bot": halo_bot,
            "shoulders": shoulders,
            "disk": disk,
            "nodes": nodes,
            "dust": dust,
        }

    def births(self):
        def sweep(shape, start, au, av):
            n, nu, nv, _ = shape
            u = np.linspace(0.0, 1.0, nu)[None, :, None]
            v = np.linspace(0.0, 1.0, nv)[None, None, :]
            return start + au * u + av * v + np.zeros((n, nu, nv))

        return {
            "shadow": np.full(self._shadow.shape[:3], -1.0),
            "photon": sweep(self._photon.shape, 0.5, 2.2, 0.3),
            "dust": sweep(self._dust.shape, 0.8, 3.2, 0.0),
            "disk": sweep((2, 200, 16, 3), 1.8, 3.0, 2.2),
            "halo_top": sweep(self._halo_top.shape, 3.8, 2.8, 0.4) + 0.38 * np.arange(5)[:, None, None],
            "halo_bot": sweep(self._halo_bot.shape, 4.3, 2.8, 0.4) + 0.38 * np.arange(5)[:, None, None],
            "veil": sweep(self._veil.shape, 5.2, 2.2, 1.2),
            "shoulders": sweep(self._shoulders.shape, 5.8, 2.4, 0.4),
            "nodes": sweep(self._nodes.shape, 6.2, 1.8, 0.5),
        }

    def tones(self):
        # Concentric champagne-white arcs brightest near apex & inner bands
        phi = np.linspace(0.0, np.pi, 160)[None, :, None]
        v = np.linspace(-1.0, 1.0, 3)[None, None, :]
        ring_weight = np.array([0.95, 0.72, 0.90, 0.65, 0.45])[:, None, None]
        apex = 0.35 + 0.65 * np.sin(phi) ** 0.7
        ht = np.clip(ring_weight * apex * (1.0 - 0.35 * v * v), 0.0, 1.0)

        # Wide amber-bronze disk: blazing cream-gold inside, rich espresso-amber feathering out
        a = np.linspace(0.0, TAU, 200)[None, :, None]
        dv = np.linspace(0.0, 1.0, 16)[None, None, :]
        front = 0.35 * np.maximum(np.sin(a), 0.0) * (1.0 - 0.45 * dv)
        bands = 0.24 * np.sin(dv * 30.0 + 1.4 * np.sin(a * 4.0))
        dt = np.broadcast_to(
            np.clip(0.95 * (1.0 - dv) ** 1.65 + front + bands * (1.0 - 0.5 * dv), 0.0, 1.0),
            (2, 200, 16)).copy()

        # Soft wing shoulder mist fading cleanly into the halo
        su = np.linspace(0.0, 1.0, 70)[None, :, None]
        st = np.broadcast_to(np.clip(0.75 * np.sin(np.pi * su) ** 0.7, 0.0, 1.0), (4, 70, 8)).copy()

        nv = np.linspace(0.0, 1.0, 10)[None, None, :]
        nt = np.broadcast_to(np.clip(1.0 - 0.78 * nv ** 1.4, 0.0, 1.0), (2, 30, 10)).copy()

        return {
            "shadow": np.zeros(self._shadow.shape[:3]),
            "veil": np.linspace(0.10, 0.85, 14)[None, None, :] * np.ones(self._veil.shape[:3]),
            "photon": np.full(self._photon.shape[:3], 0.96),
            "halo_top": ht,
            "halo_bot": ht * 0.94,
            "shoulders": st,
            "disk": dt,
            "nodes": nt,
            "dust": np.random.default_rng(11).uniform(0.32, 1.0, self._dust.shape[:3]),
        }

    def tint(self, t, tone, text):
        out = tone.copy()
        halo_mask = (text.part == 3) | (text.part == 4)
        out = np.where(halo_mask, np.clip(out + 0.08 * np.sin(1.8 * t + text.birth * 8.0), 0.0, 1.0), out)
        return out

    def camera(self, t):
        dist = lerp(12.4, 19.2, smooth(0.0, 8.8, t))
        dist = lerp(dist, 18.6, smooth(10.0, 17.5, t))
        azimuth = lerp(-0.16, 0.12, smooth(0.0, 18.0, t))
        elev = lerp(0.06, -0.02, smooth(2.5, 13.0, t))
        elev = lerp(elev, 0.04, smooth(13.0, 18.0, t))
        aim = np.array([0.0, 0.0, 0.0])
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
