"""GANESHSPACE: museum-grade Staunton chess knight with true equine anatomy."""
import numpy as np

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi


def lathe_y(profile, nu=120):
    """Revolve a (radius, y) profile around the vertical Y axis."""
    r, y = np.asarray(profile, float).T
    fine = np.linspace(0.0, len(r) - 1, 26)
    r = np.interp(fine, np.arange(len(r)), r)[None, :]
    y = np.interp(fine, np.arange(len(y)), y)[None, :]
    a = np.linspace(0.0, TAU, nu)[:, None]
    return np.stack([r * np.cos(a), np.broadcast_to(y, (nu, 26)), r * np.sin(a)], -1)


def interp_pts(u, vals):
    return np.interp(u, np.linspace(0.0, 1.0, len(vals)), vals)


def sculpt_neck(nu=80, nv=36):
    """Powerful S-curved stallion neck & chest column rising from the collar."""
    a = np.linspace(0.0, TAU, nu)[:, None]     # 0 = chest/throat (+X), pi = back/mane (-X)
    u = np.linspace(0.0, 1.0, nv)[None, :]     # 0 = collar base, 1 = poll/head socket

    # Exact Photo 1 & 2 front (chest/throat) and back (mane arch) silhouette curves!
    x_front = interp_pts(u[0], [0.50, 0.56, 0.50, 0.36, 0.22, 0.14, 0.18, 0.24])[None, :]
    x_back = interp_pts(u[0], [-0.48, -0.58, -0.64, -0.64, -0.56, -0.44, -0.26, -0.06])[None, :]
    y = lerp(-0.98, 1.08, u)
    # Side thickness (Z): fuller muscular chest tapering cleanly toward upper neck
    rz = interp_pts(u[0], [0.46, 0.44, 0.39, 0.34, 0.30, 0.28, 0.27, 0.24])[None, :]

    cx = 0.5 * (x_front + x_back)
    rx = 0.5 * (x_front - x_back)
    ca, sa = np.cos(a), np.sin(a)
    # Slightly broader muscular chest swell in front, crisp curved spine behind
    x = cx + rx * ca
    # Gentle sculptural musculature along the side of the neck
    muscle = 0.025 * np.exp(-((np.abs(sa) - 0.72) / 0.25) ** 2) * np.sin(np.pi * u)
    z = (rz + muscle) * sa
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def sculpt_head(nu=76, nv=36):
    """Articulated Staunton horse head with bold cheek jowl, brow & squared muzzle!

    Mounted distinctly at the proud downward angle seen in Photo 1 & Photo 2,
    creating the signature V-shaped jaw notch against the arched neck throat!
    """
    a = np.linspace(0.0, TAU, nu)[:, None]     # 0 = top bridge/forehead, pi = jaw/chin
    u = np.linspace(0.0, 1.0, nv)[None, :]     # 0 = back of skull/jowl, 1 = blunt muzzle tip

    # Local head axis: s along snout from back of jaw (0) to muzzle end (1)
    s = lerp(-0.22, 1.02, u)
    # Top bridge profile: bold forehead brow dipping slightly to noble nose -> rounded tip
    r_top = interp_pts(u[0], [0.34, 0.42, 0.39, 0.33, 0.26, 0.21, 0.19, 0.17, 0.10])[None, :]
    # Bottom profile: HUGE iconic rounded cheek jowl -> crisp throat taper -> squared lip!
    r_bot = interp_pts(u[0], [0.28, 0.44, 0.46, 0.36, 0.22, 0.18, 0.19, 0.18, 0.11])[None, :]
    # Width (Z): sculpted cheek fullness narrowing along nose bridge -> slightly flared nostrils
    rz = interp_pts(u[0], [0.22, 0.31, 0.32, 0.27, 0.21, 0.17, 0.18, 0.17, 0.10])[None, :]

    ca, sa = np.cos(a), np.sin(a)
    r_y = np.where(ca >= 0.0, r_top, r_bot)
    # Flared nostrils near the front sides of the squared muzzle (u ~ 0.80)
    nostril = 0.048 * np.exp(-((u - 0.80) / 0.08) ** 2) * np.abs(sa) ** 2 * smooth(-0.2, 0.5, -ca)
    # Crisp carved brow ridge over the eyes (u ~ 0.34)
    brow = 0.036 * np.exp(-((u - 0.34) / 0.07) ** 2) * np.exp(-((np.abs(a) - 1.1) / 0.35) ** 2)
    # Subtle lower lip / chin groove under the muzzle end
    lip_groove = -0.024 * np.exp(-((u - 0.86) / 0.04) ** 2) * np.maximum(-ca, 0.0) ** 2

    lx = s
    ly = (r_y + brow + lip_groove) * ca
    lz = (rz + nostril) * sa
    local = np.stack([np.broadcast_to(lx, ly.shape), ly, lz], -1)

    # Rotate head downward at the exact majestic Staunton angle (-0.64 rad, facing +X!)
    head = rotate(local, "z", -0.62)
    # Seat cleanly atop the arched neck socket so the bold jowl overhangs the throatlatch!
    return (head + np.array([0.08, 0.84, 0.0]))[None]


def sculpt_mane(nu=76, nv=16):
    """Plush, deeply ribbed curved stallion mane arching along the back of the neck."""
    u = np.linspace(0.02, 0.96, nu)[:, None]    # base collar -> crown poll
    v = np.linspace(-1.0, 1.0, nv)[None, :]     # side thickness of comb

    x_back = interp_pts(u[:, 0], [-0.46, -0.56, -0.62, -0.62, -0.54, -0.42, -0.24, -0.06])[:, None]
    y = lerp(-0.92, 1.18, u)
    # Deeply carved scalloped ribs (Photo 2!) curving smoothly over the neck arch
    env = np.sin(np.pi * np.clip((u + 0.04) / 1.04, 0.0, 1.0)) ** 0.42
    rib = 0.055 * (0.5 + 0.5 * np.sin(u * np.pi * 22.0))
    depth = (0.14 + rib) * env * (1.0 - 0.78 * v * v)
    # Slight sweeping backward flare at bottom mane tail (Photo 1!)
    tail_flare = 0.08 * np.exp(-((u - 0.06) / 0.07) ** 2)
    x = x_back - depth - tail_flare
    z = v * (0.145 + 0.03 * env)
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def sculpt_ears(nu=26, nv=14):
    """Tall alert sculpted concave horse ears crowning the poll (Photo 1 & 2)."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    out = []
    for side in (-1.0, 1.0):
        rx = lerp(0.115, 0.015, v ** 0.85)
        rz = lerp(0.065, 0.010, v ** 0.85)
        # Concave front hollow facing slightly forward like alert stallion ears!
        hollow = -0.025 * np.maximum(np.cos(a), 0.0) ** 2 * np.sin(np.pi * v)
        x = 0.04 - 0.12 * v + rx * np.cos(a) + hollow
        y = 1.08 + 0.48 * v + 0 * a
        z = side * (0.13 + 0.06 * v) + rz * np.sin(a)
        out.append(np.stack([x, np.broadcast_to(y, x.shape), z], -1))
    return np.stack(out)


def sculpt_eyes(nu=20, nv=8):
    """Gleaming sculpted horse eyes tucked cleanly under the angular brow ridge."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    b = np.linspace(-np.pi / 2, np.pi / 2, nv)[None, :]
    out = []
    for side in (-1.0, 1.0):
        x = 0.28 + 0.048 * np.cos(b) * np.cos(a)
        y = 0.85 + 0.042 * np.sin(b) + 0 * a
        z = side * 0.285 + 0.036 * np.cos(b) * np.sin(a)
        out.append(np.stack([x, y, z], -1))
    return np.stack(out)


def plinth_ring(radius=1.22, y=-1.78, nu=120, nv=5):
    """Sleek floating golden orbit ring framing the turned Staunton pedestal."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]
    r = radius + 0.028 * v
    return np.stack([r * np.cos(a), np.full((nu, nv), y), r * np.sin(a)], -1)[None]


def forge_motes(n=48):
    """Delicate rising gold dust motes around the grandmaster stallion."""
    rng = np.random.default_rng(33)
    u = np.linspace(-0.01, 0.01, 3)[:, None]
    sheets = []
    for _ in range(n):
        ang = rng.uniform(0.0, TAU)
        r = lerp(0.90, 1.72, rng.random() ** 0.75)
        y0 = lerp(-1.75, 1.65, rng.random())
        sz = rng.uniform(0.012, 0.022)
        v = np.linspace(-sz, sz, 3)[None, :]
        sheets.append(np.stack([np.broadcast_to(r * np.cos(ang) + u, (3, 3)),
                                np.broadcast_to(y0 + v, (3, 3)),
                                np.full((3, 3), r * np.sin(ang))], -1))
    return np.stack(sheets)


class Knight(Episode):
    title = "knight"
    duration = 15.0
    fov = 26.0
    parts = [
        Part("base", "obsidian", glyph=0.027, density=1.18, lift=0.95, gloss=0.76),
        Part("collar", "gold", glyph=0.023, density=1.22, lift=1.12, gloss=0.92),
        Part("neck", "ivory", glyph=0.026, density=1.20, lift=0.96, gloss=0.52),
        Part("head", "ivory", glyph=0.024, density=1.22, lift=1.02, gloss=0.55),
        Part("mane", "gold", glyph=0.023, density=1.24, lift=1.08, gloss=0.84),
        Part("ears", "ivory", glyph=0.021, density=1.24, lift=1.06, gloss=0.55),
        Part("eyes", "gold", glyph=0.018, density=1.32, lift=1.70, gloss=0.95),
        Part("plinth", "gold", glyph=0.025, density=1.05, lift=1.10, thin=True),
        Part("motes", "gold", glyph=0.026, density=1.0, lift=1.22, single=True),
    ]
    palette = {
        "ivory": ((0.11, 0.08, 0.055), (0.64, 0.55, 0.43), (1.00, 0.96, 0.88)),
        "obsidian": ((0.032, 0.030, 0.036), (0.20, 0.19, 0.22), (0.70, 0.70, 0.76)),
        "gold": ((0.18, 0.09, 0.015), (0.94, 0.66, 0.18), (1.00, 0.90, 0.58)),
    }
    lights = Lights(key=(-0.45, 0.85, 0.82), key_gain=0.92, ambient=0.38, rim=0.96)
    light_target = (0.05, -0.1, 0.0)
    rest_time = 12.0
    fill = 0.14
    glow, halo = 0.22, 0.95
    drift_from, drift_until, drift_share = 10.6, 14.8, 0.015

    def __init__(self):
        # Classic multi-beaded Staunton turned pedestal matching Photo 1 & 2!
        self._base = lathe_y([
            (0.96, -1.80), (1.00, -1.72), (0.98, -1.62), (0.86, -1.54),
            (0.90, -1.46), (0.82, -1.36), (0.68, -1.24), (0.72, -1.14),
            (0.68, -1.04), (0.58, -0.96),
        ])[None]
        c1 = lathe_y([(0.58, -1.02), (0.70, -0.97), (0.69, -0.91), (0.56, -0.88)], nu=96)
        c2 = lathe_y([(0.82, -1.54), (0.93, -1.48), (0.92, -1.42), (0.82, -1.38)], nu=96)
        self._collar = np.stack([c1, c2])
        self._neck = sculpt_neck()
        self._head = sculpt_head()
        self._mane = sculpt_mane()
        self._ears = sculpt_ears()
        self._eyes = sculpt_eyes()
        self._plinth = plinth_ring()
        self._motes = forge_motes()

    def cues(self):
        return [
            Cue(0.0, lathe_y, "turning pedestal"),
            Cue(1.8, sculpt_neck, "carving stallion neck"),
            Cue(3.6, sculpt_head, "sculpting head & jowl"),
            Cue(5.4, sculpt_mane, "chiseling ribbed mane"),
            Cue(7.0, sculpt_ears, "raising crown & ears"),
            Cue(9.2, Knight.pose, "grandmaster orbit"),
            Cue(11.4, particles.drift, "gilded dust"),
            Cue(13.0, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        lift_col = 0.22 * (1.0 - smooth(5.8, 7.6, t))
        plinth = rotate(self._plinth, "y", 0.35 * t)
        motes = rotate(self._motes, "y", 0.22 * t)
        motes[..., 1] += 0.05 * np.sin(0.8 * t + np.arange(len(motes))[:, None, None] * 0.5)

        parts = {
            "base": self._base,
            "collar": self._collar + [0.0, lift_col, 0.0],
            "neck": self._neck,
            "head": self._head,
            "mane": self._mane,
            "ears": self._ears,
            "eyes": self._eyes,
            "plinth": plinth,
            "motes": motes,
        }

        # Proud near-profile angle showcasing the iconic jaw notch & ribbed mane!
        yaw = lerp(-0.36, 0.28, smooth(0.5, 11.4, t))
        yaw += lerp(0.0, -0.22, smooth(11.4, 15.0, t))
        pitch = lerp(0.10, 0.04, smooth(2.0, 12.0, t))
        return {name: rotate(rotate(p, "x", pitch), "y", yaw) for name, p in parts.items()}

    def births(self):
        def sweep(shape, start, au, av):
            n, nu, nv, _ = shape
            u = np.linspace(0.0, 1.0, nu)[None, :, None]
            v = np.linspace(0.0, 1.0, nv)[None, None, :]
            return start + au * u + av * v + np.zeros((n, nu, nv))

        return {
            "base": sweep(self._base.shape, 0.0, 1.0, 0.8),
            "collar": sweep(self._collar.shape, 1.2, 0.8, 0.3),
            "neck": sweep(self._neck.shape, 1.6, 0.8, 1.8),
            "head": sweep(self._head.shape, 2.8, 0.9, 1.4),
            "mane": sweep(self._mane.shape, 3.8, 1.3, 0.3),
            "ears": sweep(self._ears.shape, 4.8, 0.5, 0.3),
            "eyes": sweep(self._eyes.shape, 5.2, 0.3, 0.1),
            "plinth": sweep(self._plinth.shape, 2.4, 1.2, 0.1),
            "motes": sweep(self._motes.shape, 6.0, 1.4, 0.0),
        }

    def tones(self):
        # Marble grain subtly draping the neck & head
        _, nnu, nnv, _ = self._neck.shape
        na = np.linspace(0.0, TAU, nnu)[None, :, None]
        nu = np.linspace(0.0, 1.0, nnv)[None, None, :]
        neck_tone = np.broadcast_to(
            np.clip(0.55 + 0.16 * nu + 0.09 * np.sin(nu * 14.0 + 2.0 * np.sin(na * 3.0)), 0.0, 1.0),
            (1, nnu, nnv)).copy()

        _, hnu, hnv, _ = self._head.shape
        ha = np.linspace(0.0, TAU, hnu)[None, :, None]
        hu = np.linspace(0.0, 1.0, hnv)[None, None, :]
        # Crisp dark jawline shadow under cheek + bright gleaming nose bridge
        head_tone = np.broadcast_to(
            np.clip(0.58 + 0.18 * np.cos(ha) + 0.08 * np.sin(hu * 12.0), 0.0, 1.0),
            (1, hnu, hnv)).copy()

        # Deeply ribbed golden mane ridges catching bold dark-to-bright comb striping!
        _, mnu, mnv, _ = self._mane.shape
        mu = np.linspace(0.0, 1.0, mnu)[None, :, None]
        mv = np.linspace(-1.0, 1.0, mnv)[None, None, :]
        rib = 0.5 + 0.5 * np.sin(mu * np.pi * 22.0)
        mane_tone = np.broadcast_to(
            np.clip(0.28 + 0.68 * rib * (1.0 - 0.7 * mv * mv), 0.0, 1.0),
            (1, mnu, mnv)).copy()

        return {
            "base": np.full(self._base.shape[:3], 0.46),
            "collar": np.full(self._collar.shape[:3], 0.85),
            "neck": neck_tone,
            "head": head_tone,
            "mane": mane_tone,
            "ears": np.full(self._ears.shape[:3], 0.72),
            "eyes": np.full(self._eyes.shape[:3], 0.96),
            "plinth": np.full(self._plinth.shape[:3], 0.78),
            "motes": np.full(self._motes.shape[:3], 0.92),
        }

    def camera(self, t):
        dist = lerp(8.4, 11.4, smooth(0.0, 5.2, t))
        dist = lerp(dist, 10.6, smooth(7.5, 14.0, t))
        aim = np.array([0.08, -0.14, 0.0])
        azimuth = lerp(-0.14, 0.12, smooth(0.0, 15.0, t))
        elev = lerp(0.08, 0.02, smooth(2.0, 12.0, t))
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
