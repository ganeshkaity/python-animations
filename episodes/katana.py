"""GANESHSPACE: a forged samurai katana composed entirely of 0 and 1."""
import numpy as np

from engine import particles, renderer, sampling
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi

# Strictly binary character streams of distinct prime lengths so adjacent
# rows never fall into repetitive vertical stripes.
BITS_BLADE = "1011010010110101001101011001010"
BITS_EDGE = "1101011011001011010110100110110101101"
BITS_GOLD = "01101011001011010010110101100101101001101"
BITS_IRON = "0010100110100010110010010110100010100101101"
BITS_ITO = "1100110100110101100101101001101011001101010"
BITS_SAME = "0100101010010101011001010100101010010"
BITS_SPARK = "10100110101100101011010010110"

# Canonical katana dimensions (world units, Y axis vertical for 9:16 Reels).
TSUBA_Y = -0.78
HABAKI_BASE = TSUBA_Y + 0.04
HABAKI_TOP = HABAKI_BASE + 0.22
BLADE_BASE = HABAKI_BASE + 0.02
YOKOTE_Y = 2.26
TIP_Y = 2.64
TSUKA_TOP = TSUBA_Y - 0.045
FUCHI_BOT = TSUKA_TOP - 0.11
TSUKA_BOT = -2.14
KASHIRA_TOP = TSUKA_BOT + 0.11
WRAP_PAIRS = 11


def spine_x(y):
    """Continuous sori arc: unmistakable graceful katana curve toward -X."""
    u = (y - TSUBA_Y) / (TIP_Y - TSUBA_Y)
    return -0.34 * u * u


def spine_slope(y):
    """Derivative dx/dy of the sori curve."""
    span = TIP_Y - TSUBA_Y
    return -0.68 * (y - TSUBA_Y) / (span * span)


def blade_width(y):
    """Width from mune (spine) to ha (cutting edge), with crisp fukura point."""
    t_body = np.clip((y - BLADE_BASE) / (YOKOTE_Y - BLADE_BASE), 0.0, 1.0)
    body = lerp(0.285, 0.210, t_body ** 0.88)
    t_tip = np.clip((y - YOKOTE_Y) / (TIP_Y - YOKOTE_Y), 0.0, 1.0)
    # Sharp diagonal fukura sweep meeting the mune at a needle-sharp kissaki
    fukura = np.maximum(1.0 - t_tip ** 1.55, 0.0)
    return np.where(y <= YOKOTE_Y, body, body * fukura)


def blade_thick(y):
    """Half-thickness at the shinogi ridge (motokasane -> sakikasane)."""
    t_body = np.clip((y - BLADE_BASE) / (YOKOTE_Y - BLADE_BASE), 0.0, 1.0)
    body = lerp(0.044, 0.027, t_body ** 0.85)
    t_tip = np.clip((y - YOKOTE_Y) / (TIP_Y - YOKOTE_Y), 0.0, 1.0)
    return np.where(y <= YOKOTE_Y, body, body * np.maximum(1.0 - t_tip ** 1.25, 0.02))


def mune_x(y):
    """Back spine x coordinate: sweeps smoothly all the way to the kissaki tip."""
    t_body = np.clip((y - BLADE_BASE) / (YOKOTE_Y - BLADE_BASE), 0.0, 1.0)
    body_w = lerp(0.285, 0.210, t_body ** 0.88)
    return spine_x(y) - 0.36 * body_w


def blade_profile(y, v, side, with_hi=True):
    """Shinogi-zukuri cross-section from mune (v=0) to ha (v=1).

    side is +1 (omote / front) or -1 (ura / back).
    """
    w = blade_width(y)
    th = blade_thick(y)
    x = mune_x(y) + v * w

    # Cross-section thickness across v: iori-mune -> shinogi-ji -> shinogi -> ha
    mune = smooth(0.0, 0.095, v) * 0.72
    flat = lerp(0.72, 1.0, np.clip((v - 0.095) / 0.235, 0.0, 1.0))
    # Gentle convex hamaguri-ba clamshell bevel toward razor edge
    bevel_u = np.clip((v - 0.33) / 0.67, 0.0, 1.0)
    bevel = np.maximum(1.0 - bevel_u, 0.0) ** 0.76
    z_shape = np.where(v < 0.095, mune, np.where(v < 0.33, flat, bevel))

    # Bo-hi (blood groove) recessed along the shinogi-ji
    if with_hi:
        hi_v = smooth(0.13, 0.165, v) * smooth(0.295, 0.26, v)
        hi_y = smooth(HABAKI_TOP + 0.02, HABAKI_TOP + 0.14, y) * smooth(
            YOKOTE_Y - 0.06, YOKOTE_Y - 0.18, y)
        z_shape = z_shape - 0.28 * hi_v * hi_y

    z = side * th * z_shape
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)


def forge_blade(nu=180, nv=22):
    """Main nagasa body (omote + ura) from habaki to yokote."""
    y = np.linspace(BLADE_BASE, YOKOTE_Y, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    omote = blade_profile(y, v, 1.0, with_hi=True)
    ura = blade_profile(y, v[:, ::-1], -1.0, with_hi=True)
    return np.stack([omote, ura])


def forge_kissaki(nu=48, nv=20):
    """Beveled kissaki tip with crisp yokote transition and Boshi sweep."""
    y = np.linspace(YOKOTE_Y - 0.008, TIP_Y, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    # Past the yokote, the ko-shinogi line angles cleanly upward to the tip
    t_tip = np.clip((y - YOKOTE_Y) / (TIP_Y - YOKOTE_Y), 0.0, 1.0)
    w = blade_width(y)
    th = blade_thick(y)
    x = mune_x(y) + v * w
    shinogi_v = lerp(0.33, 0.20, t_tip)
    mune = smooth(0.0, 0.09, v) * 0.72
    flat = lerp(0.72, 1.0, np.clip((v - 0.09) / np.maximum(shinogi_v - 0.09, 0.05), 0.0, 1.0))
    bevel_u = np.clip((v - shinogi_v) / np.maximum(1.0 - shinogi_v, 0.1), 0.0, 1.0)
    bevel = np.maximum(1.0 - bevel_u, 0.0) ** 0.72
    z_shape = np.where(v < 0.09, mune, np.where(v < shinogi_v, flat, bevel))
    omote = np.stack([x, np.broadcast_to(y, x.shape), th * z_shape], -1)
    ura = np.stack([x, np.broadcast_to(y, x.shape), -th * z_shape[:, ::-1]], -1)
    # Flip u/v order on ura x to match z flip
    ura[..., 0] = x[:, ::-1]
    return np.stack([omote, ura])


def forge_edge_ribbon(nu=190, nv=5):
    """Razor ha cutting-edge strip that catches incandescent rim glints."""
    y = np.linspace(HABAKI_TOP - 0.02, TIP_Y, nu)[:, None]
    s = np.linspace(-1.0, 1.0, nv)[None, :]
    w = blade_width(y)
    th = blade_thick(y)
    x_edge = mune_x(y) + w
    x = x_edge - np.abs(s) * 0.020 * (w / 0.22)
    z = s * th * 0.16
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def forge_shinogi_ribbon(nu=160, nv=5):
    """Sharp metallic shinogi ridge strip catching light along the blade."""
    y = np.linspace(HABAKI_TOP - 0.02, YOKOTE_Y + 0.01, nu)[:, None]
    s = np.linspace(-1.0, 1.0, nv)[None, :]
    w = blade_width(y)
    th = blade_thick(y)
    x_ridge = mune_x(y) + 0.33 * w + s * 0.012
    omote = np.stack([x_ridge, np.broadcast_to(y, x_ridge.shape),
                      (th + 0.003) - 0.003 * s * s], -1)
    ura = np.stack([x_ridge, np.broadcast_to(y, x_ridge.shape),
                    -(th + 0.003) + 0.003 * s * s], -1)
    return np.stack([omote, ura])


def forge_habaki(nu=44, nv=14):
    """Gold blade collar hugging the base of the nagasa."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    y = lerp(HABAKI_BASE, HABAKI_TOP, v)
    taper = lerp(1.06, 0.96, v)
    # Teardrop / blade-matched cross-section (flat back, sharp front)
    rx = 0.160 * taper
    rz = 0.068 * taper * (0.68 + 0.32 * np.cos(a))
    # Slight pinch at cutting edge (+X)
    sharp = 1.0 + 0.18 * np.maximum(np.cos(a), 0.0) ** 2
    rz = rz * lerp(1.0, 0.45, np.maximum(np.cos(a), 0.0) ** 3)
    x = spine_x(y) + 0.028 + rx * np.cos(a) * sharp
    z = rz * np.sin(a)
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def seppa_ring(y_center, thick=0.018, rx=0.195, rz=0.118, nu=64, nv=8):
    """Thin gleaming oval washer flanking the tsuba."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    y = y_center + (v - 0.5) * thick
    cx = spine_x(y_center) + 0.012
    # Outer wall + beveled top/bottom rim
    lip = 1.0 - 0.12 * (2 * v - 1) ** 4
    x = cx + rx * lip * np.cos(a)
    z = rz * lip * np.sin(a)
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)


def forge_tsuba(nu=110, nv=14):
    """Classic four-lobed mokko-gata forged iron handguard."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    lobe = 1.0 + 0.055 * np.cos(4.0 * a)
    rx = 0.385 * lobe
    rz = 0.315 * lobe
    cx = spine_x(TSUBA_Y) + 0.010

    # Top and bottom sculpted faces with slight dished relief
    r_frac = lerp(0.32, 0.96, v)
    dish = 0.024 + 0.008 * np.cos(np.pi * (v - 0.5))
    top = np.stack([cx + rx * r_frac * np.cos(a),
                    TSUBA_Y + dish + 0 * a,
                    rz * r_frac * np.sin(a)], -1)
    bot = np.stack([cx + rx * r_frac * np.cos(a),
                    TSUBA_Y - dish + 0 * a,
                    rz * r_frac * np.sin(a)], -1)
    return np.stack([top, bot])


def forge_tsuba_rim(nu=110, nv=10):
    """Raised antique gold/brass mimi rim around the tsuba perimeter."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    lobe = 1.0 + 0.055 * np.cos(4.0 * a)
    rx = 0.392 * lobe
    rz = 0.322 * lobe
    cx = spine_x(TSUBA_Y) + 0.010
    bulge = 1.0 + 0.055 * np.sin(np.pi * v)
    y = TSUBA_Y + lerp(-0.032, 0.032, v)
    x = cx + rx * bulge * np.cos(a)
    z = rz * bulge * np.sin(a)
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def handle_radii(y):
    """Ergonomic oval cross-section tapering slightly toward the waist."""
    u = np.clip((y - TSUKA_BOT) / (TSUKA_TOP - TSUKA_BOT), 0.0, 1.0)
    waist = 1.0 - 0.065 * np.sin(np.pi * u)
    rx = lerp(0.140, 0.154, u) * waist
    rz = lerp(0.082, 0.092, u) * waist
    return rx, rz


def forge_samegawa(nu=64, nv=36):
    """White ray-skin core beneath the diamond tsuka-ito wrap."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    y = lerp(KASHIRA_TOP - 0.02, FUCHI_BOT + 0.02, v)
    rx, rz = handle_radii(y)
    # Soft rectangular-oval profile (classic Japanese tsuka shape)
    ca, sa = np.cos(a), np.sin(a)
    norm = (np.abs(ca) ** 2.6 + np.abs(sa) ** 2.6) ** (1.0 / 2.6)
    cx = spine_x(y) + 0.010
    x = cx + rx * ca / norm
    z = rz * sa / norm
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def forge_tsuka_ito(nu=68, nv=6):
    """Interlocking crimson hineri-maki diamond cord wraps around the tsuka."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    w = np.linspace(-1.0, 1.0, nv)[None, :]
    y_lo, y_hi = KASHIRA_TOP + 0.02, FUCHI_BOT - 0.02
    pitch = (y_hi - y_lo) / WRAP_PAIRS
    sheets = []
    ca, sa = np.cos(a), np.sin(a)
    norm = (np.abs(ca) ** 2.6 + np.abs(sa) ** 2.6) ** (1.0 / 2.6)

    for i in range(WRAP_PAIRS):
        base_y = y_lo + (i + 0.5) * pitch
        for direction in (-1.0, 1.0):
            # Diagonal zig-zag that crosses cleanly at front (+Z) and back (-Z)
            wave = 0.48 * pitch * np.cos(a) * direction
            y = np.clip(base_y + wave + w * (0.26 * pitch), y_lo - 0.02, y_hi + 0.02)
            rx, rz = handle_radii(y)
            # Raised cord thickness with over/under weave modulation at crossings
            weave = 0.009 * np.cos(2.0 * a) * direction
            crown = 0.018 * (1.0 - 0.50 * w * w)
            cx = spine_x(y) + 0.010
            x = cx + (rx + 0.016 + crown * 0.4 + weave * 0.4) * ca / norm
            z = (rz + 0.015 + crown * 0.8 + weave * 0.8) * sa / norm
            sheets.append(np.stack([x, y, z], -1))
    return np.stack(sheets)


def forge_ferrule(y0, y1, closed_bot=False, nu=56, nv=12):
    """Fuchi collar or kashira pommel cap with subtle domed bevel."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    y = lerp(y0, y1, v)
    rx, rz = handle_radii(y)
    ca, sa = np.cos(a), np.sin(a)
    norm = (np.abs(ca) ** 2.6 + np.abs(sa) ** 2.6) ** (1.0 / 2.6)
    scale = 1.08 + 0.04 * np.sin(np.pi * v)
    if closed_bot:
        # Rounded pommel cap closing off the bottom of the handle
        cap = np.sin(0.5 * np.pi * v) ** 0.45
        scale = lerp(0.18, 1.12, cap)
        y = y0 + (y1 - y0) * v ** 0.85
    cx = spine_x(y) + 0.010
    x = cx + rx * scale * ca / norm
    z = rz * scale * sa / norm
    return np.stack([x, np.broadcast_to(y, x.shape), z], -1)[None]


def forge_menuki(nu=26, nv=10):
    """Twin sculpted gold ornaments tucked under the tsuka-ito wrap."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    out = []
    for y_pos, side in ((TSUKA_TOP - 0.34, 1.0), (TSUKA_BOT + 0.42, -1.0)):
        rx, rz = handle_radii(y_pos)
        cx = spine_x(y_pos) + 0.010
        x = cx + 0.048 * v * np.cos(a)
        y = y_pos + 0.095 * v * np.sin(a)
        dome = 0.022 * np.sqrt(np.maximum(1.0 - v * v, 0.0))
        z = side * (rz + 0.008 + dome)
        out.append(np.stack([x, y, z + 0 * a], -1))
    return np.stack(out)


def forge_ember_arc(n=64):
    """Scattered single-digit 0/1 steel motes orbiting the forged katana."""
    sheets = []
    rng = np.random.default_rng(108)
    u = np.linspace(-0.015, 0.015, 3)[:, None]
    for i in range(n):
        frac = i / max(n - 1, 1)
        angle = rng.uniform(0.0, TAU)
        r = lerp(0.45, 1.45, rng.random() ** 0.75)
        y0 = lerp(-1.85, 2.75, frac) + rng.normal(0, 0.16)
        size = rng.uniform(0.012, 0.024)
        v = np.linspace(-size, size, 3)[None, :]
        cx = spine_x(y0) + 0.12 + r * np.cos(angle) * 0.75
        cz = r * np.sin(angle) * 0.75
        p = np.stack([cx + u * np.cos(angle) + 0 * v,
                      y0 + v + 0 * u,
                      cz + u * np.sin(angle) + 0 * v], -1)
        sheets.append(p)
    return np.stack(sheets)


def slide_offset(t, height, start, dur=1.25):
    """Smoothly slide an exploded floating component into its locked seat."""
    k = smooth(start, start + dur, t)
    hover = 0.028 * np.sin(1.4 * t + 3.5 * height)
    return (height + hover) * (1.0 - k)


class Katana(Episode):
    title = "katana"
    duration = 15.0
    fov = 26.0
    parts = [
        Part("blade", "steel", glyph=0.024, density=1.22, lift=0.88, gloss=0.92, chars=BITS_BLADE),
        Part("kissaki", "edge", glyph=0.021, density=1.28, lift=1.08, gloss=0.98, chars=BITS_EDGE),
        Part("edge", "edge", glyph=0.019, density=1.35, lift=1.38, gloss=1.0, thin=True, chars=BITS_EDGE),
        Part("shinogi", "edge", glyph=0.019, density=1.25, lift=1.18, gloss=1.0, thin=True, chars=BITS_EDGE),
        Part("habaki", "gold", glyph=0.022, density=1.18, lift=1.08, gloss=0.82, chars=BITS_GOLD),
        Part("seppa", "gold", glyph=0.021, density=1.20, lift=1.18, gloss=0.90, thin=True, chars=BITS_GOLD),
        Part("tsuba", "iron", glyph=0.023, density=1.18, lift=1.08, gloss=0.55, chars=BITS_IRON),
        Part("tsuba_rim", "gold", glyph=0.021, density=1.25, lift=1.18, gloss=0.85, chars=BITS_GOLD),
        Part("fuchi", "iron", glyph=0.022, density=1.18, lift=1.08, gloss=0.55, chars=BITS_IRON),
        Part("kashira", "iron", glyph=0.022, density=1.18, lift=1.10, gloss=0.60, chars=BITS_IRON),
        Part("samegawa", "same", glyph=0.023, density=1.18, lift=0.96, gloss=0.22, chars=BITS_SAME),
        Part("tsuka_ito", "crimson", glyph=0.021, density=1.28, lift=1.26, gloss=0.28, thin=True, chars=BITS_ITO),
        Part("menuki", "gold", glyph=0.020, density=1.20, lift=1.35, gloss=0.88, chars=BITS_GOLD),
        Part("sparks", "edge", glyph=0.028, density=1.0, lift=1.25, gloss=0.0, single=True, chars=BITS_SPARK),
    ]
    palette = {
        "steel": ((0.022, 0.036, 0.068), (0.16, 0.25, 0.39), (0.94, 0.98, 1.00)),
        "edge": ((0.06, 0.12, 0.22), (0.52, 0.74, 0.98), (1.00, 1.00, 1.00)),
        "gold": ((0.16, 0.08, 0.015), (0.92, 0.60, 0.16), (1.00, 0.89, 0.56)),
        "iron": ((0.045, 0.040, 0.048), (0.27, 0.24, 0.25), (0.78, 0.64, 0.44)),
        "crimson": ((0.12, 0.010, 0.020), (0.78, 0.07, 0.12), (1.00, 0.38, 0.40)),
        "same": ((0.08, 0.075, 0.068), (0.50, 0.47, 0.42), (0.96, 0.93, 0.86)),
    }
    lights = Lights(key=(-0.55, 0.82, 0.92), key_gain=0.92, ambient=0.35, rim=0.95)
    light_target = (0.0, 0.2, 0.0)
    rest_time = 13.0
    fill = 0.14
    glow, halo = 0.28, 1.05
    # Guarantee every single character stays strictly '0' or '1' (no dense/sparse
    # symbol substitution and no random ASCII re-typing).
    swap = (2.0, 2.0)
    sparkle = 0.0
    drift_from, drift_until, drift_share = 9.6, 14.8, 0.032

    def __init__(self):
        # Cache static base geometry so pose(t) only applies transforms.
        self._blade = forge_blade()
        self._kissaki = forge_kissaki()
        self._edge = forge_edge_ribbon()
        self._shinogi = forge_shinogi_ribbon()
        self._habaki = forge_habaki()
        self._seppa = np.stack([
            seppa_ring(TSUBA_Y + 0.034),
            seppa_ring(TSUBA_Y - 0.034),
        ])
        self._tsuba = forge_tsuba()
        self._tsuba_rim = forge_tsuba_rim()
        self._fuchi = forge_ferrule(FUCHI_BOT, TSUKA_TOP)
        self._kashira = forge_ferrule(TSUKA_BOT, KASHIRA_TOP, closed_bot=True)
        self._samegawa = forge_samegawa()
        self._tsuka_ito = forge_tsuka_ito()
        self._menuki = forge_menuki()
        self._sparks = forge_ember_arc()

    def cues(self):
        return [
            Cue(0.0, forge_blade, "forging nagasa"),
            Cue(1.8, forge_kissaki, "shaping kissaki"),
            Cue(3.2, forge_tsuba, "carving tsuba"),
            Cue(4.8, forge_tsuka_ito, "braiding tsuka-ito"),
            Cue(6.4, slide_offset, "assembling hilt"),
            Cue(8.8, Katana.finish, "tempering hamon"),
            Cue(10.6, particles.drift, "releasing steel"),
            Cue(12.6, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        """Exploded assembly transitioning into a poised iaido presentation."""
        dy_habaki = slide_offset(t, 0.24, 6.8, 1.1)
        dy_seppa_top = slide_offset(t, 0.08, 7.1, 1.0)
        dy_tsuba = slide_offset(t, -0.22, 7.0, 1.2)
        dy_seppa_bot = slide_offset(t, -0.38, 7.2, 1.1)
        dy_fuchi = slide_offset(t, -0.52, 7.35, 1.15)
        dy_tsuka = slide_offset(t, -0.68, 7.45, 1.25)
        dy_kashira = slide_offset(t, -0.96, 7.75, 1.15)

        seppa = self._seppa.copy()
        seppa[0, ..., 1] += dy_seppa_top
        seppa[1, ..., 1] += dy_seppa_bot

        # Gentle orbital swirl for the floating binary sparks
        sparks = rotate(self._sparks, "y", 0.32 * t)
        sparks[..., 1] += 0.06 * np.sin(0.9 * t + np.arange(len(sparks))[:, None, None] * 0.4)

        parts = {
            "blade": self._blade,
            "kissaki": self._kissaki,
            "edge": self._edge,
            "shinogi": self._shinogi,
            "habaki": self._habaki + [0.0, dy_habaki, 0.0],
            "seppa": seppa,
            "tsuba": self._tsuba + [0.0, dy_tsuba, 0.0],
            "tsuba_rim": self._tsuba_rim + [0.0, dy_tsuba, 0.0],
            "fuchi": self._fuchi + [0.0, dy_fuchi, 0.0],
            "samegawa": self._samegawa + [0.0, dy_tsuka, 0.0],
            "tsuka_ito": self._tsuka_ito + [0.0, dy_tsuka, 0.0],
            "menuki": self._menuki + [0.0, dy_tsuka, 0.0],
            "kashira": self._kashira + [0.0, dy_kashira, 0.0],
            "sparks": sparks,
        }

        # Dramatic hero angle: slight diagonal cant keeping the full curved
        # blade silhouette, hamon wave, and mokko tsuba always readable.
        cant = lerp(-0.18, -0.24, smooth(6.5, 11.5, t))
        cant += 0.020 * np.sin(0.55 * t)
        yaw = lerp(-0.46, 0.26, smooth(0.5, 9.8, t))
        yaw += lerp(0.0, -0.44, smooth(9.8, 15.0, t))
        pitch = lerp(-0.10, -0.20, smooth(4.0, 11.5, t))

        out = {}
        for name, p in parts.items():
            q = rotate(p, "y", yaw)
            q = rotate(q, "x", pitch)
            out[name] = rotate(q, "z", cant)
        return out

    def births(self):
        def sweep(shape, start, au, av):
            n, nu, nv, _ = shape
            u = np.linspace(0.0, 1.0, nu)[None, :, None]
            v = np.linspace(0.0, 1.0, nv)[None, None, :]
            return start + au * u + av * v + np.zeros((n, nu, nv))

        return {
            "blade": sweep(self._blade.shape, 0.0, 1.9, 0.25),
            "kissaki": sweep(self._kissaki.shape, 1.85, 0.75, 0.20),
            "edge": sweep(self._edge.shape, 0.4, 2.2, 0.10),
            "shinogi": sweep(self._shinogi.shape, 0.5, 2.0, 0.10),
            "habaki": sweep(self._habaki.shape, 2.5, 0.35, 0.40),
            "seppa": sweep(self._seppa.shape, 2.9, 0.40, 0.15),
            "tsuba": sweep(self._tsuba.shape, 3.1, 0.65, 0.35),
            "tsuba_rim": sweep(self._tsuba_rim.shape, 3.5, 0.55, 0.20),
            "fuchi": sweep(self._fuchi.shape, 4.1, 0.45, 0.25),
            "samegawa": sweep(self._samegawa.shape, 4.3, 0.35, 0.85),
            "tsuka_ito": sweep(self._tsuka_ito.shape, 4.8, 0.55, 0.15)
            + 0.05 * np.arange(len(self._tsuka_ito))[:, None, None],
            "menuki": sweep(self._menuki.shape, 5.6, 0.45, 0.20),
            "kashira": sweep(self._kashira.shape, 5.8, 0.45, 0.25),
            "sparks": sweep(self._sparks.shape, 8.6, 0.35, 0.10)
            + 0.04 * np.arange(len(self._sparks))[:, None, None],
        }

    def tones(self):
        # Blade: dark folded tamahagane steel with authentic gunome-midare hamon wave!
        n, nu, nv, _ = self._blade.shape
        u = np.linspace(0.0, 1.0, nu)[None, :, None]
        v_omote = np.linspace(0.0, 1.0, nv)[None, None, :]
        v_ura = v_omote[:, :, ::-1]
        v = np.concatenate([v_omote, v_ura], axis=0)

        # Undulating tempered wave line near the ha cutting edge (bold gunome-midare)
        hamon_wave = (0.64
                      + 0.068 * np.sin(u * 30.0)
                      + 0.030 * np.sin(u * 68.0 + 1.1)
                      + 0.015 * np.cos(u * 116.0))
        hamon = smooth(hamon_wave - 0.032, hamon_wave + 0.018, v)
        # Subtle misty nioi-guchi halo right along the hamon boundary
        nioi = np.exp(-((v - hamon_wave) / 0.028) ** 2)
        # Crisp bright line right on the shinogi ridge & darker bo-hi groove
        shinogi = np.exp(-((v - 0.33) / 0.032) ** 2)
        hi = smooth(0.13, 0.16, v) * smooth(0.29, 0.26, v) * smooth(0.08, 0.14, u) * smooth(0.96, 0.90, u)
        # Delicate folded damascus / hada grain along the steel
        hada = 0.05 * np.sin(u * 85.0 + 12.0 * np.sin(v * 24.0))
        blade_tone = 0.09 + hada + 0.28 * shinogi - 0.18 * hi + 0.52 * nioi + 0.88 * hamon
        blade_tone = np.clip(blade_tone, 0.0, 1.0)

        # Kissaki tip: crisp boshi wave turning back near the tip
        _, knu, knv, _ = self._kissaki.shape
        ku = np.linspace(0.0, 1.0, knu)[None, :, None]
        kv_o = np.linspace(0.0, 1.0, knv)[None, None, :]
        kv = np.concatenate([kv_o, kv_o[:, :, ::-1]], axis=0)
        boshi = smooth(0.55 - 0.28 * ku, 0.72 - 0.25 * ku, kv)
        kissaki_tone = np.clip(0.32 + 0.58 * boshi + 0.25 * ku, 0.0, 1.0)

        # Tsuba: dark hammered iron with subtle radial wave/sun engraving
        _, tnu, tnv, _ = self._tsuba.shape
        ta = np.linspace(0.0, TAU, tnu)[None, :, None]
        tv = np.linspace(0.0, 1.0, tnv)[None, None, :]
        engraving = 0.5 + 0.5 * np.sin(ta * 8.0 + tv * 5.0)
        rim_wear = smooth(0.75, 1.0, tv)
        tsuba_tone = np.broadcast_to(
            np.clip(0.16 + 0.30 * engraving * smooth(0.25, 0.7, tv) + 0.45 * rim_wear, 0.0, 1.0),
            self._tsuba.shape[:3]).copy()

        # Samegawa: subtle pebbled ray-skin texture
        _, snu, snv, _ = self._samegawa.shape
        sa = np.linspace(0.0, TAU, snu)[None, :, None]
        sv = np.linspace(0.0, 1.0, snv)[None, None, :]
        pebble = 0.5 + 0.5 * np.sin(sa * 26.0) * np.cos(sv * 42.0)
        same_tone = np.clip(0.45 + 0.45 * pebble, 0.0, 1.0)

        # Tsuka-ito: slightly brighter crest along the center of each silk cord
        _, inu, inv, _ = self._tsuka_ito.shape
        iw = np.linspace(-1.0, 1.0, inv)[None, None, :]
        ito_tone = np.clip(0.32 + 0.60 * (1.0 - iw * iw), 0.0, 1.0) + np.zeros((len(self._tsuka_ito), inu, 1))

        # Habaki: subtle vertical rain-scratch (yokoyasuri) texture
        _, hnu, hnv, _ = self._habaki.shape
        hv = np.linspace(0.0, 1.0, hnv)[None, None, :]
        habaki_tone = np.clip(0.38 + 0.40 * (0.5 + 0.5 * np.sin(hv * 46.0)), 0.0, 1.0) + np.zeros((1, hnu, 1))

        return {
            "blade": blade_tone,
            "kissaki": kissaki_tone,
            "edge": np.full(self._edge.shape[:3], 0.92),
            "shinogi": np.full(self._shinogi.shape[:3], 0.85),
            "habaki": habaki_tone,
            "seppa": np.full(self._seppa.shape[:3], 0.88),
            "tsuba": tsuba_tone,
            "tsuba_rim": np.full(self._tsuba_rim.shape[:3], 0.78),
            "fuchi": np.full(self._fuchi.shape[:3], 0.42),
            "kashira": np.full(self._kashira.shape[:3], 0.46),
            "samegawa": same_tone,
            "tsuka_ito": ito_tone,
            "menuki": np.full(self._menuki.shape[:3], 0.92),
            "sparks": np.full(self._sparks.shape[:3], 0.90),
        }

    def finish(self, t, gain, loose):
        """Drive a crisp lock-in glow right as the tsuba clicks home."""
        flash1 = np.exp(-((t - 9.0) / 0.55) ** 2)
        return gain * (1.0 + 0.35 * flash1), loose

    def tint(self, t, tone, text):
        """Send a glowing steel sheen up the blade at t=8.9s and again at t=12.2s."""
        out = tone.copy()
        blade_mask = (text.part == 0) | (text.part == 1) | (text.part == 2) | (text.part == 3)
        # Along blade/edge/shinogi, text.birth maps monotonically from habaki -> kissaki
        pos = np.clip(text.birth / 2.6, 0.0, 1.0)
        for center, width, strength in ((8.95, 0.14, 0.85), (12.4, 0.18, 0.72)):
            wave_at = (t - center + 0.45) / 1.15
            pulse = np.exp(-((pos - wave_at) / width) ** 2) * smooth(0.0, 0.25, wave_at + 0.2) * smooth(1.25, 0.95, wave_at)
            out = np.where(blade_mask, np.clip(out + strength * pulse, 0.0, 1.0), out)
        # Subtle breathing glow on floating binary sparks
        spark_mask = text.part == 13
        spark_pulse = 0.55 + 0.45 * np.sin(3.4 * t + text.birth * 9.0)
        out = np.where(spark_mask, np.clip(0.35 + 0.65 * spark_pulse, 0.0, 1.0), out)
        return out

    def camera(self, t):
        """Hero cinematic choreography: close forge glide -> exploded orbit -> full katana."""
        # Phase 1 (0..3.6s): follow the blade forging upward
        # Phase 2 (3.6..7.2s): glide down toward the tsuba & braided handle
        # Phase 3 (7.2..15.0s): pull back to frame the entire majestic katana
        dist = lerp(5.4, 7.2, smooth(0.0, 3.8, t))
        dist = lerp(dist, 12.6, smooth(6.2, 10.2, t))
        dist = lerp(dist, 11.4, smooth(11.0, 14.8, t))

        aim_y = lerp(0.15, 1.35, smooth(0.0, 2.8, t))
        aim_y = lerp(aim_y, -0.95, smooth(3.2, 6.2, t))
        aim_y = lerp(aim_y, 0.18, smooth(6.6, 10.4, t))
        aim = np.array([lerp(-0.08, -0.02, smooth(4.0, 11.0, t)), aim_y, 0.0])

        azimuth = lerp(-0.24, 0.18, smooth(0.0, 7.5, t))
        azimuth = lerp(azimuth, -0.10, smooth(8.0, 15.0, t))
        elev = lerp(0.12, 0.08, smooth(3.0, 9.0, t))
        elev = lerp(elev, 0.18, smooth(9.5, 15.0, t))
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
