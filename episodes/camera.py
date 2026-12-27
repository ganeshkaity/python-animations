"""GANESHSPACE: a classic rangefinder camera with live 8-blade iris aperture."""
import numpy as np

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, rounded_box, smooth, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi
BLADES = 8
LENS_X = 0.08     # slight classic rangefinder lens offset
LENS_Y = -0.06
FRONT_Z = 0.30


def stadium_ring(w, h, z0, z1, nu=96, nv=16, power=4.5):
    """Rounded-end Leica M3 body shell extruded between z0 and z1."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    # Classic stadium end-caps (half-circles on left/right sides)
    ca, sa = np.cos(a), np.sin(a)
    r_x = w * 0.5
    r_y = h * 0.5
    # Superellipse close to rectangle with soft rounded edges
    x = r_x * np.sign(ca) * np.abs(ca) ** 0.32
    y = r_y * np.sign(sa) * np.abs(sa) ** 0.72
    z = lerp(z0, z1, v)
    return np.stack([np.broadcast_to(x, (nu, nv)),
                     np.broadcast_to(y, (nu, nv)),
                     np.broadcast_to(z, (nu, nv))], -1)


def cap_plate(w, h, z_center, thickness, y_offset, nu=80, nv=14):
    """Brushed satin chrome top or bottom plate with beveled perimeter."""
    p = rounded_box([0.0, y_offset, z_center],
                    [w * 0.5, thickness * 0.5, h * 0.5],
                    power=6.0, nu=nu, nv=nv)
    return p


def cyl(cx, cy, z0, z1, r0, r1=None, flutes=0, fdepth=0.0, nu=48, nv=10):
    """Axis-aligned cylinder along Z (for lens barrel rings & mount)."""
    r1 = r0 if r1 is None else r1
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = lerp(r0, r1, v) + fdepth * np.cos(flutes * a)
    x = cx + r * np.cos(a)
    y = cy + r * np.sin(a)
    z = lerp(z0, z1, v)
    return np.stack([x, y, np.broadcast_to(z, (nu, nv))], -1)


def dial_y(cx, cz, y0, y1, r, flutes=24, fdepth=0.012, nu=64, nv=10):
    """Vertical knurled dial on the top plate (shutter speed, rewind, advance)."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    rr = r + fdepth * np.cos(flutes * a) * smooth(0.1, 0.25, v) * smooth(0.95, 0.80, v)
    # Taper top lid smoothly closed
    lid = 1.0 - 0.82 * smooth(0.82, 1.0, v) ** 1.4
    x = cx + rr * lid * np.cos(a)
    y = lerp(y0, y1, v)
    z = cz + rr * lid * np.sin(a)
    return np.stack([x, np.broadcast_to(y, (nu, nv)), z], -1)


def curved_glass(radius, z_center, bulge=0.14, nu=56, nv=12):
    """Convex spherical optical glass element with multi-coated sheen."""
    a = np.linspace(0.0, TAU, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]
    r = radius * v
    z = z_center + bulge * np.cos(0.5 * np.pi * v)
    return np.stack([LENS_X + r * np.cos(a),
                     LENS_Y + r * np.sin(a),
                     np.broadcast_to(z, (nu, nv))], -1)


def aperture_iris(opening, z_pos, nu=20, nv=8):
    """8 overlapping curved steel iris blades that actually open and stop down!"""
    # opening in [0.18 (f/16 closed) .. 0.68 (f/1.4 wide open)]
    u = np.linspace(0.0, 1.0, nu)[:, None]   # inner arc -> outer ring
    v = np.linspace(0.0, 1.0, nv)[None, :]   # blade width
    twist = lerp(0.52, -0.08, opening)
    sheets = []
    for i in range(BLADES):
        base = i * TAU / BLADES
        r_in = lerp(0.12, 0.34, opening)
        r_out = 0.44
        r = lerp(r_in, r_out, u)
        theta = base + twist * (1.0 - u) + v * (TAU / BLADES * 1.18)
        x = LENS_X + r * np.cos(theta)
        y = LENS_Y + r * np.sin(theta)
        # Slight shingle offset along Z so overlapping blades never z-fight
        z = np.full_like(x, z_pos + 0.002 * (i % 2))
        sheets.append(np.stack([x, y, z], -1))
    return np.stack(sheets)


def slide_z(t, dz, start, dur=1.25):
    """Smoothly seat exploded lens elements back into the barrel."""
    k = smooth(start, start + dur, t)
    hover = 0.025 * np.sin(1.6 * t + 4.0 * dz)
    return (dz + hover) * (1.0 - k)


class VintageCamera(Episode):
    title = "camera"
    duration = 15.0
    fov = 26.0
    parts = [
        Part("body", "leather", glyph=0.029, density=1.12, lift=1.15, gloss=0.28),
        Part("chrome", "silver", glyph=0.027, density=1.15, lift=0.82, gloss=0.88),
        Part("dials", "silver", glyph=0.024, density=1.18, lift=0.90, gloss=0.92),
        Part("shutter", "red", glyph=0.020, density=1.22, lift=1.35, gloss=0.80),
        Part("finder", "glass", glyph=0.023, density=1.18, lift=1.22, gloss=0.95),
        Part("barrel", "anodized", glyph=0.025, density=1.18, lift=1.02, gloss=0.68),
        Part("rings", "silver", glyph=0.022, density=1.22, lift=1.05, gloss=0.95, thin=True),
        Part("iris", "steel", glyph=0.022, density=1.24, lift=1.22, gloss=0.78),
        Part("glass", "glass", glyph=0.024, density=1.14, lift=1.18, gloss=0.98),
        Part("emblem", "red", glyph=0.019, density=1.25, lift=1.45, gloss=0.70),
    ]
    palette = {
        "leather": ((0.055, 0.050, 0.048), (0.28, 0.25, 0.23), (0.64, 0.59, 0.54)),
        "silver": ((0.09, 0.095, 0.105), (0.58, 0.60, 0.63), (0.98, 0.98, 1.00)),
        "anodized": ((0.028, 0.030, 0.036), (0.20, 0.22, 0.26), (0.66, 0.70, 0.78)),
        "steel": ((0.06, 0.065, 0.080), (0.42, 0.46, 0.52), (0.88, 0.92, 0.98)),
        "glass": ((0.04, 0.14, 0.26), (0.28, 0.70, 0.98), (0.92, 0.99, 1.00)),
        "red": ((0.16, 0.015, 0.015), (0.88, 0.08, 0.08), (1.00, 0.46, 0.42)),
    }
    lights = Lights(key=(-0.55, 0.82, 0.92), key_gain=0.90, ambient=0.38, rim=0.95)
    light_target = (0.0, 0.0, 0.25)
    rest_time = 12.0
    fill = 0.14
    glow, halo = 0.24, 0.95
    drift_from, drift_until, drift_share = 11.2, 15.0, 0.014

    def __init__(self):
        # Closed rounded leatherette camera body (front, back & curved ends!)
        self._body = rounded_box([0.0, 0.0, 0.0], [1.13, 0.48, 0.285],
                                 power=4.8, nu=76, nv=28)[None]
        # Chrome top & bottom plates
        self._chrome = np.stack([
            cap_plate(2.28, 0.62, 0.0, 0.28, 0.56),
            cap_plate(2.28, 0.62, 0.0, 0.16, -0.52),
        ])
        # Knurled dials: shutter speed, rewind knob, hot-shoe post, advance knob
        self._dials = np.stack([
            dial_y(0.58, 0.02, 0.68, 0.86, 0.17, flutes=24),
            dial_y(-0.82, 0.02, 0.68, 0.85, 0.15, flutes=22),
            dial_y(-0.18, 0.0, 0.68, 0.78, 0.16, flutes=12, fdepth=0.004),
            dial_y(0.92, -0.02, 0.68, 0.80, 0.14, flutes=18),
        ])
        # Iconic crimson shutter release button
        self._shutter = dial_y(0.92, -0.02, 0.79, 0.89, 0.068, flutes=12, fdepth=0.002, nu=32, nv=8)[None]
        # Rangefinder bright-line & secondary viewfinder glass windows
        wf1 = rounded_box([-0.68, 0.52, 0.295], [0.22, 0.10, 0.03], 5.0, 36, 10)
        wf2 = rounded_box([0.46, 0.52, 0.295], [0.10, 0.08, 0.03], 5.0, 36, 10)
        self._finder = np.stack([wf1, wf2])
        # Stepped matte-black lens barrel segments (mount, focus, hood)
        self._barrel = np.stack([
            cyl(LENS_X, LENS_Y, FRONT_Z + 0.06, FRONT_Z + 0.34, 0.50, 0.48, flutes=36, fdepth=0.014, nu=72, nv=12),
            cyl(LENS_X, LENS_Y, FRONT_Z + 0.34, FRONT_Z + 0.58, 0.47, 0.44, flutes=42, fdepth=0.012, nu=72, nv=12),
            cyl(LENS_X, LENS_Y, FRONT_Z + 0.58, FRONT_Z + 0.72, 0.46, 0.49, flutes=0, fdepth=0.0, nu=72, nv=12),
        ])
        # Gleaming chrome bayonet mount & aperture/focus accent rings
        self._rings = np.stack([
            cyl(LENS_X, LENS_Y, FRONT_Z - 0.01, FRONT_Z + 0.09, 0.53, 0.51, flutes=0, fdepth=0.0, nu=72, nv=6),
            cyl(LENS_X, LENS_Y, FRONT_Z + 0.32, FRONT_Z + 0.37, 0.49, 0.49, flutes=24, fdepth=0.008, nu=72, nv=6),
            cyl(LENS_X, LENS_Y, FRONT_Z + 0.68, FRONT_Z + 0.74, 0.49, 0.46, flutes=0, fdepth=0.0, nu=72, nv=6),
        ])
        # Rear glowing optical glass + mid-element + open-center front coating ring
        # so the 8-blade iris stays clearly visible inside the lens!
        def glass_ring(r0, r1, z_c, bulge=0.06, nu=56, nv=8):
            a = np.linspace(0.0, TAU, nu)[:, None]
            v = np.linspace(0.0, 1.0, nv)[None, :]
            r = lerp(r0, r1, v)
            z = z_c + bulge * np.cos(0.5 * np.pi * v)
            return np.stack([LENS_X + r * np.cos(a),
                             LENS_Y + r * np.sin(a),
                             np.broadcast_to(z, (nu, nv))], -1)

        self._glass = np.stack([
            curved_glass(0.37, FRONT_Z + 0.14, bulge=0.08, nu=56, nv=8),
            glass_ring(0.28, 0.40, FRONT_Z + 0.44, bulge=0.05, nu=56, nv=8),
            glass_ring(0.34, 0.44, FRONT_Z + 0.66, bulge=0.04, nu=56, nv=8),
        ])
        # Iconic tiny red badge dot beside the lens
        self._emblem = curved_glass(0.068, FRONT_Z + 0.01, bulge=0.025, nu=28, nv=8)[None] + [-0.66, 0.24, 0.0]

    def cues(self):
        return [
            Cue(0.0, stadium_ring, "milling body"),
            Cue(1.8, cap_plate, "brushing chrome"),
            Cue(3.2, dial_y, "turning dials"),
            Cue(4.6, curved_glass, "grinding optics"),
            Cue(6.0, aperture_iris, "stacking iris"),
            Cue(7.2, slide_z, "locking lens"),
            Cue(9.6, VintageCamera.pose, "stopping down"),
            Cue(12.2, renderer.Studio.render_frame, "rendering"),
        ]

    def pose(self, t):
        # Exploded lens stack sliding gracefully into the bayonet mount
        dz_b = np.array([slide_z(t, 0.22, 6.2, 1.2),
                         slide_z(t, 0.56, 6.5, 1.25),
                         slide_z(t, 0.92, 6.8, 1.3)])
        dz_r = np.array([slide_z(t, 0.04, 6.0, 1.1),
                         slide_z(t, 0.42, 6.4, 1.2),
                         slide_z(t, 1.05, 6.9, 1.25)])
        dz_g = np.array([slide_z(t, 0.34, 6.3, 1.2),
                         slide_z(t, 0.78, 6.7, 1.3),
                         slide_z(t, 1.22, 7.1, 1.35)])

        barrel = self._barrel.copy()
        rings = self._rings.copy()
        glass = self._glass.copy()
        for i in range(3):
            barrel[i, ..., 2] += dz_b[i]
            rings[i, ..., 2] += dz_r[i]
            glass[i, ..., 2] += dz_g[i]

        # Living breathing 8-blade aperture iris clearly seated inside front ring!
        open_amt = 0.55 + 0.38 * np.sin(1.4 * np.maximum(t - 7.5, 0.0))
        iris_z = FRONT_Z + 0.56 + slide_z(t, 0.60, 6.55, 1.25)
        iris = aperture_iris(open_amt, iris_z)

        # Gentle shutter button click at t=10.8s
        click = -0.025 * np.exp(-((t - 10.8) / 0.14) ** 2)
        shutter = self._shutter + [0.0, click, 0.0]

        parts = {
            "body": self._body,
            "chrome": self._chrome,
            "dials": self._dials,
            "shutter": shutter,
            "finder": self._finder,
            "barrel": barrel,
            "rings": rings,
            "iris": iris,
            "glass": glass,
            "emblem": self._emblem,
        }

        yaw = lerp(-0.56, 0.34, smooth(0.5, 11.2, t))
        yaw += lerp(0.0, -0.18, smooth(11.2, 15.0, t))
        pitch = lerp(0.24, 0.14, smooth(3.0, 12.0, t))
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
            "body": sweep(self._body.shape, 0.0, 1.6, 0.6),
            "chrome": sweep(self._chrome.shape, 1.2, 1.2, 0.5),
            "dials": sweep(self._dials.shape, 2.2, 0.8, 0.4),
            "shutter": sweep(self._shutter.shape, 2.8, 0.4, 0.2),
            "finder": sweep(self._finder.shape, 2.5, 0.6, 0.2),
            "barrel": sweep(self._barrel.shape, 3.0, 1.0, 0.5),
            "rings": sweep(self._rings.shape, 3.4, 0.9, 0.2),
            "iris": sweep((BLADES, 20, 8, 3), 4.0, 0.6, 0.2) + 0.08 * np.arange(BLADES)[:, None, None],
            "glass": sweep(self._glass.shape, 4.4, 0.9, 0.4),
            "emblem": sweep(self._emblem.shape, 4.8, 0.4, 0.1),
        }

    def tones(self):
        # Leatherette pebbled vulcanite grain
        _, bnu, bnv, _ = self._body.shape
        bu = np.linspace(0.0, TAU, bnu)[None, :, None]
        bv = np.linspace(0.0, 1.0, bnv)[None, None, :]
        pebble = 0.5 + 0.5 * np.sin(bu * 38.0) * np.cos(bv * 14.0)
        body_tone = np.clip(0.28 + 0.36 * pebble, 0.0, 1.0)
        body_tone = np.broadcast_to(body_tone, self._body.shape[:3]).copy()

        # Brushed satin chrome top/bottom plates
        _, cnu, cnv, _ = self._chrome.shape
        cu = np.linspace(0.0, 1.0, cnu)[None, :, None]
        chrome_tone = np.broadcast_to(0.62 + 0.28 * np.sin(cu * TAU * 8.0), (2, cnu, cnv)).copy()

        # Optical lens glass concentric rainbow-blue coating sheen
        _, gnu, gnv, _ = self._glass.shape
        gv = np.linspace(0.0, 1.0, gnv)[None, None, :]
        glass_tone = np.broadcast_to(np.clip(0.32 + 0.62 * (1.0 - gv ** 1.4), 0.0, 1.0), (3, gnu, gnv)).copy()

        return {
            "body": body_tone,
            "chrome": chrome_tone,
            "dials": np.full(self._dials.shape[:3], 0.78),
            "shutter": np.full(self._shutter.shape[:3], 0.85),
            "finder": np.full(self._finder.shape[:3], 0.80),
            "barrel": np.full(self._barrel.shape[:3], 0.42),
            "rings": np.full(self._rings.shape[:3], 0.88),
            "iris": np.full((BLADES, 20, 8), 0.48),
            "glass": glass_tone,
            "emblem": np.full(self._emblem.shape[:3], 0.92),
        }

    def camera(self, t):
        dist = lerp(8.4, 11.4, smooth(0.0, 5.2, t))
        dist = lerp(dist, 9.8, smooth(7.5, 14.0, t))
        aim = np.array([0.05, 0.02, 0.30])
        azimuth = lerp(-0.24, 0.16, smooth(0.0, 15.0, t))
        elev = lerp(0.14, 0.06, smooth(2.0, 12.0, t))
        way = unit(np.array([np.sin(azimuth), elev, np.cos(azimuth)]))
        return aim + way * dist, aim, 0.0
