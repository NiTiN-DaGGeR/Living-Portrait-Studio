# Living Portrait Studio - Portrait Generator
# Builds js/portrait-data.js from any picture: detects the face and eyes with OpenCV,
# then converts the image into an ASCII grid that the animation uses.
# Run: python tools/generate_portrait_data.py "C:\path\to\photo.jpg"
"""
Generates portrait-data.js from ANY portrait picture.

The face, eyes, hair and body regions are detected automatically from the
chosen picture (OpenCV Haar cascades), so the eyes land on the real eyes of
that photo and follow the cursor.

Usage:
    python tools/generate_portrait_data.py "C:\\path\\to\\photo.jpg"
"""
import os, json, math, argparse
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)

parser = argparse.ArgumentParser(description='Generate portrait-data.js from a picture on your PC.')
parser.add_argument('image', help='Path to the portrait image (PNG/JPG)')
parser.add_argument('--out', default=os.path.join(PROJECT_DIR, 'js', 'portrait-data.js'),
                    help='Where to write portrait-data.js')
parser.add_argument('--preview-dir', default=None,
                    help='Optional folder to save preview PNGs (skipped if not given)')
args = parser.parse_args()

IMG_PATH = args.image
OUT_JS = args.out
SCRATCH_DIR = args.preview_dir

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5   # not used any more (no hard-coded bindi)
R_HAND = 6    # not used any more
R_BODY = 7


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


def detect_face_and_eyes(rgb_img):
    """Find the face box and both eyes in the picture (all coordinates in the 1024x576 frame)."""
    bgr = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    face_cc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
    eye_cc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_eye.xml'))
    if face_cc.empty() or eye_cc.empty():
        raise RuntimeError('OpenCV face/eye data files not found. Run: pip install --upgrade opencv-python')

    faces = face_cc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(90, 90))
    if len(faces) == 0:
        raise RuntimeError('No face was found in this picture. Use a photo where the face is '
                           'clearly visible and facing the camera.')
    fx, fy, fw, fh = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]

    # Look for eyes only in the upper part of the face
    roi = gray[fy:fy + int(fh * 0.65), fx:fx + fw]
    eyes = eye_cc.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=6,
                                   minSize=(max(12, fw // 12), max(12, fw // 12)))
    eyes = sorted(eyes, key=lambda e: -e[2] * e[3])[:2]
    eyes = sorted(eyes, key=lambda e: e[0])

    # Eye SIZE is derived from the face width (the detector boxes include lids and brows,
    # so they are too big). Eye CENTRES come from the detected eyes.
    EYE_RX = fw * 0.095   # half-width of the eye opening
    EYE_RY = fw * 0.042   # half-height of the eye opening

    def eye_from_box(ex, ey, ew, eh):
        return {'cx': float(fx + ex + ew / 2), 'cy': float(fy + ey + eh * 0.5),
                'rx': EYE_RX, 'ry': EYE_RY, 'tilt': 0.0}

    found = len(eyes) == 2 and (eyes[1][0] - eyes[0][0]) > 0.2 * fw
    if found:
        left = eye_from_box(*eyes[0])
        right = eye_from_box(*eyes[1])
    else:
        # Fallback: typical face proportions, same size rule
        left = {'cx': fx + fw * 0.32, 'cy': fy + fh * 0.40, 'rx': EYE_RX, 'ry': EYE_RY, 'tilt': 0.0}
        right = {'cx': fx + fw * 0.68, 'cy': fy + fh * 0.40, 'rx': EYE_RX, 'ry': EYE_RY, 'tilt': 0.0}
    return (fx, fy, fw, fh), left, right, found


def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    # Almond shape boundary: |v| <= (1 - u^2)^0.70
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


# ---- Load the picture, cropped to the 16:9 frame used by the animation ----
src_rgb = ImageOps.fit(Image.open(IMG_PATH).convert('RGB'), (W, H))
img = src_rgb.convert('L')
rgb_arr = np.array(src_rgb, dtype=float)  # full-colour pixels for natural cell colour
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.7))
raw_arr = np.array(img, dtype=float)
sm_arr = np.array(smooth, dtype=float)

(FX, FY, FW, FH), EYE_L, EYE_R, EYES_FOUND = detect_face_and_eyes(src_rgb)
FCX = FX + FW / 2.0
FCY = FY + FH / 2.0
FY1 = FY + FH
print('Face box:', (FX, FY, FW, FH), '| eyes detected:', EYES_FOUND)

# Face outline: an ellipse fitted to the detected face box
FACE_POLY = [(FCX + FW / 2 * 0.92 * math.cos(2 * math.pi * k / 40),
              FCY + FH / 2 * 0.98 * math.sin(2 * math.pi * k / 40)) for k in range(40)]


def in_body(cx, cy):
    """Neck/chest/shoulder area: below the chin and within about one face-width of the centre."""
    return abs(cx - FCX) < FW * 1.0 and cy > FY + FH * 0.95


# Rich ASCII density ramp
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = src_rgb.copy()
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
font = ImageFont.load_default()
for font_path in ('C:/Windows/Fonts/consola.ttf', '/System/Library/Fonts/Menlo.ttc'):
    try:
        font = ImageFont.truetype(font_path, int(720 / ROWS * 1.08))
        break
    except Exception:
        pass
sx_p, sy_p = 1280 / COLS, 720 / ROWS

region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        elif in_body(cx, cy):
            region = R_BODY
        else:
            region = R_HAIR

        # Region-specific tone shaping
        if region == R_HAIR:
            v = max(0.0, (raw_v - 4.0) * 1.48)
            v = min(255.0, (v / 255.0) ** 0.84 * 255.0) if v > 0 else 0.0
            threshold = 10.5
        elif region in (R_EYE_L, R_EYE_R):
            # Keep EVERY cell inside the eye so the iris/lids can animate
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.34))
            threshold = -1.0
        else:
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.32))
            threshold = 12.0

        if v < threshold:
            continue

        # Hair metadata, all measured relative to the detected face box
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            ry = (cy - FY) / FH            # 0 = top of face box, 1 = chin
            rxn = (cx - FCX) / FW          # horizontal offset in face widths
            w_dist = min(1.0, d_face / (0.48 * FW))
            w_vert = min(1.0, max(0.0, (ry + 0.21) / 0.845))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if ry > 0.9:
                hw = min(1.0, hw * 1.18)

            # 0 = top crown, 1 = left long cascade, 2 = right cascade, 3 = left shoulder, 4 = right shoulder
            if ry < 0.046 and -0.92 < rxn < 0.5:
                hz = 0
                hs = int(((rxn + 0.92) * FW) / 32) % 8
            elif rxn <= -0.27:
                hz = 3 if (ry > 0.944 and cx > FCX - 1.6 * FW) else 1
                wave_shift = math.sin(cy * 0.014) * 28.0
                hs = int(((cx + wave_shift) - (FCX - 1.94 * FW)) / 34.0) % 10
            else:
                hz = 4 if ry > 0.76 else 2
                wave_shift = math.sin(cy * 0.016 + 1.2) * 20.0
                hs = (10 + int(((cx - (FCX + 0.16 * FW)) + wave_shift) / 28.0)) % 16

            outer_c = max(0, c - 2) if rxn < -0.07 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if sm_arr[y0:y1, ox0:ox1].mean() < 8.0 and cy > FY + 0.05 * FH else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        # Pack: [c, r, idx, lum, region, hw_int, hs, hz, u_or_edge, v_or_0]
        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        # Average photo colour of this cell (R, G, B) for natural colour rendering
        cell_rgb = rgb_arr[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int,
                      int(cell_rgb[0]), int(cell_rgb[1]), int(cell_rgb[2])])
        region_counts[region] += 1

        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors.get(region, (255, 255, 255))
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

if SCRATCH_DIR:
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
    mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [FCX / W, FCY / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

os.makedirs(os.path.dirname(os.path.abspath(OUT_JS)), exist_ok=True)
with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated from your picture (detected face and eyes)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Eyes detected from picture:', EYES_FOUND)
print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
