"""Generates Fig. 6 (cross-domain qualitative) from crossdomain_raw_cache.json using 6 AI Weapons replica images
(CC BY 4.0, Roboflow platinum-pythons/ai-weapons v40).

Each panel compares the baseline detector at confidence 0.44 (red solid box) with CONFIG-A-Conservative
(dashed box: red = rejected, green = kept), using the detections and verifier scores stored in
results/cross_domain/crossdomain_raw_cache.json. Display-only processing: 3x3 median filter (removes the
salt-and-pepper augmentation noise of the dataset export), CLAHE + gamma on the luminance of dark images,
cropping (every drawn box stays inside the crop) and pixelation of one face. Detections were computed on
the unprocessed images.

Needs the AI Weapons images (see config.AI_WEAPONS_ROOT / JCS_AI_WEAPONS_ROOT).

Usage: python scripts/make_fig6_qualitative.py [--images <dir>] [--out figures/fig6_qualitative_examples.png]
                                               [--selection-out results/statistics/fig6_qualitative_selection.json]
"""
import argparse, json, hashlib, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", default=str(config.AI_WEAPONS_ROOT / "images"))
ap.add_argument("--out", default=str(REPO / "figures" / "fig6_qualitative_examples.png"))
ap.add_argument("--selection-out", default=str(REPO / "results" / "statistics" / "fig6_qualitative_selection.json"))
args = ap.parse_args()
IM = Path(args.images)
OUT_PNG, OUT_JSON = Path(args.out), Path(args.selection_out)
BASE_T = 0.44
base = lambda cf, p: cf >= BASE_T
cons = lambda cf, p: cf >= 0.25 and (cf >= 0.75 or p < 0.50)
RED, GREEN = "#d62728", "#1a9a2a"

# (group, class, file, display crop xyxy or None, face regions xyxy in original coords)
SEL = [
    ("A", "Airsoft", "original_size_img_106_jpg.rf.a9902f4306ab357e09d4bc3fd7d70daf.jpg", None, []),
    ("A", "Airsoft", "original_size_img_1546_jpg.rf.0c2404daf1033a0c10862c4e4ee9f922.jpg", "trim", []),
    ("A", "Toy", "original_size_img_275_jpg.rf.4cfdf8fb86c36f59f0445838e2653343.jpg", None, []),
    ("A", "Toy", "original_size_img_223_jpg.rf.33abd689eeba723a397e633a41b69992.jpg", (0, 420, 1536, 1572), [(450, 130, 960, 840)]),
    ("B", "Airsoft", "original_size_img_258_jpg.rf.31d3e3a612b744f6eeb2ea1ed6588274.jpg", (0, 0, 1200, 900), []),
    ("C", "Airsoft", "original_size_img_1662_jpg.rf.543d9d176b12bf969b935c6bb4216db3.jpg", (255, 0, 580, 244), []),
]
GROUP_TXT = {"A": "false alarm removed", "B": "shared false alarm", "C": "alarm added"}
cache = {e["image"]: e for e in json.loads((REPO / "results/cross_domain/crossdomain_raw_cache.json").read_text())}


def pixelate(img, box):
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]; h, w = roi.shape[:2]; b = max(6, min(h, w) // 10)
    small = cv2.resize(roi, (max(1, w // b), max(1, h // b)), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def display_enhance(img, target=115):
    """Display only: 3x3 median removes salt-and-pepper augmentation noise; dark images get CLAHE + gamma on L."""
    img = cv2.medianBlur(img, 3)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB); L = lab[..., 0]
    if L.mean() < 90:
        L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
        m = max(L.mean() / 255, 1e-3); g = min(max(np.log(target / 255) / np.log(m), 0.5), 1.0)
        lab[..., 0] = np.clip(255 * (L / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def trim_dark_bars(img):
    rows = np.median(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), axis=1)
    keep = np.where(rows > 30)[0]
    return (0, int(keep[0]), img.shape[1], int(keep[-1]) + 1)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
W_IN = 20 / 2.54
fig, axes = plt.subplots(2, 3, figsize=(W_IN, W_IN * 0.70))
records = []
for i, (ax, (g, cls, fn, crop, faces)) in enumerate(zip(axes.flat, SEL)):
    e = cache[fn]; assert e["ai_weapons_class"].startswith(cls[:3])
    raw = cv2.cvtColor(cv2.imread(str(IM / fn)), cv2.COLOR_BGR2RGB)
    mean_before = float(cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).mean())
    img = display_enhance(raw.copy())
    for fb in faces:
        pixelate(img, fb)
    if crop == "trim":
        crop = trim_dark_bars(raw)
    cx0, cy0, cx1, cy1 = crop or (0, 0, img.shape[1], img.shape[0])
    img = img[cy0:cy1, cx0:cx1]
    h, w = img.shape[:2]
    tw, th = (w, round(w * 3 / 4)) if w / h >= 4 / 3 else (round(h * 4 / 3), h)
    canvas = np.full((th, tw, 3), 255, np.uint8)
    ox, oy = (tw - w) // 2 - cx0, (th - h) // 2 - cy0
    canvas[(th - h) // 2:(th - h) // 2 + h, (tw - w) // 2:(tw - w) // 2 + w] = img
    ax.imshow(canvas, interpolation="lanczos")
    lw = 2.0; halo = [pe.withStroke(linewidth=lw + 1.8, foreground="white", alpha=0.9)]
    inset = 0.022 * max(tw, th)
    dets = [d for d in e["dets"] if d[2] >= 0.25]
    for _, (x0, y0, x1, y1), cf, p in dets:
        x0, x1, y0, y1 = x0 + ox, x1 + ox, y0 + oy, y1 + oy
        assert -1 <= x0 and x1 <= tw + 1 and -1 <= y0 and y1 <= th + 1, fn
        if base(cf, p):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=RED, lw=lw, path_effects=halo, zorder=3))
        ax.add_patch(Rectangle((x0 + inset, y0 + inset), x1 - x0 - 2 * inset, y1 - y0 - 2 * inset, fill=False,
                               ec=GREEN if cons(cf, p) else RED, lw=lw, ls=(0, (2.2, 1.4)), path_effects=halo, zorder=4))
    top = max(dets, key=lambda d: d[2])
    c_alarm = any(cons(d[2], d[3]) for d in dets)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_edgecolor("#888888")
    ax.set_title(f"({'abcdef'[i]}) {cls}: {GROUP_TXT[g]}", fontsize=8, fontweight="bold", pad=3)
    mark = TextArea(f"Conservative {'✓' if not c_alarm else '✗'}",
                    textprops=dict(color=GREEN if not c_alarm else RED, fontweight="bold", fontsize=7.5))
    rest = TextArea(f" | conf {top[2]:.2f} | P(FP) {top[3]:.2f}", textprops=dict(fontsize=7.5))
    ax.add_artist(AnchoredOffsetbox(loc="upper center", child=HPacker(children=[mark, rest], pad=0, sep=0),
                                    bbox_to_anchor=(0.5, -0.015), bbox_transform=ax.transAxes, frameon=False, pad=0))
    records.append({"panel": "abcdef"[i], "group": g, "ai_weapons_class": e["ai_weapons_class"], "image": fn,
                    "display_crop_xyxy": [cx0, cy0, cx1, cy1], "mean_luma_raw": round(mean_before, 1),
                    "face_regions_pixelated_xyxy": [list(f) for f in faces],
                    "detections_conf_ge_0.25": [{"conf": round(d[2], 4), "p_fp": round(d[3], 4), "box_xyxy": [round(v, 1) for v in d[1]],
                                                 "baseline_0.44": base(d[2], d[3]), "conservative_kept": cons(d[2], d[3])} for d in dets],
                    "baseline_alarm": any(base(d[2], d[3]) for d in dets), "conservative_alarm": c_alarm})

handles = [Line2D([], [], color=RED, lw=2, ls="-", label=f"baseline@{BASE_T:.2f} detection (alarm)"),
           Line2D([], [], color=RED, lw=2, ls=(0, (2.2, 1.4)), label="rejected by Conservative"),
           Line2D([], [], color=GREEN, lw=2, ls=(0, (2.2, 1.4)), label="kept by Conservative (alarm)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.035),
           handlelength=2.6)
fig.text(0.5, 0.012, "AI Weapons (256 images): false-alarm images 29 (baseline@0.44) → 18 (Conservative), "
         "−38%; 16 removed, 5 added; exact McNemar p = 0.027", ha="center", fontsize=7.5)
fig.subplots_adjust(left=0.008, right=0.992, top=0.955, bottom=0.115, wspace=0.05, hspace=0.24)
fig.savefig(OUT_PNG, dpi=600, metadata={"Software": None})
md5 = hashlib.md5(OUT_PNG.read_bytes()).hexdigest()
OUT_JSON.write_text(json.dumps({
    "source": "Roboflow Universe platinum-pythons/ai-weapons v40 (CC BY 4.0)",
    "baseline": f"conf >= {BASE_T}", "conservative": "conf >= 0.25 and (conf >= 0.75 or P(FP) < 0.50)",
        "display_processing": "3x3 median filter on all panels (removes salt-and-pepper augmentation noise present in the dataset export); "
                          "CLAHE + gamma on luminance for panels with mean luma < 90 (d, f, c); crops keep every drawn box; "
                          "detections were computed on the unprocessed images",
    "selection_notes": {
        "rule": "Images with an identifiable minor or of uncertain age, and images of commercial origin (packaging, "
                "studio or product shots, watermarks, brand logos, film stills) were excluded by visual inspection of all "
                "34 discordant images (16 removed, 13 shared, 5 added alarms). Group A: two highest-confidence images per class.",
        "panel_b": "img_1546 preferred to img_438 (same noise level, mean luma 43, box covers the grip and the area below the replica)",
        "panel_d": "cropped to y 420-1572 (4:3); face pixelated",
        "panel_e": "cropped to y 0-900 (all three boxes inside)",
        "panel_f": "only eligible image of the added-alarm group; cropped to x 255-580; the helmeted head (seen from behind) lies outside the crop"},
    "png_md5": md5, "panels": records}, indent=1))
print(md5)
