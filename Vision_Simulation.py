import cv2
import numpy as np
import time
import os
import tkinter as tk

# =========================================================
# USER SETTINGS
# =========================================================

IMAGE_PATH = r"C:\Users\Morteza\Downloads\1.jpg"  # <-- CHANGE THIS

INTRO_DURATION = 5      # seconds
ANIMAL_DURATION = 5     # seconds per animal
FPS = 30

WINDOW_NAME = "Different Animals' Vision Simulation"

# 5 sec intro + 10 animals x 5 sec = 55 sec total


# =========================================================
# GET SCREEN SIZE
# =========================================================

def get_screen_size():
    root = tk.Tk()
    root.withdraw()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()
    return screen_w, screen_h


W, H = get_screen_size()
SCALE = W / 1280.0


# =========================================================
# TEXT HELPERS
# =========================================================

FONT = cv2.FONT_HERSHEY_SIMPLEX

def draw_text(img, text, org, scale=1.0, color=(255, 255, 255), thickness=2, center=False):
    x, y = org
    scale = scale * SCALE
    thickness = max(1, int(thickness * SCALE))

    (tw, th), bl = cv2.getTextSize(text, FONT, scale, thickness)

    if center:
        x = int(x - tw / 2)
        y = int(y + th / 2)

    cv2.putText(img, text, (x, y), FONT, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def overlay_panels(frame):
    out = frame.copy()
    overlay = out.copy()

    top_h = int(110 * SCALE)
    bottom_h = int(65 * SCALE)

    cv2.rectangle(overlay, (0, 0), (out.shape[1], top_h), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, out.shape[0] - bottom_h), (out.shape[1], out.shape[0]), (0, 0, 0), -1)

    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    return out


def add_info_overlay(frame, animal_name, subtitle, idx, total, seg_progress):
    out = overlay_panels(frame)

    draw_text(out, animal_name, (int(40 * SCALE), int(45 * SCALE)),
              scale=1.15, color=(255, 255, 255), thickness=3)

    draw_text(out, subtitle, (int(40 * SCALE), int(85 * SCALE)),
              scale=0.72, color=(230, 230, 230), thickness=2)

    draw_text(out, f"Vision {idx}/{total}",
              (int(40 * SCALE), H - int(25 * SCALE)),
              scale=0.75, color=(255, 255, 255), thickness=2)

    draw_text(out, "Approximate educational simulation",
              (W - int(430 * SCALE), H - int(25 * SCALE)),
              scale=0.62, color=(220, 220, 220), thickness=2)

    # progress bar
    bar_x0 = int(250 * SCALE)
    bar_y0 = H - int(42 * SCALE)
    bar_w = W - int(340 * SCALE)
    bar_h = int(18 * SCALE)

    cv2.rectangle(out, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (70, 70, 70), -1)
    cv2.rectangle(out, (bar_x0, bar_y0),
                  (bar_x0 + int(bar_w * np.clip(seg_progress, 0, 1)), bar_y0 + bar_h),
                  (0, 220, 255), -1)
    cv2.rectangle(out, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (255, 255, 255), 1)

    return out


# =========================================================
# LOAD YOUR IMAGE
# =========================================================

def load_my_image(path, target_w=W, target_h=H):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nCould not find image:\n{path}\n\n"
            "Please check IMAGE_PATH near the top of the script.\n"
            "Example:\n"
            r'IMAGE_PATH = r"C:\Users\Morteza\Desktop\my_image.jpg"'
        )

    img = cv2.imread(path)

    if img is None:
        raise ValueError(
            f"\nOpenCV could not read this image:\n{path}\n\n"
            "Make sure it is a valid JPG/PNG file."
        )

    h, w = img.shape[:2]

    target_aspect = target_w / target_h
    img_aspect = w / h

    # Center crop to fill the screen without distortion
    if img_aspect > target_aspect:
        new_w = int(h * target_aspect)
        x0 = (w - new_w) // 2
        img = img[:, x0:x0 + new_w]
    else:
        new_h = int(w / target_aspect)
        y0 = (h - new_h) // 2
        img = img[y0:y0 + new_h, :]

    img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return img


# =========================================================
# IMAGE PROCESSING HELPERS
# =========================================================

def clip_u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def adjust_saturation(img_bgr, factor=1.0):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= factor
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def adjust_brightness_contrast(img, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def sharpen(img, amount=1.0):
    blurred = cv2.GaussianBlur(img, (0, 0), 2.0)
    sharp = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return clip_u8(sharp)


def apply_rgb_matrix(img_bgr, M):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = rgb @ M.T
    out = np.clip(out, 0, 1)
    out = (out * 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# =========================================================
# COLOR VISION APPROXIMATIONS
# =========================================================

def deuteranopia_like(img_bgr):
    """
    Red-green limited vision approximation.
    Useful as a simplified dog/deer/cat-style color transform.
    """
    M = np.array([
        [0.625, 0.375, 0.000],
        [0.700, 0.300, 0.000],
        [0.000, 0.300, 0.700]
    ], dtype=np.float32)

    return apply_rgb_matrix(img_bgr, M)


def protanopia_like(img_bgr):
    """
    Another red-sensitive-cone-limited approximation.
    """
    M = np.array([
        [0.567, 0.433, 0.000],
        [0.558, 0.442, 0.000],
        [0.000, 0.242, 0.758]
    ], dtype=np.float32)

    return apply_rgb_matrix(img_bgr, M)


def pseudo_uv_view(img_bgr):
    """
    Stylized UV-like mapping from normal RGB.
    This is NOT true UV imaging because normal JPG images do not contain UV.
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    R = rgb[..., 0]
    G = rgb[..., 1]
    B = rgb[..., 2]

    pseudo_uv = np.clip(0.65 * B + 0.35 * (1.0 - R), 0, 1)

    newR = pseudo_uv
    newG = np.clip(0.75 * G + 0.25 * pseudo_uv, 0, 1)
    newB = np.clip(0.85 * B + 0.15 * G, 0, 1)

    out = np.dstack([newR, newG, newB])
    out = (out * 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    out = adjust_saturation(out, 1.35)
    out = sharpen(out, 0.4)

    return out


def vivid_bird_view(img_bgr):
    """
    Stylized bird/tetrachromatic-like color enhancement.
    True bird vision would require UV/spectral data.
    """
    out = adjust_saturation(img_bgr, 1.75)
    out = adjust_brightness_contrast(out, alpha=1.08, beta=8)
    out = sharpen(out, 1.0)
    return out


def butterfly_view(img_bgr):
    """
    Highly stylized multi-channel color view.
    """
    out = pseudo_uv_view(img_bgr)
    out = adjust_saturation(out, 1.60)
    out = adjust_brightness_contrast(out, alpha=1.08, beta=12)
    out = sharpen(out, 0.8)
    return out


def snake_thermal_view(img_bgr):
    """
    Thermal-style visualization from brightness.
    This is NOT real thermal imaging because JPG images do not contain heat data.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    out = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return out


def underwater_fish_view(img_bgr):
    """
    Blue-green underwater/fish-like stylization.
    """
    img = img_bgr.astype(np.float32)

    b, g, r = cv2.split(img)

    b *= 1.25
    g *= 1.10
    r *= 0.55

    out = cv2.merge([b, g, r])
    out = clip_u8(out)

    out = adjust_saturation(out, 0.90)
    out = cv2.GaussianBlur(out, (3, 3), 0)

    return out


def compound_eye_view(img_bgr, cell=28):
    """
    Compound-eye mosaic approximation.
    """
    h, w = img_bgr.shape[:2]
    out = np.zeros_like(img_bgr)

    cell = max(10, int(cell * SCALE))
    radius = max(5, int(cell * 0.45))
    y_step = max(8, int(cell * 0.86))

    row = 0

    for y in range(radius, h - radius, y_step):
        x_offset = 0 if row % 2 == 0 else cell // 2

        for x in range(radius + x_offset, w - radius, cell):
            x0 = max(0, x - radius)
            x1 = min(w, x + radius)
            y0 = max(0, y - radius)
            y1 = min(h, y + radius)

            patch = img_bgr[y0:y1, x0:x1]
            color = patch.mean(axis=(0, 1)).astype(np.uint8).tolist()

            cv2.circle(out, (x, y), radius, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (x, y), radius, (20, 20, 20), 1, lineType=cv2.LINE_AA)

        row += 1

    out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


# =========================================================
# ANIMAL VISION MODES
# =========================================================

def human_view(img):
    return img.copy()


def dog_view(img):
    out = deuteranopia_like(img)
    out = adjust_saturation(out, 0.85)
    out = cv2.GaussianBlur(out, (5, 5), 0)
    return out


def cat_view(img):
    out = deuteranopia_like(img)
    out = adjust_saturation(out, 0.70)
    out = cv2.GaussianBlur(out, (9, 9), 0)
    out = adjust_brightness_contrast(out, alpha=0.95, beta=18)
    return out


def horse_view(img):
    out = protanopia_like(img)
    out = adjust_saturation(out, 0.90)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def deer_view(img):
    out = deuteranopia_like(img)

    b, g, r = cv2.split(out.astype(np.float32))
    b *= 1.12
    g *= 1.05

    out = cv2.merge([
        np.clip(b, 0, 255),
        np.clip(g, 0, 255),
        np.clip(r, 0, 255)
    ]).astype(np.uint8)

    out = adjust_saturation(out, 0.85)
    return out


def bee_view(img):
    return pseudo_uv_view(img)


def bird_view(img):
    return vivid_bird_view(img)


def butterfly_mode(img):
    return butterfly_view(img)


def snake_view(img):
    return snake_thermal_view(img)


def fish_view(img):
    return underwater_fish_view(img)


def fly_view(img):
    return compound_eye_view(img, cell=28)


# =========================================================
# TITLE FRAME
# =========================================================

def create_title_frame(scene):
    bg = cv2.GaussianBlur(scene, (0, 0), 12)
    dark = np.zeros_like(bg)

    title = cv2.addWeighted(bg, 0.35, dark, 0.65, 0)

    draw_text(
        title,
        "Different Animals' Vision Simulation",
        (W // 2, H // 2 - int(50 * SCALE)),
        scale=1.35,
        color=(255, 255, 255),
        thickness=3,
        center=True
    )

    draw_text(
        title,
        "Approximate educational simulation from a normal JPG image",
        (W // 2, H // 2 + int(25 * SCALE)),
        scale=0.72,
        color=(230, 230, 230),
        thickness=2,
        center=True
    )

    draw_text(
        title,
        "Press ESC or Q to quit early",
        (W // 2, H // 2 + int(90 * SCALE)),
        scale=0.65,
        color=(200, 200, 200),
        thickness=2,
        center=True
    )

    return title


# =========================================================
# DISPLAY FUNCTIONS
# =========================================================

def show_intro(window_name, frame, duration=INTRO_DURATION, fps=FPS):
    start = time.perf_counter()
    delay = max(1, int(1000 / fps))

    while time.perf_counter() - start < duration:
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(delay) & 0xFF
        if key == 27 or key == ord("q"):
            return False

    return True


def show_segment(window_name, frame, animal_name, subtitle, idx, total,
                 duration=ANIMAL_DURATION, fps=FPS):

    start = time.perf_counter()
    delay = max(1, int(1000 / fps))

    while True:
        elapsed = time.perf_counter() - start

        if elapsed >= duration:
            break

        progress = elapsed / duration

        display = add_info_overlay(
            frame=frame,
            animal_name=animal_name,
            subtitle=subtitle,
            idx=idx,
            total=total,
            seg_progress=progress
        )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(delay) & 0xFF
        if key == 27 or key == ord("q"):
            return False

    return True


# =========================================================
# MAIN
# =========================================================

def main():
    print("Loading image...")
    scene = load_my_image(IMAGE_PATH)

    print("Preparing animal vision simulations...")

    animals = [
        (
            "Human",
            human_view(scene),
            "Reference view"
        ),
        (
            "Dog",
            dog_view(scene),
            "Red-green limited vision approximation"
        ),
        (
            "Cat",
            cat_view(scene),
            "Reduced color, softer detail, stronger low-light feel"
        ),
        (
            "Horse",
            horse_view(scene),
            "Dichromatic-style color approximation"
        ),
        (
            "Deer",
            deer_view(scene),
            "Limited red-green discrimination approximation"
        ),
        (
            "Bee",
            bee_view(scene),
            "Pseudo UV-blue-green style approximation"
        ),
        (
            "Bird",
            bird_view(scene),
            "Enhanced color-rich tetrachromatic-style approximation"
        ),
        (
            "Butterfly",
            butterfly_mode(scene),
            "Highly stylized multi-channel color view"
        ),
        (
            "Snake",
            snake_view(scene),
            "Thermal-style visualization"
        ),
        (
            "Fly",
            fly_view(scene),
            "Compound-eye mosaic approximation"
        ),
    ]

    title_frame = create_title_frame(scene)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Make the window fill the screen
    cv2.moveWindow(WINDOW_NAME, 0, 0)
    cv2.resizeWindow(WINDOW_NAME, W, H)

    # Try true fullscreen
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        pass

    print("Starting simulation...")
    print("Press ESC or Q to quit early.")

    keep_going = show_intro(WINDOW_NAME, title_frame, duration=INTRO_DURATION, fps=FPS)

    if keep_going:
        total = len(animals)

        for i, (name, frame, subtitle) in enumerate(animals, start=1):
            keep_going = show_segment(
                WINDOW_NAME,
                frame,
                name,
                subtitle,
                i,
                total,
                duration=ANIMAL_DURATION,
                fps=FPS
            )

            if not keep_going:
                break

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()