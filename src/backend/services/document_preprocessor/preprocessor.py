"""
DocumentPreprocessor
====================

Prepares a raw cheque scan or photo for downstream embedding and OCR by
running a three-stage pipeline:

    Raw image
        │
        ▼  Stage 1 – extract_document()
    Document crop (perspective-corrected)
        │
        ▼  Stage 2 – deskew()
    Skew-corrected image
        │
        ▼  Stage 3 – correct_orientation()
    Upright, axis-aligned cheque image
        │
        ▼  → saved via StorageBackend, fed to Siamese + OCR

Why preprocessing improves OCR accuracy
----------------------------------------
1. Background removal   – eliminates noise from desk/hands/shadows that
                            confuse edge-based text detection.
2. Perspective warp     – corrects keystoning from handheld camera angles;
                            parallel cheque lines become truly parallel.
3. Deskew               – even a 2° tilt causes Tesseract's line-segmenter
                            to misalign rows; straightening lifts word accuracy.
4. Orientation fix      – a 90°-rotated cheque will OCR gibberish; fixing it
                            first makes every downstream step deterministic.

All methods are designed to be individually unit-testable and work on
numpy arrays (OpenCV convention) for zero-copy interoperability.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ─── Result container ────────────────────────────────────────────────────────

@dataclass
class PreprocessResult:
    """
    Carries the preprocessed image and audit metadata for every pipeline step.

    Attributes:
        image:              Final preprocessed PIL image (RGB).
        original_size:      (width, height) of the raw input.
        processed_size:     (width, height) of the output image.
        document_found:     Whether a 4-point document contour was detected.
        skew_angle_deg:     Skew angle that was corrected (degrees).
        orientation_delta:  Additional clockwise rotation applied (0 / 90 / 180 / 270).
        fallback_used:      True when any stage fell back to a safe default.
        steps:              Human-readable log of each pipeline step.
    """
    image: Image.Image
    original_size: tuple[int, int] = (0, 0)
    processed_size: tuple[int, int] = (0, 0)
    document_found: bool = False
    skew_angle_deg: float = 0.0
    orientation_delta: int = 0
    fallback_used: bool = False
    steps: list[str] = field(default_factory=list)


# ─── Core class ──────────────────────────────────────────────────────────────

class DocumentPreprocessor:
    """
    Stateless document-preprocessing pipeline.

    All public methods accept and return numpy uint8 BGR arrays so they
    compose cleanly and can be tested independently.  The top-level
    ``process()`` method converts to/from PIL for caller convenience.

    Parameters
    ----------
    min_doc_area_ratio : float
        Minimum fraction of the image area that a detected contour must
        cover to be considered a cheque document (default 0.15).
    max_skew_deg : float
        Maximum |skew angle| to attempt correction; larger values are
        treated as orientation errors (default 45.0).
    gaussian_blur_k : int
        Kernel size for the Gaussian blur used before edge detection; must
        be odd (default 5).
    canny_low, canny_high : int
        Thresholds for the Canny edge detector (default 30 / 100).
    enable_osd : bool
        Use Tesseract OSD for orientation detection when available; falls
        back to aspect-ratio heuristic on ImportError (default True).
    """

    def __init__(
        self,
        min_doc_area_ratio: float = 0.15,
        max_skew_deg: float = 45.0,
        gaussian_blur_k: int = 5,
        canny_low: int = 30,
        canny_high: int = 100,
        enable_osd: bool = True,
    ) -> None:
        self.min_doc_area_ratio = min_doc_area_ratio
        self.max_skew_deg = max_skew_deg
        self.gaussian_blur_k = gaussian_blur_k
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.enable_osd = enable_osd

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def process(self, image: Image.Image) -> PreprocessResult:
        """
        Run the full preprocessing pipeline on a PIL image.

        Returns a PreprocessResult whose ``.image`` field is the cleaned,
        upright cheque ready for embedding generation and OCR.

        The returned image is always RGB and will have reasonable dimensions
        (the original image is returned on catastrophic failure).
        """
        result = PreprocessResult(image=image, original_size=image.size)
        bgr = _pil_to_bgr(image)

        # ── Stage 1: document extraction ──────────────────────────────────────
        try:
            bgr, found = self.extract_document(bgr)
            result.document_found = found
            tag = "contour+perspective" if found else "fallback (full frame)"
            result.steps.append(f"[1] Document extraction: {tag}")
            logger.info(f"[Preprocessor] Stage 1 – extraction: {tag}")
        except Exception as exc:  # pragma: no cover
            logger.error(f"[Preprocessor] Stage 1 failed: {exc}", exc_info=True)
            result.fallback_used = True
            result.steps.append(f"[1] Document extraction: ERROR – {exc}")

        # ── Stage 2: deskew ───────────────────────────────────────────────────
        try:
            bgr, angle = self.deskew(bgr)
            result.skew_angle_deg = angle
            result.steps.append(f"[2] Deskew: corrected {angle:+.2f}°")
            logger.info(f"[Preprocessor] Stage 2 – deskew: {angle:+.2f}°")
        except Exception as exc:  # pragma: no cover
            logger.error(f"[Preprocessor] Stage 2 failed: {exc}", exc_info=True)
            result.fallback_used = True
            result.steps.append(f"[2] Deskew: ERROR – {exc}")

        # ── Stage 3: orientation correction ───────────────────────────────────
        try:
            bgr, delta = self.correct_orientation(bgr)
            result.orientation_delta = delta
            result.steps.append(f"[3] Orientation: rotated {delta}°")
            logger.info(f"[Preprocessor] Stage 3 – orientation: {delta}°")
        except Exception as exc:  # pragma: no cover
            logger.error(f"[Preprocessor] Stage 3 failed: {exc}", exc_info=True)
            result.fallback_used = True
            result.steps.append(f"[3] Orientation: ERROR – {exc}")

        result.image = _bgr_to_pil(bgr)
        result.processed_size = result.image.size
        logger.info(
            f"[Preprocessor] Complete – "
            f"{result.original_size} → {result.processed_size} | "
            f"steps: {result.steps}"
        )
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 1 – Document detection & perspective transform
    # ──────────────────────────────────────────────────────────────────────────

    def extract_document(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """
        Detect the largest rectangular document in the frame and return a
        de-perspectived crop.

        Algorithm:
            1. Grayscale + Gaussian blur   – suppress sensor noise
            2. Canny edges                 – highlight document boundary
            3. Dilate edges                – close small gaps in the border
            4. Find external contours      – candidate document outlines
            5. Approximate to polygon      – select quadrilaterals
            6. Pick the largest quadrilateral covering ≥ min_doc_area_ratio
            7. Four-point perspective warp to a rectangle

        Returns
        -------
        (warped_bgr, True)  if a document was successfully isolated
        (original_bgr, False) if no suitable contour was found (fallback)
        """
        h, w = bgr.shape[:2]
        image_area = h * w

        # ── Pre-processing for edge detection ──────────────────────────────────
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(
            gray, (self.gaussian_blur_k, self.gaussian_blur_k), 0
        )
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)

        # Dilate to close gaps in the document border
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=1)

        # ── Contour detection ──────────────────────────────────────────────────
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            logger.debug("[extract_document] No contours found; using full frame")
            return bgr, False

        # Sort descending by area
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        # ── Find the best quadrilateral ────────────────────────────────────────
        doc_contour: Optional[np.ndarray] = None
        for cnt in contours[:8]:  # Only examine the 8 largest
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area / image_area >= self.min_doc_area_ratio:
                    doc_contour = approx
                    logger.debug(
                        f"[extract_document] Found quad, area ratio="
                        f"{area/image_area:.3f}"
                    )
                    break

        if doc_contour is None:
            logger.warning(
                "[extract_document] No qualifying quadrilateral found; "
                "using full-frame fallback"
            )
            return bgr, False

        # ── Perspective warp ───────────────────────────────────────────────────
        warped = _four_point_transform(bgr, doc_contour.reshape(4, 2))
        return warped, True

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2 – Deskew
    # ──────────────────────────────────────────────────────────────────────────

    def deskew(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Detect and correct a small in-plane rotation (skew).

        Strategy:
            1. Convert to grayscale and binarize (Otsu threshold)
            2. Detect all line segments via Probabilistic Hough Transform
            3. Compute the median angle of near-horizontal lines
            4. If the angle is within ``max_skew_deg``, rotate the image to
                cancel the skew (white-padded background)

        Falls back to 0° correction if no lines are detected.

        Returns
        -------
        (corrected_bgr, angle_degrees_applied)
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )

        # Hough on edges for robustness
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=80,
            minLineLength=bgr.shape[1] // 6,
            maxLineGap=20,
        )

        if lines is None:
            logger.debug("[deskew] No Hough lines detected; skipping")
            return bgr, 0.0

        # Collect angles of near-horizontal segments only
        angles: list[float] = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 != x1:
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                # Keep only lines within ±max_skew_deg of horizontal
                if abs(angle) <= self.max_skew_deg:
                    angles.append(angle)

        if not angles:
            logger.debug("[deskew] No near-horizontal lines found; skipping")
            return bgr, 0.0

        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.1:
            return bgr, 0.0  # Negligible; skip rotation

        logger.debug(f"[deskew] Correcting {median_angle:.2f}°")
        rotated = _rotate_image(bgr, -median_angle, background=(255, 255, 255))
        return rotated, median_angle

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 3 – Orientation correction
    # ──────────────────────────────────────────────────────────────────────────

    def correct_orientation(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """
        Detect and fix 90° / 180° / 270° rotations.

        Strategy (in priority order):
            A. Tesseract OSD (Orientation and Script Detection)
                – most accurate when text is present
            B. Aspect-ratio heuristic
                – cheques are landscape (width > height); rotate if portrait

        Returns
        -------
        (corrected_bgr, degrees_rotated_clockwise)
        """
        # ── Strategy A: Tesseract OSD ──────────────────────────────────────────
        if self.enable_osd:
            bgr, delta = self._osd_orientation(bgr)
            if delta != 0:
                return bgr, delta
            # delta == 0 could mean "already upright" or "OSD failed"

        # ── Strategy B: Aspect-ratio heuristic ────────────────────────────────
        h, w = bgr.shape[:2]
        if h > w:
            # Portrait – most cheques are landscape; rotate 90° CW
            logger.debug("[correct_orientation] Portrait detected; rotating 90° CW")
            rotated = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            return rotated, 90

        return bgr, 0

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _osd_orientation(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """
        Use Tesseract OSD to detect orientation.
        Returns (image, 0) on any failure so the caller falls through to
        the aspect-ratio heuristic.
        """
        try:
            import pytesseract #type: ignore[import]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            osd = pytesseract.image_to_osd(pil, output_type=pytesseract.Output.DICT)
            rotate_needed = int(osd.get("rotate", 0))

            if rotate_needed == 0:
                return bgr, 0

            logger.debug(
                f"[correct_orientation] OSD says rotate {rotate_needed}°"
            )
            # cv2 rotates CW; OSD reports CCW needed – negate
            delta = rotate_needed % 360
            rotated = _rotate_n90(bgr, delta)
            return rotated, delta

        except Exception as exc:
            logger.debug(
                f"[correct_orientation] OSD unavailable ({exc}); "
                "falling through to heuristic"
            )
            return bgr, 0


# ─── Private utilities ───────────────────────────────────────────────────────

def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to OpenCV BGR uint8 array."""
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR array to PIL RGB image."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order four (x, y) points as: top-left, top-right, bottom-right, bottom-left.
    Needed for a consistent perspective warp.
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]     # top-left     (smallest x+y)
    rect[2] = pts[np.argmax(s)]     # bottom-right (largest x+y)
    rect[1] = pts[np.argmin(diff)]  # top-right    (smallest x-y)
    rect[3] = pts[np.argmax(diff)]  # bottom-left  (largest x-y)
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply a perspective warp that maps the four given corner points to a
    straight rectangular crop.

    The output width and height are derived from the maximum edge lengths of
    the source quadrilateral so that no information is lost.
    """
    rect = _order_points(pts.astype(np.float32))
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(int(height_a), int(height_b))

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_w, max_h))
    return warped


def _rotate_image(
    image: np.ndarray,
    angle_deg: float,
    background: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    Rotate ``image`` by ``angle_deg`` degrees (positive = counter-clockwise)
    around its centre.  The output canvas expands to fit the rotated content;
    vacant areas are filled with ``background``.
    """
    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])

    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)

    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(
        image, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=background,
    )
    return rotated


def _rotate_n90(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate by a multiple of 90° using lossless cv2.rotate."""
    mapping = {
        90:  cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    code = mapping.get(degrees % 360)
    if code is None:
        return image
    return cv2.rotate(image, code)