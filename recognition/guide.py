"""The oval face guide, in frame coordinates. The same geometry draws it and judges faces."""
import config


def guide_ellipse(frame_w: int, frame_h: int):
    """(cx, cy, rx, ry) in pixels."""
    return frame_w / 2, frame_h / 2, config.GUIDE_RX * frame_h, config.GUIDE_RY * frame_h


def corners_inside_guide(bbox, frame_w, frame_h, tol=1.0) -> bool:
    """True if all four corners of the face box lie inside the guide ellipse scaled by tol."""
    cx, cy, rx, ry = guide_ellipse(frame_w, frame_h)
    x1, y1, x2, y2 = bbox
    return all(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= tol * tol
               for x in (x1, x2) for y in (y1, y2))


def face_height_frac(bbox, frame_h) -> float:
    """Face height relative to the guide height."""
    return (bbox[3] - bbox[1]) / (2 * config.GUIDE_RY * frame_h)
