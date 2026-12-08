"""All tunable settings for CAMPUS ID."""
from pathlib import Path

APP_NAME = "CAMPUS ID"
ADMIN_PIN = "172007"          # asked before opening Manage Students
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "campus_id.db"
KEY_PATH = BASE_DIR / "database" / "campus_id.key"
INDEX_PATH = BASE_DIR / "database" / "face_index.bin"     # encrypted cache of the search index
ASSETS_DIR = BASE_DIR / "assets"
VOICE_DIR = BASE_DIR / "Voice Line"

# InsightFace looks for <MODEL_ROOT>/models/<MODEL_NAME>/*.onnx
MODEL_ROOT = BASE_DIR
MODEL_NAME = "buffalo_l"
MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")  # detector + ArcFace recognizer
DET_SIZE = (640, 640)
EMBEDDING_DIM = 512

CAMERA_INDEX = 0
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
UI_FPS = 24                       # preview refresh cap (frames are still captured at full rate)
ANALYSIS_INTERVAL_ACTIVE_S = 0.10  # at most ~10 analyses/s while a face is in view
ANALYSIS_INTERVAL_IDLE_S = 0.25    # at most ~4 analyses/s while nobody is there
IDLE_FRAME_DIFF = 1.0              # mean abs. difference (0-255, 64x36 gray) below which an
                                   # unchanged empty scene is not re-analysed

# --- Guide (oval) geometry, as a fraction of the frame HEIGHT; centred in the frame ---
GUIDE_RY = 0.40
GUIDE_RX = 0.31

# --- Recognition (cosine similarity of L2-normalised embeddings) ---
MATCH_THRESHOLD = 0.45      # best score must reach this to count as a match
MATCH_MARGIN = 0.08         # ...and beat the runner-up student by this much
UNKNOWN_BELOW = 0.35        # best score below this is a clear "unknown"
                            # (between UNKNOWN_BELOW and MATCH_THRESHOLD = uncertain)
KEEP_THRESHOLD = 0.40       # a face this similar to the student already on screen is "the same person"
UNKNOWN_SAME_FACE = 0.60    # similarity at which an unknown face is "the same unknown face"
VERIFY_FRAMES = 5           # consecutive usable frames that must agree
ABSENCE_RESET_S = 1.5       # face must leave this long before it can be announced again
SEARCH_TOP_K = 4            # rows kept by the index search (a student owns at most 3 rows)
# Look-alikes: when a face ALSO resembles a second registered student (runner-up >= LOOKALIKE_RUNNER_UP),
# the evidence required to name either of them is raised to the STRICT values.
LOOKALIKE_RUNNER_UP = 0.30
STRICT_MATCH_THRESHOLD = 0.55
STRICT_MATCH_MARGIN = 0.12

# --- Face quality (identification) ---
MIN_DET_SCORE = 0.70
MIN_FACE_PX = 100           # smallest face side, in frame pixels
FACE_H_FRAC = (0.40, 0.95)  # face height / guide height
INSIDE_TOL_IDENTIFY = 1.20  # face-box corners must lie within the guide ellipse scaled by this
MAX_YAW_IDENTIFY = 45.0     # degrees; side templates exist, so identification tolerates turns
MAX_ROLL_DEG = 20.0
MIN_SHARPNESS = 25.0        # variance of Laplacian on the 112x112 face crop
BRIGHTNESS_RANGE = (45, 215)
MIN_CONTRAST = 18.0
MIN_EYE_BAND_RATIO = 0.45   # eye-region / cheek brightness; below this = dark glasses (0 disables)

# --- Head pose (from the 5 landmarks) ---
POSE_NOSE_K = 0.45          # nose protrusion / eye distance; yaw = atan(offset / (k * eye_dist))

# --- Enrolment ---
POSES = ("front", "left", "right")
POSE_SAMPLES = 4            # samples captured per pose
ENROLL_MIN_DET_SCORE = 0.78
INSIDE_TOL_ENROLL = 1.0
ENROLL_FACE_H_FRAC = (0.50, 0.85)
FRONT_YAW_MAX = 12.0
SIDE_YAW_RANGE = (20.0, 50.0)
ENROLL_MAX_ROLL = 15.0
FRONT_PITCH_RANGE = (0.40, 0.85)   # nose position between eyes (0) and mouth (1)
STABLE_FRAMES = 3           # consecutive valid, steady frames before a sample is taken
STABLE_SHIFT = 0.06         # max centre movement between frames, as a fraction of face height
STABLE_SIZE = 0.08          # max relative size change between frames
STABLE_YAW_DEG = 6.0
SAMPLE_INTERVAL_S = 0.4
SAME_PERSON_WITHIN_POSE = 0.50   # sample vs the centroid of its own pose
SAME_PERSON_ACROSS_POSE = 0.30   # sample vs the front centroid (head turns lower similarity)
SWAP_RESET_AFTER = 4        # rejected "different person" frames in a row that restart the scan

# --- UI timing ---
RESULT_DISPLAY_MS = 3000
UNKNOWN_DISPLAY_MS = 2000
SEARCH_DEBOUNCE_MS = 250
MANAGE_LIST_LIMIT = 200

# --- Voice lines: event -> actual file in VOICE_DIR. Events without a recording are shown on screen. ---
VOICE_FILES = {
    "verified": "Welcome Back.mp3",
    "unknown": "Please Try Again.mp3",
    "try_again": "Please Try Again.mp3",
    "multiple_faces": "Please Step Aside.mp3",
    "hold_still": "Please Hold Still.mp3",
    "remove_glasses": "Please Remove Your Glasses.mp3",
    "remove_hat": "Please Remove Your Hat.mp3",
}
# event -> (priority, cooldown seconds). A higher priority replaces what is playing; lower is dropped.
VOICE_RULES = {
    "verified": (3, 0.0),
    "unknown": (2, 8.0),
    "try_again": (2, 5.0),
    "multiple_faces": (2, 8.0),
    "remove_glasses": (2, 10.0),
    "remove_hat": (2, 10.0),
    "hold_still": (1, 6.0),
}
