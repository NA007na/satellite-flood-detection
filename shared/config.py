"""All project settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "sen1floods11"
PRACTICE_DIR = ROOT / "data" / "practice"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "model"

# ---- Image -----------------------------------------------------------
IMAGE = 512                    # image is 512 x 512 pixels
PATCH = 32                     # cut into 32 x 32 patches
GRID = IMAGE // PATCH          # 16 x 16 = 256 patches
DB_LOW = (-30.0, -35.0)        # VV and VH are stored as 8-bit numbers
DB_RANGE = 30.0                # covering 30 dB above these values

# ---- Part 1: quick onboard water detector ----------------------------
SMOOTH_SIZE = 5
THRESHOLD_MIN_DB = -20.0
THRESHOLD_MAX_DB = -13.0

# ---- Patch codec: each patch can be sent at 6 sharpness levels --------
SIZES = (1, 2, 4, 8, 16, 32)   # level 0 = one grey square ... 5 = full detail
BASE_BITS = 6                  # bits per number in level 0
DETAIL_BITS = 4                # bits per number in levels 1 to 5
DETAIL_STEP = 7.0              # rounding step for the detail numbers

# ---- Part 2: priority --------------------------------------------------
TEXTURE_WEIGHT = 3e-4          # small share given to general image texture

# ---- Part 3: packets and radio link ------------------------------------
PAYLOAD_BITS = 512             # useful bits in one packet
HEADER_BITS = 64               # image id 12, packet number 10, first patch level
                               # 11, its position 9, error check 16, spare 6
CODE_RATE = 0.5                # LDPC
RICIAN_K = 0.1                 # same fading setting as the base paper
