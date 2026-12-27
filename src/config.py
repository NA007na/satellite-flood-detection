"""Central paths and settings for the prototype."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STURM_S1 = ROOT / 'dataset' / 'external_sturm' / 'extracted' / 'Dataset' / 'Sentinel1'
STURM_META = ROOT / 'dataset' / 'external_sturm' / 'extracted' / 'Dataset' / 'Sentinel1_metadata.csv'
SPLIT_FILE = ROOT / 'configs' / 'split_v2.json'

OUT = ROOT / 'outputs'
CACHE = OUT / 'cache'
MODELS = OUT / 'models'
RESULTS = OUT / 'results'
NS3_IO = OUT / 'ns3_io'
for _d in (CACHE, MODELS, RESULTS, NS3_IO):
    _d.mkdir(parents=True, exist_ok=True)

TILE = 128
PIXEL_M = 10.0
SEED = 42

# Binary target follows the official STURM-Flood code: mask > 0 -> water.
# 99 (GDAL nodata tag) -> ignore; none observed in the data.
IGNORE_VALUE = 99
IGNORE_INDEX = 255

# NS-3 VM access (VirtualBox NAT port-forward 127.0.0.1:2222 -> guest:22)
NS3_SSH_HOST = '127.0.0.1'
NS3_SSH_PORT = 2222
NS3_SSH_USER = ''    # set via env FAPPT_NS3_USER
NS3_SSH_KEY = Path.home() / '.ssh' / 'fappt_ns3'
NS3_DIR = 'ns-allinone-3.45/ns-3.45'  # override via env FAPPT_NS3_DIR
