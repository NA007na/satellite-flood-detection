"""Create one FAKE radar image so the code can run before any download.

Its scores say nothing about real performance. Never report them.
"""
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

from shared import config


def build(seed=0, size=512):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    river = np.abs(y - (260 + 60 * np.sin(x / 70))) < 16
    bumps = gaussian_filter(rng.normal(size=(size, size)), 28)
    flood = (bumps > 0.6 * bumps.std()) & (np.abs(y - 260) < 150)
    water = river | flood

    land_db = -8 + 2 * gaussian_filter(rng.normal(size=(size, size)), 12) * 40
    vv = np.where(water, -19.0, land_db)
    vv[(x > 390) & (x < 450) & (y > 40) & (y < 90)] = -18      # dark dry land
    vv[water & (x > 60) & (x < 150)] = -12                     # windy, rough water
    speckle = rng.gamma(4, 1 / 4, size=(2, size, size))        # radar graininess
    vh = vv - 7 + 10 * np.log10(speckle[1])
    vv = vv + 10 * np.log10(speckle[0])

    label = water.astype("int16")
    vv[:, :12] = vh[:, :12] = np.nan                           # missing strip
    label[:, :12] = -1
    return vv.astype("float32"), vh.astype("float32"), label


def save(path, bands):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = bands[0].shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w,
                       count=len(bands), dtype=bands[0].dtype, crs="EPSG:4326",
                       transform=from_origin(0, 0, 0.0001, 0.0001)) as f:
        for i, band in enumerate(bands, 1):
            f.write(band, i)


if __name__ == "__main__":
    vv, vh, label = build()
    save(config.PRACTICE_DIR / "S1Hand" / "Practice_1_S1Hand.tif", [vv, vh])
    save(config.PRACTICE_DIR / "LabelHand" / "Practice_1_LabelHand.tif", [label])
    print(f"Practice image saved in {config.PRACTICE_DIR}")
