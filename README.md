# Priority-based transmission of satellite flood images

When a satellite can't send a whole radar image, which parts should it send first? This project scores every patch of the image, sends the most useful ones first, and protects them better when the link is weak. A U-Net on the ground then maps the water from whatever arrived.

![Water maps from both methods at 0, 8 and 16 dB](docs/comparison.png)

*One test image, `Paraguay_1029191`, chosen because its river is easy to see. Each map is the run closest to the average of 20.*

## How it works

1. **Find likely water.** A quick detector on the satellite smooths the radar image and picks a brightness cut-off (Otsu).
2. **Score the patches.** The image is split into 256 patches. Each gets a score for how much would be lost by sending it blurry, and is sent at one of 6 sharpness levels.
3. **Send by priority.** The satellite tries different mixes of 16-QAM, QPSK and repeated QPSK, and keeps the one expected to deliver the most value at the current link quality.
4. **Map the water.** The ground U-Net is trained on images of mixed sharpness, and its map is scored against hand-drawn labels.

## Results

IoU on 90 test images, with 10,923 radio symbols per image:

| Link | Priority protocol | Equal share, 16-QAM | Equal share, our protection | JPEG 2000 |
|---|---|---|---|---|
| 0 dB | **0.520** | 0.064 | **0.520** | 0.025 |
| 8 dB | **0.569** | 0.524 | 0.566 | 0.385 |
| 16 dB | **0.617** | 0.604 | 0.604 | 0.433 |
| No loss | **0.635** | 0.625 | 0.625 | 0.600 |

"Equal share, 16-QAM" is the base paper's allocation rule, not its neural network. The settings were chosen on validation images only. Every result, with 95% ranges and a separate test on a Bolivian flood never used in training, is in [`results/summary.txt`](results/summary.txt).

- **On a weak link, protection makes the difference.** At 8 dB and below, equal share with the same protection does about as well.
- **On a clean link, priority saves bandwidth.** It scores 0.635 with 10,923 symbols. Equal share needs twice as many to reach 0.634.
- **The scores find shorelines.** The top quarter of patches holds 62% of the true shoreline. Random patches would hold 25%.

## Limits

- The link is simulated. Packet loss comes from simulating an LDPC code, not from radio hardware.
- Scoring by plain image texture works equally well. Texture makes up about 84% of the importance score, so any extra value from the water part is unproven.
- Pixel accuracy on full images is 95.1%, but calling everything land already gives 87.7%. IoU is the fairer measure.
- The labels mark all surface water, including permanent rivers and lakes.
- The U-Net saw fewer JPEG 2000 images in training, which may lower the JPEG 2000 results.

## Run it

```
pip install -r requirements.txt
python download_data.py
python -m demo.pipeline
```

The download is about 160 MB. The last command opens a dashboard that shows each step on a real test image.

To run the tests, or a short version of the experiment:

```
python -m pytest -q
python -m part4_compare.experiment --quick
```

Tests that need the images are skipped until you download them.

## Code

| Folder | What it does |
|---|---|
| `part1_find_water` | Water detector, ground U-Net and its training script |
| `part2_priority` | Patch scores and the 6-level image codec |
| `part3_protocol` | Packets, protection and the fading channel |
| `part4_compare` | The experiment, JPEG 2000 baseline and summary |
| `demo` | The dashboard |
| `model` | Trained U-Net (ONNX), and packet loss tables with the C program behind them |

## Credits

- Data: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), Bonafilia et al., CVPR Workshops 2020.
- Base paper: Liu, Chen and Chen, *Semantic Communication for Intelligent Transmission and Recognition of High-Resolution Satellite Images in Satellite-to-Ground Systems*, Entropy 28(7), 803, 2026.

M.Tech minor project by Nishanth Anand, RV College of Engineering.
