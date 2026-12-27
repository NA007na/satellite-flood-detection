# Satellite Flood Detection with Semantic Communication

A small U-Net finds floodwater in Sentinel-1 radar images. Instead of sending the raw image to the ground, the system sends a compact flood map, most urgent parts first. It is built for a satellite with little time and bandwidth to send data after a disaster.

![Sample results](docs/samples.png)

*Left to right: radar image, reference flood map, model prediction, and the 32-byte coarse map that is sent first. From test events in Pakistan, France and Ireland. In each event, this is the tile with 20–80% water whose IoU is closest to the median of such tiles.*

## Results

### Flood detection

Tested once on 3,400 tiles from 10 flood events that were not used for training or model selection.

| Detector | IoU | Precision | Recall | F1 | Mean IoU per event |
|---|---|---|---|---|---|
| **U-Net, filtered training data** | 0.626 | **0.834** | 0.716 | 0.770 | **0.485** |
| U-Net, all training data | 0.558 | 0.797 | 0.650 | 0.716 | 0.436 |
| Simple threshold on one radar band | **0.663** | 0.803 | **0.792** | **0.797** | 0.458 |

- **The simple threshold still wins on overall IoU.** The U-Net has higher precision and does better averaged per event, but it misses more water. Improving recall is the main next step.
- **Cleaning the labels helped more than changing the training.** Some reference maps were made days away from the radar image. Dropping training tiles with a gap of 7 days or more raised test IoU from 0.558 to 0.626.
- The U-Net has 482,593 parameters and takes 0.65 ms per tile on an NVIDIA RTX 500 Ada laptop GPU.

### Sending the result to the ground

Flood maps were 333 to 986 times smaller than the raw radar tiles across four test scenes. The full version decodes to exactly the model's mask.

The table shows the share of flood alerts that arrived within a 30-second pass, simulated in ns-3 and averaged over four scenes and two orbits.

| Link speed | Packet loss | Priority protocol | Same data, sent in order | Raw image |
|---|---|---|---|---|
| 16 kbps | 0% | 100% | 48.8% | 0% |
| 16 kbps | 20% | 92.3% | 38.8% | 0% |
| 64 kbps | 10% | 96.4% | 78.7% | 0% |
| 256 kbps | 20% | 100% | 79.1% | 0% |

At 256 kbps and above with no packet loss, both ways of sending the flood map deliver every alert. All results are in [`outputs/results`](outputs/results).

## How it works

1. **Detect.** The U-Net labels each 128 × 128 radar tile (10 m per pixel) as water or not water.
2. **Encode.** Each tile becomes three layers: an 8-byte alert, a 32-byte coarse map and a compressed detail layer.
3. **Prioritise.** The protocol (FAPPT) sends alerts first, picks layers that fit the link, and resends only important packets that were lost.
4. **Decode.** The ground side rebuilds the best map it can from the layers that arrived.

## Data

The model is trained on [STURM-Flood](https://doi.org/10.5281/zenodo.12748983), which pairs Sentinel-1 tiles with flood maps from Copernicus EMS. The dataset is about 4 GB and is not included.

Tiles are split by flood event, so no event appears in both training and testing. Events with overlapping or neighbouring tiles stay in the same split ([`configs/split_v2.json`](configs/split_v2.json)).

## Run it

You need Python 3.11 or later.

```bash
git clone https://github.com/NA007na/satellite-flood-detection.git
cd satellite-flood-detection
pip install -r requirements.txt
python -m pytest          # checks the trained model and the encoder, no dataset needed
```

To reproduce the results, download `Dataset.zip` from Zenodo and extract it so that this file exists: `dataset/external_sturm/extracted/Dataset/Sentinel1_metadata.csv`. Then run:

```bash
python src/prepare_data.py                      # cache the tiles
python src/evaluate.py                          # test the included model
python src/simulate.py --backend python         # simulate the link in Python
```

To train the model again (this overwrites the included one):

```bash
python src/train.py --epochs 25 --max-lag 7 --name liteunet_lag7
```

**ns-3 simulation.** This needs ns-3.45 on a Linux machine reachable over SSH. Set `FAPPT_NS3_USER` and `FAPPT_NS3_DIR`, then run `python src/ns3_bridge.py setup` and `python src/simulate.py --backend ns3`.

**Dashboard.** `dashboard/app.py` is a Streamlit app. It reads saved prediction files that are too large to include here, so it won't run from a fresh clone.

## Limits

- Link speeds, delays and packet loss are assumptions, not measurements from a real satellite. Loss is random, with no bursts or fading.
- In the worst session (16 kbps, 20% loss), only 38% of alerts arrived, because one packet was lost on every attempt.
- Each model was trained once with one random seed, so small differences may be noise.
- The model was not run on satellite hardware.

## Project layout

```
src/         data preparation, model, training, evaluation, encoder, protocol, simulation
configs/     train, validation and test split
ns3/         ns-3 satellite link program
dashboard/   Streamlit dashboard
outputs/     trained model and measured results
tests/       checks that need no dataset
```

## Credits

M.Tech minor project by Nishanth Anand at RV College of Engineering, guided by Dr. Shanta Rangaswamy.

Dataset: Notarangelo, N. M., Wirion, C., & van Winsen, F. (2025). STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery. *Big Earth Data*. https://doi.org/10.1080/20964471.2025.2458714. Published on Zenodo under CC BY 4.0. The sample image is adapted from it and contains modified Copernicus Sentinel data.
