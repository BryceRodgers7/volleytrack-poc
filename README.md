# VolleyTrack POC

A proof-of-concept volleyball tracking system using YOLOv8, ByteTrack, and OpenCV. It fine-tunes a YOLO model on a public volleyball dataset, then tracks the ball in a video file and logs stats (speed, trajectory, hit count) to the console.

## How It Works

```
Video File → OpenCV → YOLOv8n (fine-tuned) → ByteTrack → Stats Engine → Console Output
```

- **YOLOv8n**: Detects the volleyball in each frame (fine-tuned on the "Volleyball Tracker" dataset from Roboflow)
- **ByteTrack**: Maintains a consistent track ID for the ball across frames, even through occlusions
- **Stats Engine**: Estimates speed in pixels/second, detects hits via velocity direction reversal, and logs trajectory

## Prerequisites

- Python 3.9+
- A free [Roboflow](https://roboflow.com) account and API key

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your Roboflow API key

Create a `.env` file in the project root:

```
ROBOFLOW_API_KEY=your_key_here
```

Or export it as an environment variable:

```bash
# Windows (PowerShell)
$env:ROBOFLOW_API_KEY="your_key_here"

# macOS/Linux
export ROBOFLOW_API_KEY="your_key_here"
```

You can find your API key at [app.roboflow.com](https://app.roboflow.com) → Settings → Roboflow API.

### 3. Download the dataset

```bash
python download_dataset.py
```

This downloads the "Volleyball Tracker" dataset (838 images, CC BY 4.0) from Roboflow Universe into a `dataset/` folder.

### 4. Train the model

```bash
python train.py
```

This fine-tunes `yolov8n.pt` for 50 epochs. Training takes roughly:
- ~10–20 minutes with an NVIDIA GPU
- ~1–2 hours on CPU only

The best weights are saved to `runs/detect/volleytrack/weights/best.pt`.

### 5. Track a video

```bash
python track.py --video path/to/match.mp4
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--video` | *(required)* | Path to the input video file |
| `--model` | `runs/detect/volleytrack/weights/best.pt` | Path to trained YOLO weights |
| `--conf` | `0.35` | Detection confidence threshold |
| `--hit-threshold` | `0.5` | Velocity dot-product threshold for hit detection |
| `--verbose` | off | Print per-frame trajectory data |

### Example output

```
Processing: match.mp4 (1280x720 @ 30.0 fps, 4500 frames)

[Frame 0142] Ball detected — speed: 312.4 px/s
[Frame 0143] Ball detected — speed: 298.1 px/s
...
[Frame 0201] HIT detected (velocity reversal)
...

========== VolleyTrack Summary ==========
Video          : match.mp4
Frames tracked : 3821 / 4500
Total hits     : 14
Max speed      : 1842.7 px/s
Avg speed      : 487.3 px/s
=========================================
```

## Notes

- Speed is reported in **pixels per second**. To convert to approximate real-world speed, you would need to calibrate the pixel-to-meter ratio for your specific court setup.
- Hit detection uses velocity direction reversal (negative dot product of consecutive velocity vectors). Tune `--hit-threshold` if you get too many false positives.
- The fine-tuned model only detects volleyballs. For best results, use footage with a clearly visible ball and reasonable lighting.

## Dataset Credit

[Volleyball Tracker by VolleyBallNFT](https://universe.roboflow.com/volleyballnft/volleyball-tracker-vvvdx) — CC BY 4.0
