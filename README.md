# Face Temperature Demo

Small Python demo that detects a face from a webcam and shows a simulated temperature above it.

The temperature is randomly simulated for demonstration purposes. A standard webcam cannot measure body temperature; the displayed values are not medical measurements.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A webcam or video file

## Run

Indoor mode:

```bash
uv run python face_temp.py --mode indoor --mirror
```

Outdoor mode:

```bash
uv run python face_temp.py --mode outdoor --mirror
```

Neutral mode:

```bash
uv run python face_temp.py --mode neutral --mirror
```

## Controls

Press `Q` to close the window.

## Notes

The script uses OpenCV Haar Cascade face detection.
It works fine for a simple demo, but can be unstable with bad lighting, side faces, masks, or low camera quality.

## License

[MIT](LICENSE)
