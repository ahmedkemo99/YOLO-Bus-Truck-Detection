# Bus & Truck Detection — YOLO11

Counting and locating buses and trucks in street photos is the first step in
traffic monitoring, fleet tracking, and road-safety analytics. This project
fine-tunes **YOLO11n** on the Open Images bus/truck subset and wraps it in a
small demo that takes an image URL or an uploaded photo and returns the
annotated image with every vehicle boxed and labelled.

![Image URL tab](assets/yolo_gui_url.png)
![Upload image tab](assets/yolo_gui_file.png)

## Results (validation, from the training run)

Trained for **5 epochs** on **12,439** training images and validated on
**2,786** images (3,024 instances):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| Bus   | 0.842 | 0.877 | 0.921 | 0.784 |
| Truck | 0.879 | 0.788 | 0.896 | 0.644 |
| **All** | **0.860** | **0.833** | **0.908** | **0.714** |

Full numbers in [`results/metrics.json`](results/metrics.json), taken from the
validation output saved in the original training notebook.

## How it works

1. **Data** — the Open Images bus/trucks archive is split into
   `dataset/images/{train,val}` and `dataset/labels/{train,val}` using the
   provided `train.txt` / `val.txt` lists, with a `data.yaml` declaring the
   two classes (`0: Bus`, `1: Truck`).
2. **Training** — `YOLO('yolo11n.pt').train(data='dataset/data.yaml', epochs=5)`
   (see `YOLO_Bus_Truck_Detection.ipynb`).
3. **Inference** — `detect.py` loads `weights/best.pt` when the fine-tuned
   weights are present; otherwise it falls back to pretrained `yolo11n.pt`
   filtered to the bus/truck classes so the demo still runs.
4. **Demo** — `app.py` is a Gradio interface with two tabs: paste an image
   URL, or upload a photo. Both return the annotated image and a detection
   list with confidences and box coordinates.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Sample images for a quick try are in `data/` (`sample_bus.jpg`,
`sample_truck.jpg`).

## Tests

```bash
python -m pytest tests/ -q
```

## Notes

- The fine-tuned `best.pt` from the Colab run is not committed (weights are
  large); drop it into `weights/` and the demo will use it automatically.
- Sample photos: bus image from the Ultralytics sample set, truck image from
  Unsplash, used only to demonstrate the interface.
