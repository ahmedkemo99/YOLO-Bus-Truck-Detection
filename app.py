"""Gradio demo: detect buses and trucks from an image URL or an uploaded file."""
import tempfile
import urllib.request
from pathlib import Path

import gradio as gr

from detect import detect_image, format_detections


def _run(path: str):
    image, detections = detect_image(path)
    return image, format_detections(detections)


def from_url(url: str):
    if not url or not url.strip():
        return None, "Paste an image URL first."
    suffix = Path(url.split("?")[0]).suffix or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    urllib.request.urlretrieve(url.strip(), tmp.name)
    return _run(tmp.name)


def from_file(file_path: str):
    if not file_path:
        return None, "Upload an image first."
    return _run(file_path)


with gr.Blocks(title="Bus & Truck Detection") as demo:
    gr.Markdown("# Bus & Truck Detection\nYOLO11 fine-tuned on Open Images bus/truck data.")
    with gr.Tab("Image URL"):
        url_in = gr.Textbox(label="Image URL", placeholder="https://…/street.jpg")
        url_btn = gr.Button("Detect vehicles", variant="primary")
        url_img = gr.Image(label="Annotated image")
        url_out = gr.Textbox(label="Detections", lines=4)
        url_btn.click(from_url, inputs=url_in, outputs=[url_img, url_out])
    with gr.Tab("Upload image"):
        file_in = gr.File(label="Upload a street photo", file_types=["image"], type="filepath")
        file_btn = gr.Button("Detect vehicles", variant="primary")
        file_img = gr.Image(label="Annotated image")
        file_out = gr.Textbox(label="Detections", lines=4)
        file_btn.click(from_file, inputs=file_in, outputs=[file_img, file_out])

if __name__ == "__main__":
    demo.launch()
