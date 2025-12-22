
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gradio as gr
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tensorflow import keras
from datetime import datetime
import time


print("🔄 Model yükleniyor...")

if os.path.exists("best_pneumonia_model.keras"):
    MODEL_PATH = "best_pneumonia_model.keras"
elif os.path.exists("pneumonia_detection_final.keras"):
    MODEL_PATH = "pneumonia_detection_final.keras"
else:
    raise FileNotFoundError("❌ Model dosyası bulunamadı")

model = keras.models.load_model(MODEL_PATH)
MODEL_NAME = MODEL_PATH

print(f"✅ Model yüklendi: {MODEL_NAME}")

IMG_SIZE = 224
THRESHOLD = 0.6


def analyze_xray(image):

    if image is None:
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            None,
            None,
            None,
            None
        )

  
    img = image.convert("RGB")
    original_img = img.copy()

    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)


    start = time.time()
    pred = model.predict(img_array, verbose=0)[0]
    elapsed = time.time() - start

    pneumonia_prob = float(pred[0]) if pred.shape[0] == 1 else float(pred[1])
    normal_prob = 1 - pneumonia_prob

    is_pneumonia = pneumonia_prob > THRESHOLD
    confidence = pneumonia_prob if is_pneumonia else normal_prob
    confidence_percent = confidence * 100

   
    if is_pneumonia:
        label = "PNEUMONIA RİSKİ YÜKSEK"
        color = "#e74c3c"
        emoji = "🔴"
    else:
        label = "NORMAL GÖRÜNÜM"
        color = "#2ecc71"
        emoji = "🟢"


    result_html = f"""
    <div style="
        background: rgba(0,0,0,0.55);
        border-left: 6px solid {color};
        border-radius: 18px;
        padding: 30px;
        color: white;
    ">
        <h1 style="text-align:center; color:{color};">
            {emoji} {label}
        </h1>

        <p style="text-align:center; font-size:18px; margin-top:10px;">
            Güven Skoru: <strong>{confidence_percent:.1f}%</strong>
        </p>

        <div style="background:#333; border-radius:10px; overflow:hidden; margin:15px 0;">
            <div style="
                width:{confidence_percent}%;
                height:14px;
                background: linear-gradient(90deg,#2ecc71,#f1c40f,#e74c3c);
            ">
            </div>
        </div>

        <ul style="line-height:1.8; font-size:15px;">
            <li><strong>Model:</strong> {MODEL_NAME}</li>
            <li><strong>Pneumonia Olasılığı:</strong> {pneumonia_prob*100:.1f}%</li>
            <li><strong>Normal Olasılığı:</strong> {normal_prob*100:.1f}%</li>
            <li><strong>Analiz Süresi:</strong> {elapsed:.2f} sn</li>
            <li><strong>Tarih:</strong> {datetime.now().strftime("%d.%m.%Y %H:%M")}</li>
        </ul>

        <p style="margin-top:15px; font-size:13px; color:#ff6b6b;">
            ⚠️ Bu sistem tıbbi teşhis koymaz. Sadece karar destek amaçlıdır.
        </p>
    </div>
    """

 
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(["Normal", "Pneumonia"], [normal_prob, pneumonia_prob],
            color=["#2ecc71", "#e74c3c"])
    ax.set_xlim(0, 1)
    ax.set_title("Sınıf Olasılıkları")
    plt.tight_layout()

    
    fig_img, ax_img = plt.subplots(figsize=(6, 6))
    ax_img.imshow(original_img)
    ax_img.axis("off")
    ax_img.set_title(f"{label} ({confidence_percent:.1f}%)",
                     color=color, fontsize=14, fontweight="bold")

    return (
        gr.update(visible=False),
        gr.update(visible=True),
        result_html,
        fig,
        fig_img,
        original_img
    )

def reset_ui():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        None
    )



custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&family=Inter:wght@400;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

/* Başlıklar */
h1, h2 {
    font-family: 'Poppins', sans-serif;
    letter-spacing: -0.5px;
}

/* Arka Plan */
body {
    background: radial-gradient(
        circle at top,
        #1f2933 0%,
        #0f172a 60%,
        #020617 100%
    );
}

/* Konteyner */
.gradio-container {
    max-width: 1200px !important;
    padding-top: 30px;
}

/* Upload alanı */
.upload-box {
    border: 2px dashed rgba(93,173,226,0.6);
    border-radius: 22px;
    padding: 35px;
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(6px);
    transition: all 0.3s ease;
}

.upload-box:hover {
    border-color: #5dade2;
    background: rgba(255,255,255,0.07);
    transform: translateY(-3px);
}

/* Buton */
button {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
}

/* Başlık paragrafları */
p {
    color: #cbd5e1;
    font-size: 16px;
}

/* Footer gizle */
footer {
    display: none !important;
}
"""




with gr.Blocks(css=custom_css, title="Pneumonia Detection AI") as demo:

    gr.HTML("""
<div style="
    text-align: center;
    margin-bottom: 40px;
">
    <h1 style="
        font-size: 52px;
        font-weight: 800;
        color: #ecf0f1;
        margin-bottom: 10px;
    ">
       <h1 style="
    font-size: 52px;
    font-weight: 800;
    background: linear-gradient(90deg,#5dade2,#a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
">
    🫁 Pneumonia Detection AI
</h1>

""")


    with gr.Column(visible=True) as upload_section:
        gr.HTML("""
<div style="
    text-align: center;
    margin-bottom: 25px;
">
    <h2 style="
        font-size: 34px;
        font-weight: 700;
        color: #ffffff;
    ">
        📤 Chest X-Ray Görseli Yükleyin
    </h2>
</div>
""")

        image_input = gr.Image(
    type="pil",
    height=420,
    label="",
    elem_classes="upload-box",
    sources=["upload"] 
)

        analyze_btn = gr.Button("🔍 ANALİZ ET", variant="primary")

  
    with gr.Column(visible=False) as result_section:
        with gr.Row():
            original_img_output = gr.Image(height=300)
            result_html_output = gr.HTML()

        with gr.Row():
            graph_output = gr.Plot()
            processed_img_output = gr.Plot()

        new_btn = gr.Button("🔄 Yeni Analiz", variant="secondary")

    analyze_btn.click(
        analyze_xray,
        inputs=image_input,
        outputs=[
            upload_section,
            result_section,
            result_html_output,
            graph_output,
            processed_img_output,
            original_img_output
        ]
    )

    new_btn.click(
        reset_ui,
        outputs=[upload_section, result_section, image_input]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True, server_port=7860)
