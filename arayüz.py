
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  

import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from io import BytesIO
import base64



print("Model yükleniyor...")
print("⏳ Bu 15-30 saniye sürebilir, lütfen bekleyin...")


if os.path.exists('best_pneumonia_model.keras'):
    MODEL_PATH = 'best_pneumonia_model.keras'
elif os.path.exists('pneumonia_detection_final.keras'):
    MODEL_PATH = 'pneumonia_detection_final.keras'
else:
    raise FileNotFoundError("❌ Model dosyası bulunamadı! Lütfen önce modeli eğitin.")

print(f"📂 Model dosyası: {MODEL_PATH}")
print(f"📦 Dosya boyutu: {os.path.getsize(MODEL_PATH) / (1024*1024):.1f} MB")

import time
start = time.time()
model = keras.models.load_model(MODEL_PATH)
elapsed = time.time() - start

print(f"✓ Model yüklendi: {MODEL_PATH}")
print(f"⏱️ Yükleme süresi: {elapsed:.1f} saniye")



IMG_HEIGHT = 224
IMG_WIDTH = 224

def predict_pneumonia(image):
    """
    Chest X-Ray görselini analiz eder ve pneumonia tespiti yapar
    
    Args:
        image: PIL Image veya numpy array
    
    Returns:
        result_text: Tahmin sonucu metni
        confidence_plot: Güven skoru grafiği
        processed_image: İşlenmiş görsel
    """
    
    if image is None:
        return "⚠️ Lütfen bir görsel yükleyin!", None, None
    
    try:
        
        if isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert('RGB')
        else:
            img = image.convert('RGB')
        
        
        original_size = img.size
        
     
        img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
      
        prediction = model.predict(img_array, verbose=0)[0][0]
        
        
        if prediction > 0.5:
            result = "PNEUMONIA DETECTED"
            confidence = prediction * 100
            emoji = "🔴"
            color = "#ff4444"
            risk_level = "YÜKSEK RİSK"
        else:
            result = "NORMAL"
            confidence = (1 - prediction) * 100
            emoji = "✅"
            color = "#44ff44"
            risk_level = "DÜŞÜK RİSK"
        
        
        result_text = f"""
# {emoji} Tahmin Sonucu: {result}

## 📊 Detaylar:
- **Güven Oranı:** {confidence:.2f}%
- **Risk Seviyesi:** {risk_level}
- **Model:** VGG16 Transfer Learning
- **Görsel Boyutu:** {original_size[0]}x{original_size[1]} px

## 💡 Yorum:
"""
        
        if result == "PNEUMONIA DETECTED":
            result_text += """
⚠️ Bu X-Ray görselinde **pneumonia belirtileri tespit edildi**.

**Öneriler:**
- Lütfen bir uzmana danışın
- Bu sadece bir yapay zeka tahminidir
- Kesin teşhis için radyolog değerlendirmesi gereklidir
"""
        else:
            result_text += """
✅ Bu X-Ray görselinde **pneumonia belirtisi tespit edilmedi**.

**Not:**
- Göğüs X-Ray'i normal görünüyor
- Şüphe durumunda mutlaka doktor kontrolü önerilir
- Bu bir ön tarama aracıdır, kesin teşhis değildir
"""
        
     
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        
        categories = ['Normal', 'Pneumonia']
        probabilities = [1 - prediction, prediction]
        colors_bar = ['#44ff44' if p == max(probabilities) else '#ff4444' for p in probabilities]
        
        ax1.barh(categories, probabilities, color=colors_bar, alpha=0.7)
        ax1.set_xlim([0, 1])
        ax1.set_xlabel('Olasılık', fontsize=12, fontweight='bold')
        ax1.set_title('Sınıf Olasılıkları', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        for i, (cat, prob) in enumerate(zip(categories, probabilities)):
            ax1.text(prob + 0.02, i, f'{prob*100:.1f}%', 
                    va='center', fontsize=11, fontweight='bold')
        
    
        ax2.pie([confidence, 100-confidence], 
               labels=[result, 'Diğer'],
               colors=[color, '#e0e0e0'],
               autopct='%1.1f%%',
               startangle=90,
               textprops={'fontsize': 11, 'fontweight': 'bold'})
        ax2.set_title(f'Güven Skoru: {confidence:.1f}%', 
                     fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
     
        fig_img, ax_img = plt.subplots(figsize=(8, 8))
        ax_img.imshow(img)
        ax_img.axis('off')
        ax_img.set_title(f'{emoji} {result} - {confidence:.1f}% Güven', 
                        fontsize=16, fontweight='bold', color=color, 
                        pad=20, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.tight_layout()
        
        return result_text, fig, fig_img
        
    except Exception as e:
        return f"❌ Hata oluştu: {str(e)}", None, None


def load_example_images():
    """Test setinden örnek görseller yükle"""
    examples = []
    
    
    normal_dir = './chest_xray/test/NORMAL'
    if os.path.exists(normal_dir):
        normal_images = [f for f in os.listdir(normal_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:2]
        for img_name in normal_images:
            examples.append([os.path.join(normal_dir, img_name)])
    
    
    pneumonia_dir = './chest_xray/test/PNEUMONIA'
    if os.path.exists(pneumonia_dir):
        pneumonia_images = [f for f in os.listdir(pneumonia_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:2]
        for img_name in pneumonia_images:
            examples.append([os.path.join(pneumonia_dir, img_name)])
    
    return examples if examples else None


custom_css = """
#title {
    text-align: center;
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 20px;
}

#subtitle {
    text-align: center;
    color: #666;
    font-size: 16px;
    margin-bottom: 30px;
}

.gradio-container {
    max-width: 1200px !important;
}

footer {
    display: none !important;
}
"""


with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    
    
    gr.Markdown(
        """
        <div id="title">
            <h1>🫁 Pneumonia Detection AI</h1>
            <p style="font-size: 18px; margin: 10px 0 0 0;">
                Chest X-Ray Görsellerinde Yapay Zeka ile Pnömoni Tespiti
            </p>
        </div>
        """,
        elem_id="title"
    )
    
    gr.Markdown(
        """
        <div id="subtitle">
            <p>
                📸 Göğüs röntgeni (Chest X-Ray) görselinizi yükleyin ve 
                yapay zeka modelimiz pneumonia olup olmadığını tahmin etsin!
            </p>
            <p style="color: #ff6b6b; font-weight: bold;">
                ⚠️ Bu uygulama sadece eğitim amaçlıdır. Tıbbi teşhis için mutlaka uzmana başvurun.
            </p>
        </div>
        """
    )
    
    with gr.Row():
       
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Görsel Yükleme")
            image_input = gr.Image(
                label="Chest X-Ray Görseli",
                type="pil",
                height=400
            )
            
            with gr.Row():
                clear_btn = gr.ClearButton(
                    components=[image_input],
                    value="🗑️ Temizle"
                )
                predict_btn = gr.Button(
                    "🔍 Analiz Et",
                    variant="primary",
                    size="lg"
                )
            
            gr.Markdown("### 📋 Kullanım Talimatları")
            gr.Markdown("""
            1. Üstteki alana Chest X-Ray görseli yükleyin
            2. "Analiz Et" butonuna tıklayın
            3. Sonuçları sağ tarafta görüntüleyin
            
            **Desteklenen formatlar:** JPG, JPEG, PNG
            """)
        
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Analiz Sonuçları")
            
            result_output = gr.Markdown(
                value="👈 Bir görsel yükleyin ve analiz edin",
                label="Tahmin Sonucu"
            )
            
            with gr.Tab("📈 Güven Grafikleri"):
                confidence_plot = gr.Plot(label="Olasılık Dağılımı")
            
            with gr.Tab("🖼️ İşlenmiş Görsel"):
                processed_image = gr.Plot(label="Sonuç Görseli")
    
   
    examples = load_example_images()
    if examples:
        gr.Markdown("### 🎯 Örnek Görseller ile Deneyin")
        gr.Examples(
            examples=examples,
            inputs=image_input,
            label="Test Setinden Örnekler"
        )
    
    
    gr.Markdown(
        """
        ---
        ### 🤖 Model Bilgileri
        - **Mimari:** VGG16 Transfer Learning
        - **Dataset:** Chest X-Ray Images (Pneumonia) - 5,863 görsel
        - **Sınıflar:** Normal vs Pneumonia (Bacterial & Viral)
        - **Framework:** TensorFlow / Keras
        
        ### 📚 Kaynaklar
        - Dataset: [Kaggle - Chest X-Ray Pneumonia](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
        - Paper: Kermany et al. (2018)
        
        ### ⚖️ Sorumluluk Reddi
        Bu uygulama **sadece eğitim ve araştırma amaçlıdır**. Tıbbi kararlar için 
        mutlaka uzman bir hekime danışılmalıdır. Uygulama yapay zeka tahmini yapar 
        ve %100 doğruluk garantisi yoktur.
        """,
        elem_id="footer"
    )
    
    
    predict_btn.click(
        fn=predict_pneumonia,
        inputs=image_input,
        outputs=[result_output, confidence_plot, processed_image]
    )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 PNEUMONIA DETECTION WEB UYGULAMASI")
    print("="*60)
    print(f"✓ Model yüklendi: {MODEL_PATH}")
    print("✓ Gradio arayüzü başlatılıyor...")
    print("\n📱 Tarayıcınızda otomatik olarak açılacak!")
    print("⌨️  Durdurmak için: Ctrl+C")
    print("="*60 + "\n")
    
    demo.launch(
        share=True,  
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        debug=True
    )