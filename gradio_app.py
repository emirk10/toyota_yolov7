import gradio as gr
import torch
import cv2
import numpy as np
from pathlib import Path
import os
from datetime import datetime
import shutil

# YOLOv7 imports - Doğrudan import (yolov7 klasörü içindeyken)
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.torch_utils import select_device

class ToyotaLogoDetector:
    def __init__(self, weights_path, device='0'):
        self.device = select_device(device)
        self.model = attempt_load(weights_path, map_location=self.device)
        self.stride = int(self.model.stride.max())
        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names
        self.colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in self.names]
        
        # Sonuçlar için klasör oluştur
        self.output_dir = Path("gradio_results")
        self.output_dir.mkdir(exist_ok=True)
        
    def detect_image(self, image, conf_thres=0.5, iou_thres=0.45):
        """Görüntüde Toyota logosu tespit et"""
        
        # Görüntüyü hazırla
        img_size = 640
        img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        img_resized = cv2.resize(img, (img_size, img_size))
        
        # Tensor'e dönüştür
        img_tensor = torch.from_numpy(img_resized).to(self.device)
        img_tensor = img_tensor.float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
        
        # Inference
        with torch.no_grad():
            pred = self.model(img_tensor)[0]
            pred = non_max_suppression(pred, conf_thres, iou_thres)
        
        # Sonuçları çiz
        result_img = img.copy()
        detections = []
        
        for det in pred:
            if len(det):
                # Koordinatları orijinal boyuta ölçekle
                det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], img.shape).round()
                
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = map(int, xyxy)
                    confidence = float(conf)
                    class_name = self.names[int(cls)]
                    
                    # Tespit bilgilerini kaydet
                    detections.append({
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2]
                    })
                    
                    # Kutu çiz (plot_one_box yerine manuel)
                    color = self.colors[int(cls)]
                    label = f'{class_name} {confidence:.2f}'
                    
                    # Dikdörtgen çiz
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
                    
                    # Label çiz
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    cv2.rectangle(result_img, (x1, y1-label_size[1]-10), (x1+label_size[0], y1), color, -1)
                    cv2.putText(result_img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
        
        # Sonucu kaydet
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"detection_{timestamp}.jpg"
        cv2.imwrite(str(output_path), result_img)
        
        # RGB'ye geri dönüştür
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        
        return result_img, detections, str(output_path)

# Model yolu - mevcut klasörde
MODEL_PATH = "runs/train/Toyota_Logo_Fixed_Dataset/weights/best.pt"

# Detector'ı başlat
detector = ToyotaLogoDetector(MODEL_PATH, device='0')

def process_image(image, confidence_threshold):
    """Gradio arayüzü için ana fonksiyon"""
    
    if image is None:
        return None, "Lütfen bir görüntü yükleyin.", ""
    
    try:
        # Tespit yap
        result_img, detections, saved_path = detector.detect_image(
            image, 
            conf_thres=confidence_threshold
        )
        
        # Sonuç metnini hazırla
        if detections:
            result_text = f"🎯 {len(detections)} Toyota logosu tespit edildi:\n\n"
            for i, det in enumerate(detections, 1):
                result_text += f"{i}. {det['class'].title()} - Güven: %{det['confidence']*100:.1f}\n"
            result_text += f"\n📁 Sonuç kaydedildi: {saved_path}"
        else:
            result_text = "❌ Toyota logosu tespit edilmedi."
            
        return result_img, result_text, saved_path
        
    except Exception as e:
        return None, f"❌ Hata oluştu: {str(e)}", ""

def clear_results():
    """Sonuç klasörünü temizle"""
    try:
        if detector.output_dir.exists():
            shutil.rmtree(detector.output_dir)
            detector.output_dir.mkdir()
        return "✅ Sonuçlar temizlendi."
    except Exception as e:
        return f"❌ Temizleme hatası: {str(e)}"

# Gradio arayüzü
with gr.Blocks(title="Toyota Logo Detector", theme=gr.themes.Soft()) as app:
    
    gr.HTML("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h1>🚗 Toyota Logo Detection System</h1>
        <p>YOLOv7 kullanarak Toyota logoları tespit edin</p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            # Input bölümü
            gr.HTML("<h3>📤 Görüntü Yükleme</h3>")
            input_image = gr.Image(
                type="numpy",
                label="Görüntü yükleyin"
            )
            
            confidence_slider = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.5,
                step=0.05,
                label="🎯 Güven Eşiği",
                info="Düşük değerler daha hassas tespit yapar"
            )
            
            with gr.Row():
                detect_btn = gr.Button("🔍 Logo Tespit Et", variant="primary")
                clear_btn = gr.Button("🗑️ Sonuçları Temizle", variant="secondary")
        
        with gr.Column(scale=1):
            # Output bölümü
            gr.HTML("<h3>📤 Tespit Sonuçları</h3>")
            output_image = gr.Image(label="Tespit Sonucu")
            
            result_text = gr.Textbox(
                label="📊 Tespit Detayları",
                lines=8,
                interactive=False
            )
            
            saved_path = gr.Textbox(
                label="💾 Kaydedilen Dosya",
                interactive=False
            )
    
    # Örnek görüntüler
    gr.HTML("<h3>📋 Örnek Kullanım</h3>")
    gr.HTML("""
    <div style="background-color: #f0f0f0; padding: 15px; border-radius: 10px;">
        <ol>
            <li>Yukarıdan bir görüntü yükleyin</li>
            <li>Güven eşiğini ayarlayın (önerilen: 0.5)</li>
            <li>'Logo Tespit Et' butonuna tıklayın</li>
            <li>Sonuçlar otomatik olarak <code>gradio_results</code> klasörüne kaydedilir</li>
        </ol>
        <p><strong>Not:</strong> Model %95+ doğrulukla Toyota logolarını tespit edebilir.</p>
    </div>
    """)
    
    # Event handlers
    detect_btn.click(
        fn=process_image,
        inputs=[input_image, confidence_slider],
        outputs=[output_image, result_text, saved_path]
    )
    
    clear_btn.click(
        fn=clear_results,
        outputs=result_text
    )

if __name__ == "__main__":
    print("🚀 Toyota Logo Detection arayüzü başlatılıyor...")
    print(f"📁 Sonuçlar kaydedilecek klasör: {detector.output_dir}")
    
    app.launch(
        server_name="0.0.0.0",  # Dış erişim için
        server_port=7860,
        share=False,  # Public link istemiyorsanız False
        debug=True
    )