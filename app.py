from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
from PIL import Image
import io, base64

app = Flask(__name__)
model = YOLO('best.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')
    
    results = model(img)
    result = results[0]
    
    annotated = result.plot()
    img_pil = Image.fromarray(annotated)
    buf = io.BytesIO()
    img_pil.save(buf, format='PNG')
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        detections.append({
            'label': label, 
            'confidence': round(conf * 100, 1)
        })
    
    return jsonify({'image': img_b64, 'detections': detections})

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)