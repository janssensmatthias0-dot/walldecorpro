from flask import Flask, render_template, request, send_file, send_from_directory
from PIL import Image, ImageOps
import numpy as np
import cv2
import io
import os

app = Flask(__name__)

TEXTURE_DIR = "static/textures"

@app.route('/')
def index():
    textures = []
    if os.path.exists(TEXTURE_DIR):
        textures = [f for f in os.listdir(TEXTURE_DIR) 
                   if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    return render_template('index.html', textures=textures)

@app.route('/visualize', methods=['POST'])
def visualize():
    try:
        room_file = request.files['room']
        texture_file = request.files.get('texture')
        texture_name = request.form.get('texture_name')
        
        room_img = Image.open(room_file).convert('RGB')
        
        if texture_file:
            texture_img = Image.open(texture_file).convert('RGB')
        elif texture_name:
            texture_path = os.path.join(TEXTURE_DIR, texture_name)
            texture_img = Image.open(texture_path).convert('RGB')
        else:
            return "No texture selected", 400
        
        mask = Image.new('L', room_img.size, 0)
        wall_height = int(room_img.height * 0.6)
        mask.paste(255, (0, room_img.height - wall_height, room_img.width, room_img.height))
        
        result = apply_texture_blend(room_img, texture_img, mask)
        
        img_io = io.BytesIO()
        result.save(img_io, 'JPEG', quality=90)
        img_io.seek(0)
        
        return send_file(img_io, mimetype='image/jpeg')
        
    except Exception as e:
        return f"Error: {str(e)}", 500

def apply_texture_blend(room_img, texture_img, mask):
    texture_resized = texture_img.resize(room_img.size, Image.Resampling.LANCZOS)
    
    mask_array = np.array(mask)
    room_array = np.array(room_img)
    texture_array = np.array(texture_resized)
    
    blended = room_array.copy()
    for i in range(3):
        blended[:,:,i] = np.where(
            mask_array > 127,
            (room_array[:,:,i] * 0.3 + texture_array[:,:,i] * 0.7).astype(np.uint8),
            room_array[:,:,i]
        )
    
    return Image.fromarray(blended)

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    os.makedirs(TEXTURE_DIR, exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print("Starting Texture Visualizer...")
    print("Open your browser to: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
