from flask import Blueprint, render_template, request, jsonify, send_file, session, current_app
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
from pathlib import Path
import json
import threading

from app.utils import allowed_file, generate_unique_filename, get_file_category
from app.detector import PedestrianDetector

main = Blueprint('main', __name__)

detection_progress = {}
detector = None

def get_detector():
    global detector
    if detector is None:
        detector = PedestrianDetector()
    return detector

def detection_progress_callback(session_id, frame, total, progress):
    global detection_progress
    detection_progress[session_id] = {
        'frame': frame,
        'total': total,
        'progress': progress,
        'status': 'processing'
    }

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': '不支持的文件格式'}), 400
    
    filename = secure_filename(file.filename)
    unique_filename = generate_unique_filename(filename)
    file_category = get_file_category(filename)
    
    upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(upload_path)
    
    return jsonify({
        'success': True,
        'filename': unique_filename,
        'original_name': filename,
        'category': file_category
    })

@main.route('/detect/image/<filename>', methods=['GET'])
def detect_image(filename):
    upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(upload_path):
        return jsonify({'error': '文件不存在'}), 404
    
    try:
        image = cv2.imread(upload_path)
        if image is None:
            return jsonify({'error': '无法读取图像文件'}), 400
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detector = get_detector()
        result = detector.detect_image(image)
        
        annotated_image = cv2.cvtColor(result['annotated_image'], cv2.COLOR_RGB2BGR)
        output_filename = f'detected_{filename}'
        output_path = os.path.join(current_app.config['OUTPUT_FOLDER'], output_filename)
        cv2.imwrite(output_path, annotated_image)
        
        return jsonify({
            'success': True,
            'count': result['count'],
            'detections': result['detections'],
            'density': result.get('density', {}),
            'output_filename': output_filename
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/detect/video/<filename>', methods=['GET'])
def detect_video(filename):
    upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(upload_path):
        return jsonify({'error': '文件不存在'}), 404
    
    session_id = session.sid if 'sid' in session else os.urandom(16).hex()
    
    def run_detection():
        try:
            output_filename = f'detected_{filename}'
            output_path = os.path.join(current_app.config['OUTPUT_FOLDER'], output_filename)
            
            detector = get_detector()
            
            def progress_callback(frame, total, progress):
                detection_progress_callback(session_id, frame, total, progress)
            
            result = detector.detect_video(upload_path, output_path, progress_callback)
            
            detection_progress[session_id] = {
                'status': 'completed',
                'result': {
                    'success': True,
                    'total_frames': result['total_frames'],
                    'total_detections': result['total_detections'],
                    'avg_detections_per_frame': result['avg_detections_per_frame'],
                    'fps': result['fps'],
                    'resolution': result['resolution'],
                    'output_filename': output_filename,
                    'density_summary': result.get('density_summary', {})
                }
            }
            
        except Exception as e:
            detection_progress[session_id] = {
                'status': 'error',
                'error': str(e)
            }
    
    thread = threading.Thread(target=run_detection)
    thread.start()
    
    return jsonify({
        'success': True,
        'session_id': session_id,
        'message': '检测任务已启动，请通过/progress/<session_id>查询进度'
    })

@main.route('/progress/<session_id>', methods=['GET'])
def get_progress(session_id):
    if session_id not in detection_progress:
        return jsonify({'status': 'not_found'})
    
    return jsonify(detection_progress[session_id])

@main.route('/output/<filename>')
def serve_output(filename):
    output_path = os.path.join(current_app.config['OUTPUT_FOLDER'], filename)
    
    if not os.path.exists(output_path):
        return jsonify({'error': '文件不存在'}), 404
    
    return send_file(output_path, as_attachment=False)

@main.route('/cleanup', methods=['POST'])
def cleanup():
    from app.utils import clean_old_files
    
    clean_old_files(current_app.config['UPLOAD_FOLDER'])
    clean_old_files(current_app.config['OUTPUT_FOLDER'])
    
    return jsonify({'success': True, 'message': '临时文件已清理'})
