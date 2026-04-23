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
from app.logger import DetectionLogger
from app.charts import ChartGenerator
from app.reports import ReportExporter

main = Blueprint('main', __name__)

detection_progress = {}
detector = None
logger = None

def get_detector():
    global detector
    if detector is None:
        detector = PedestrianDetector()
    return detector

def get_logger():
    global logger
    if logger is None:
        logger = DetectionLogger()
    return logger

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
        
        try:
            log = get_logger()
            log.log_image_detection(
                original_filename=filename,
                stored_filename=output_filename,
                result=result,
                model_name=current_app.config.get('MODEL_NAME', 'yolov5s.pt')
            )
        except Exception as e:
            print(f"日志记录失败: {e}")
        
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
            
            try:
                log = get_logger()
                log.log_video_detection(
                    original_filename=filename,
                    stored_filename=output_filename,
                    result=detection_progress[session_id]['result'],
                    model_name=current_app.config.get('MODEL_NAME', 'yolov5s.pt')
                )
            except Exception as e:
                print(f"日志记录失败: {e}")
            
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

@main.route('/api/logs', methods=['GET'])
def get_detection_logs():
    try:
        log = get_logger()
        
        limit = request.args.get('limit', 100, type=int)
        offset = request.args.get('offset', 0, type=int)
        file_type = request.args.get('file_type')
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        logs = log.get_logs(
            limit=limit,
            offset=offset,
            file_type=file_type,
            start_date=start_date,
            end_date=end_date
        )
        
        for log_entry in logs:
            if 'detection_data' in log_entry and log_entry['detection_data']:
                try:
                    detection_data = json.loads(log_entry['detection_data']) if isinstance(log_entry['detection_data'], str) else log_entry['detection_data']
                    if isinstance(detection_data, dict) and len(str(detection_data)) > 500:
                        log_entry['detection_data'] = None
                except:
                    pass
        
        return jsonify({
            'success': True,
            'logs': logs,
            'count': len(logs)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/logs/<int:log_id>', methods=['GET'])
def get_log_detail(log_id):
    try:
        log = get_logger()
        detail = log.get_log_by_id(log_id)
        
        if not detail:
            return jsonify({'error': '日志不存在'}), 404
        
        if 'detection_data' in detail and detail['detection_data']:
            try:
                detection_data = json.loads(detail['detection_data']) if isinstance(detail['detection_data'], str) else detail['detection_data']
                detail['detection_data'] = detection_data
            except:
                pass
        
        return jsonify({
            'success': True,
            'log': detail
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/logs/<int:log_id>', methods=['DELETE'])
def delete_log(log_id):
    try:
        log = get_logger()
        success = log.delete_log(log_id)
        
        if success:
            return jsonify({'success': True, 'message': f'日志 {log_id} 已删除'})
        else:
            return jsonify({'error': '删除失败'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/statistics', methods=['GET'])
def get_statistics():
    try:
        log = get_logger()
        
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        stats = log.get_statistics(
            start_date=start_date,
            end_date=end_date
        )
        
        return jsonify({
            'success': True,
            'statistics': stats,
            'generated_at': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/charts/generate', methods=['POST'])
def generate_charts():
    try:
        data = request.json or {}
        
        log = get_logger()
        chart_gen = ChartGenerator()
        
        statistics = data.get('statistics') or log.get_statistics()
        
        charts = chart_gen.generate_comprehensive_report_charts(statistics)
        
        summary_chart = chart_gen.generate_summary_stats_figure(statistics)
        charts['summary'] = summary_chart
        
        chart_urls = {}
        for chart_name, chart_path in charts.items():
            if os.path.exists(chart_path):
                relative_path = os.path.relpath(chart_path, current_app.root_path)
                chart_urls[chart_name] = f'/{relative_path.replace(os.sep, "/")}'
            else:
                chart_urls[chart_name] = None
        
        return jsonify({
            'success': True,
            'charts': chart_urls,
            'paths': charts,
            'message': f'已生成 {len(charts)} 个图表'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/reports/export', methods=['POST'])
def export_reports():
    try:
        data = request.json or {}
        format_type = data.get('format', 'all').lower()
        
        log = get_logger()
        exporter = ReportExporter()
        
        limit = data.get('limit', 1000)
        logs_data = log.get_logs(limit=limit)
        
        statistics = data.get('statistics') or log.get_statistics()
        
        results = exporter.generate_complete_report(logs_data, statistics)
        
        file_urls = {}
        for fmt, info in results.items():
            if 'path' in info and info['path'] and os.path.exists(info['path']):
                relative_path = os.path.relpath(info['path'], current_app.root_path)
                file_urls[fmt] = {
                    'url': f'/api/reports/download/{os.path.basename(info["path"])}',
                    'filename': info.get('filename'),
                    'size': info.get('size', 0),
                    'format': info.get('format', fmt.upper())
                }
            elif 'error' in info:
                file_urls[fmt] = {'error': info['error']}
        
        return jsonify({
            'success': True,
            'files': file_urls,
            'message': f'报表导出完成'
        })
        
    except ImportError as e:
        return jsonify({'error': f'缺少依赖库: {str(e)}. 请运行: pip install openpyxl reportlab'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/reports/download/<filename>')
def download_report(filename):
    safe_filename = secure_filename(filename)
    report_path = os.path.join(current_app.config['REPORTS_FOLDER'], safe_filename)
    
    if not os.path.exists(report_path):
        return jsonify({'error': '文件不存在'}), 404
    
    return send_file(report_path, as_attachment=True)

@main.route('/api/reports/charts/<filename>')
def serve_chart(filename):
    safe_filename = secure_filename(filename)
    chart_path = os.path.join(current_app.config['REPORTS_FOLDER'], safe_filename)
    
    if not os.path.exists(chart_path):
        return jsonify({'error': '文件不存在'}), 404
    
    return send_file(chart_path, as_attachment=False)

from datetime import datetime
