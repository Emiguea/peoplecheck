import torch
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import config

class PedestrianDetector:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.Config.MODEL_NAME
        self.model = None
        self.model_type = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.conf_threshold = config.Config.CONFIDENCE_THRESHOLD
        self.iou_threshold = config.Config.NMS_IOU_THRESHOLD
        self.detection_classes = config.Config.DETECTION_CLASSES
        self.class_names = ['person']
        self._load_model()
    
    def _load_model(self):
        try:
            from ultralytics import YOLO
            ultralytics_available = True
        except ImportError:
            ultralytics_available = False
        
        if ultralytics_available:
            try:
                self._load_ultralytics_model()
                return
            except Exception as e:
                print(f"Ultralytics模型加载失败: {e}")
        
        print("尝试使用TorchHub加载YOLOv5模型（仅支持YOLOv5）...")
        try:
            self._load_torchhub_model()
            return
        except Exception as e:
            print(f"TorchHub模型加载失败: {e}")
        
        raise RuntimeError(
            "无法加载YOLO模型。请确保：\n"
            "1. 已安装ultralytics库: pip install ultralytics\n"
            "2. 或检查网络连接以使用TorchHub下载YOLOv5模型"
        )
    
    def _load_ultralytics_model(self):
        from ultralytics import YOLO
        
        model_path = Path(self.model_name)
        if model_path.exists():
            print(f"从本地文件加载模型: {model_path}")
            self.model = YOLO(str(model_path))
        else:
            print(f"尝试下载模型: {self.model_name}")
            self.model = YOLO(self.model_name)
        
        self.model.to(self.device)
        self.model_type = 'ultralytics'
        print(f"成功加载Ultralytics YOLO模型: {self.model_name}")
    
    def _load_torchhub_model(self):
        parsed_model = self._parse_model_name(self.model_name)
        
        if not parsed_model['is_yolov5']:
            print(f"警告: TorchHub仅支持YOLOv5，请求的模型'{self.model_name}'可能不兼容。")
            print("将使用默认的'yolov5s'模型。")
        
        hub_model_name = parsed_model['hub_name'] or 'yolov5s'
        
        print(f"从TorchHub加载YOLOv5模型: {hub_model_name}")
        self.model = torch.hub.load(
            'ultralytics/yolov5',
            hub_model_name,
            pretrained=True,
            trust_repo=True
        )
        
        self.model.to(self.device)
        self.model_type = 'torchhub'
        self.class_names = self.model.names
        print(f"成功加载TorchHub YOLO模型: {hub_model_name}")
    
    def _parse_model_name(self, model_name: str) -> dict:
        model_name_lower = model_name.lower()
        
        is_yolov5 = 'yolov5' in model_name_lower
        is_yolov8 = 'yolov8' in model_name_lower
        is_custom = model_name.endswith('.pt') or '/' in model_name or '\\' in model_name
        
        hub_name = None
        if is_yolov5:
            if 'n' in model_name_lower and 'yolov5n' in model_name_lower:
                hub_name = 'yolov5n'
            elif 's' in model_name_lower:
                hub_name = 'yolov5s'
            elif 'm' in model_name_lower:
                hub_name = 'yolov5m'
            elif 'l' in model_name_lower:
                hub_name = 'yolov5l'
            elif 'x' in model_name_lower:
                hub_name = 'yolov5x'
            else:
                hub_name = 'yolov5s'
        
        return {
            'is_yolov5': is_yolov5,
            'is_yolov8': is_yolov8,
            'is_custom': is_custom,
            'hub_name': hub_name
        }
    
    def _detect_ultralytics(self, image: np.ndarray) -> Dict[str, Any]:
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.detection_classes,
            verbose=False
        )
        
        detections = []
        annotated_image = image.copy()
        
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                class_name = self.model.names[cls]
                
                detections.append({
                    'class': class_name,
                    'confidence': round(conf, 4),
                    'bbox': {
                        'x1': int(x1),
                        'y1': int(y1),
                        'x2': int(x2),
                        'y2': int(y2)
                    }
                })
                
                self._draw_bounding_box(annotated_image, x1, y1, x2, y2, conf, class_name)
        
        return {
            'count': len(detections),
            'detections': detections,
            'annotated_image': annotated_image
        }
    
    def _detect_torchhub(self, image: np.ndarray) -> Dict[str, Any]:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.model(image_rgb)
        
        detections = []
        annotated_image = image.copy()
        
        for pred in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2, conf, cls = pred
            
            if int(cls) not in self.detection_classes:
                continue
            
            if conf < self.conf_threshold:
                continue
            
            class_name = self.class_names[int(cls)]
            
            detections.append({
                'class': class_name,
                'confidence': round(float(conf), 4),
                'bbox': {
                    'x1': int(x1),
                    'y1': int(y1),
                    'x2': int(x2),
                    'y2': int(y2)
                }
            })
            
            self._draw_bounding_box(annotated_image, x1, y1, x2, y2, conf, class_name)
        
        return {
            'count': len(detections),
            'detections': detections,
            'annotated_image': annotated_image
        }
    
    def _draw_bounding_box(self, image, x1, y1, x2, y2, conf, class_name):
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = f'{class_name} {conf:.2f}'
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(image, (int(x1), int(y1) - h - 10), (int(x1) + w, int(y1)), (0, 255, 0), -1)
        cv2.putText(image, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    def detect_image(self, image: np.ndarray) -> Dict[str, Any]:
        if self.model_type == 'ultralytics':
            return self._detect_ultralytics(image)
        elif self.model_type == 'torchhub':
            return self._detect_torchhub(image)
        else:
            raise RuntimeError("模型未正确加载")
    
    def detect_video(self, video_path: str, output_path: str, progress_callback=None) -> Dict[str, Any]:
        cap = None
        out = None
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f'无法打开视频文件: {video_path}')
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not out.isOpened():
                raise ValueError(f'无法创建输出视频文件: {output_path}')
            
            all_detections = []
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                result = self.detect_image(frame)
                all_detections.append({
                    'frame': frame_count,
                    'count': result['count'],
                    'detections': result['detections']
                })
                
                out.write(result['annotated_image'])
                frame_count += 1
                
                if progress_callback:
                    progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    progress_callback(frame_count, total_frames, progress)
            
            total_detections = sum([d['count'] for d in all_detections])
            avg_detections = total_detections / frame_count if frame_count > 0 else 0
            
            return {
                'total_frames': frame_count,
                'total_detections': total_detections,
                'avg_detections_per_frame': round(avg_detections, 2),
                'fps': fps,
                'resolution': f'{width}x{height}',
                'all_detections': all_detections,
                'output_path': output_path
            }
        
        finally:
            if out is not None:
                out.release()
            if cap is not None:
                cap.release()
