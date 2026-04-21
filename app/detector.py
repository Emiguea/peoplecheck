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
        if self._is_ultralytics_available():
            if self._try_load_ultralytics_model():
                return
        
        print(f"警告: Ultralytics加载失败或不可用，尝试使用TorchHub加载YOLOv5模型...")
        
        if self._try_load_torchhub_model():
            return
        
        raise RuntimeError(
            f"无法加载YOLO模型。\n"
            f"尝试过的方式:\n"
            f"  1. Ultralytics库 (模型: {self.model_name})\n"
            f"  2. TorchHub (模型: yolov5s)\n"
            f"可能的解决方案:\n"
            f"  - 检查网络连接\n"
            f"  - 或手动安装: pip install ultralytics\n"
            f"  - 或下载模型文件到本地: {self.model_name}"
        )
    
    def _is_ultralytics_available(self) -> bool:
        try:
            from ultralytics import YOLO
            return True
        except ImportError:
            print("Ultralytics库未安装，将尝试使用TorchHub")
            return False
    
    def _try_load_ultralytics_model(self) -> bool:
        try:
            from ultralytics import YOLO
            
            model_path = Path(self.model_name)
            
            if model_path.exists():
                print(f"加载本地模型文件: {model_path}")
                self.model = YOLO(str(model_path))
            else:
                print(f"模型文件不存在，尝试从Ultralytics下载: {self.model_name}")
                self.model = YOLO(self.model_name)
            
            self.model.to(self.device)
            self.model_type = 'ultralytics'
            print(f"✓ 成功加载Ultralytics YOLO模型: {self.model_name}")
            return True
            
        except Exception as e:
            print(f"✗ Ultralytics模型加载失败: {e}")
            return False
    
    def _try_load_torchhub_model(self) -> bool:
        try:
            print("尝试通过TorchHub加载YOLOv5模型...")
            print("  注意: TorchHub仅支持YOLOv5系列模型")
            
            torchhub_model = self._get_torchhub_compatible_model()
            
            print(f"  加载模型: {torchhub_model}")
            
            self.model = torch.hub.load(
                'ultralytics/yolov5',
                torchhub_model,
                pretrained=True,
                trust_repo=True
            )
            
            self.model.to(self.device)
            self.model_type = 'torchhub'
            self.class_names = self.model.names
            
            if torchhub_model != self.model_name.replace('.pt', ''):
                print(f"✓ 成功加载TorchHub YOLO模型: {torchhub_model}")
                print(f"  注意: 实际加载的模型与配置的 {self.model_name} 不同")
            else:
                print(f"✓ 成功加载TorchHub YOLO模型: {torchhub_model}")
            
            return True
            
        except Exception as e:
            print(f"✗ TorchHub模型加载失败: {e}")
            return False
    
    def _get_torchhub_compatible_model(self) -> str:
        model_lower = self.model_name.lower()
        
        if 'yolov5' in model_lower:
            for size in ['x', 'l', 'm', 's', 'n']:
                if f'yolov5{size}' in model_lower:
                    return f'yolov5{size}'
            return 'yolov5s'
        
        print(f"  警告: 配置的模型 '{self.model_name}' 不是YOLOv5系列")
        print(f"  TorchHub仅支持YOLOv5，将默认加载 yolov5s")
        
        return 'yolov5s'
    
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
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f'无法打开视频文件: {video_path}')
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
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
        
        cap.release()
        out.release()
        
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
