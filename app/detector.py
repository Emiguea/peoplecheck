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
        
        self.grid_rows = config.Config.DENSITY_GRID_ROWS
        self.grid_cols = config.Config.DENSITY_GRID_COLS
        self.density_thresholds = config.Config.DENSITY_THRESHOLDS
        self.density_levels = config.Config.DENSITY_LEVELS
        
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
    
    def _calculate_density(self, detections: List[Dict], image_height: int, image_width: int) -> Dict[str, Any]:
        grid_height = image_height / self.grid_rows
        grid_width = image_width / self.grid_cols
        
        grid_data = []
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                grid_x1 = int(col * grid_width)
                grid_y1 = int(row * grid_height)
                grid_x2 = int((col + 1) * grid_width)
                grid_y2 = int((row + 1) * grid_height)
                
                count_in_grid = 0
                for det in detections:
                    bbox = det['bbox']
                    center_x = (bbox['x1'] + bbox['x2']) / 2
                    center_y = (bbox['y1'] + bbox['y2']) / 2
                    
                    if grid_x1 <= center_x < grid_x2 and grid_y1 <= center_y < grid_y2:
                        count_in_grid += 1
                
                area_pixels = (grid_x2 - grid_x1) * (grid_y2 - grid_y1)
                density_per_10000px = (count_in_grid / area_pixels) * 10000 if area_pixels > 0 else 0
                
                level = self._get_density_level(count_in_grid)
                
                grid_info = {
                    'grid_id': row * self.grid_cols + col,
                    'position': {'row': row, 'col': col},
                    'bounds': {
                        'x1': grid_x1, 'y1': grid_y1,
                        'x2': grid_x2, 'y2': grid_y2
                    },
                    'count': count_in_grid,
                    'density_per_area': round(density_per_10000px, 2),
                    'level': level,
                    'level_label': self.density_levels[level]['label']
                }
                
                grid_data.append(grid_info)
        
        total_count = len(detections)
        total_area_pixels = image_height * image_width
        overall_density = (total_count / total_area_pixels) * 10000 if total_area_pixels > 0 else 0
        
        avg_count = sum([g['count'] for g in grid_data]) / len(grid_data) if grid_data else 0
        
        sparse_grids = [g for g in grid_data if g['level'] == 'sparse']
        moderate_grids = [g for g in grid_data if g['level'] == 'moderate']
        crowded_grids = [g for g in grid_data if g['level'] == 'crowded']
        
        overall_level = self._get_density_level(avg_count)
        
        return {
            'grid_config': {
                'rows': self.grid_rows,
                'cols': self.grid_cols,
                'total_grids': self.grid_rows * self.grid_cols
            },
            'grids': grid_data,
            'overall_stats': {
                'total_pedestrians': total_count,
                'avg_per_grid': round(avg_count, 2),
                'max_single_grid': max([g['count'] for g in grid_data]) if grid_data else 0,
                'min_single_grid': min([g['count'] for g in grid_data]) if grid_data else 0,
                'overall_density_per_10000px': round(overall_density, 2),
                'density_level': overall_level,
                'density_label': self.density_levels[overall_level]['label'],
                'grid_distribution': {
                    'sparse': len(sparse_grids),
                    'moderate': len(moderate_grids),
                    'crowded': len(crowded_grids),
                    'sparse_percent': round(len(sparse_grids) / len(grid_data) * 100, 1) if grid_data else 0,
                    'moderate_percent': round(len(moderate_grids) / len(grid_data) * 100, 1) if grid_data else 0,
                    'crowded_percent': round(len(crowded_grids) / len(grid_data) * 100, 1) if grid_data else 0
                }
            }
        }
    
    def _get_density_level(self, count: int) -> str:
        sparse_threshold = self.density_thresholds['sparse']
        moderate_threshold = self.density_thresholds['moderate']
        
        if count < sparse_threshold:
            return 'sparse'
        elif moderate_threshold is not None and count < moderate_threshold:
            return 'moderate'
        else:
            return 'crowded'
    
    def _draw_density_overlay(self, image: np.ndarray, density_result: Dict):
        grid_data = density_result['grids']
        
        for grid in grid_data:
            bounds = grid['bounds']
            level = grid['level']
            
            color = self.density_levels[level]['color']
            alpha = 0.3
            
            overlay = image.copy()
            cv2.rectangle(overlay, 
                         (bounds['x1'], bounds['y1']), 
                         (bounds['x2'], bounds['y2']), 
                         color, -1)
            cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
            
            cv2.rectangle(image, 
                         (bounds['x1'], bounds['y1']), 
                         (bounds['x2'], bounds['y2']), 
                         color, 2)
            
            text = f"{grid['count']}人"
            font_scale = 0.6
            thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            
            text_x = bounds['x1'] + 5
            text_y = bounds['y1'] + text_h + 5
            
            cv2.putText(image, text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        
        stats = density_result['overall_stats']
        header_text = f"密度等级: {stats['density_label']} | 总人数: {stats['total_pedestrians']} | 平均/区域: {stats['avg_per_grid']}"
        
        header_bg = np.zeros((40, image.shape[1], 3), dtype=np.uint8)
        header_color = self.density_levels[stats['density_level']]['color']
        header_bg[:] = header_color
        
        alpha_header = 0.7
        overlay_header = image[:header_bg.shape[0], :].copy()
        cv2.addWeighted(header_bg, alpha_header, overlay_header, 1 - alpha_header, 0, image[:header_bg.shape[0], :])
        
        cv2.putText(image, header_text, (10, 28), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def detect_image(self, image: np.ndarray) -> Dict[str, Any]:
        if self.model_type == 'ultralytics':
            result = self._detect_ultralytics(image)
        elif self.model_type == 'torchhub':
            result = self._detect_torchhub(image)
        else:
            raise RuntimeError("模型未正确加载")
        
        image_height, image_width = image.shape[:2]
        
        density_result = self._calculate_density(
            result['detections'], 
            image_height, 
            image_width
        )
        
        annotated_with_density = result['annotated_image'].copy()
        self._draw_density_overlay(annotated_with_density, density_result)
        
        return {
            **result,
            'density': density_result,
            'annotated_image': annotated_with_density
        }
    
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
        all_density_stats = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            result = self.detect_image(frame)
            all_detections.append({
                'frame': frame_count,
                'count': result['count'],
                'detections': result['detections'],
                'density': result['density']
            })
            
            if 'density' in result and 'overall_stats' in result['density']:
                all_density_stats.append(result['density']['overall_stats'])
            
            out.write(result['annotated_image'])
            frame_count += 1
            
            if progress_callback:
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                progress_callback(frame_count, total_frames, progress)
        
        cap.release()
        out.release()
        
        total_detections = sum([d['count'] for d in all_detections])
        avg_detections = total_detections / frame_count if frame_count > 0 else 0
        
        density_summary = {}
        if all_density_stats:
            avg_sparse_percent = sum([s['grid_distribution']['sparse_percent'] for s in all_density_stats]) / len(all_density_stats)
            avg_moderate_percent = sum([s['grid_distribution']['moderate_percent'] for s in all_density_stats]) / len(all_density_stats)
            avg_crowded_percent = sum([s['grid_distribution']['crowded_percent'] for s in all_density_stats]) / len(all_density_stats)
            
            density_levels_in_video = [s['density_level'] for s in all_density_stats]
            most_common_level = max(set(density_levels_in_video), key=density_levels_in_video.count) if density_levels_in_video else 'sparse'
            
            density_summary = {
                'avg_density_per_frame': round(sum([s['avg_per_grid'] for s in all_density_stats]) / len(all_density_stats), 2),
                'max_avg_single_grid': max([s['max_single_grid'] for s in all_density_stats]),
                'most_common_level': most_common_level,
                'most_common_label': self.density_levels[most_common_level]['label'],
                'avg_distribution': {
                    'sparse': round(avg_sparse_percent, 1),
                    'moderate': round(avg_moderate_percent, 1),
                    'crowded': round(avg_crowded_percent, 1)
                }
            }
        
        return {
            'total_frames': frame_count,
            'total_detections': total_detections,
            'avg_detections_per_frame': round(avg_detections, 2),
            'fps': fps,
            'resolution': f'{width}x{height}',
            'all_detections': all_detections,
            'output_path': output_path,
            'density_summary': density_summary
        }
