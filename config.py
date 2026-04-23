import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'peoplecheck-secret-key'
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
    OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), 'outputs')
    REPORTS_FOLDER = os.path.join(os.path.dirname(__file__), 'reports')
    DATABASE_PATH = os.path.join(os.path.dirname(__file__), 'data', 'detection_logs.db')
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov', 'mkv'}
    
    MODEL_NAME = 'yolov5s.pt'
    CONFIDENCE_THRESHOLD = 0.5
    NMS_IOU_THRESHOLD = 0.45
    DETECTION_CLASSES = [0]
    
    DENSITY_GRID_ROWS = 3
    DENSITY_GRID_COLS = 3
    DENSITY_THRESHOLDS = {
        'sparse': 5,
        'moderate': 15,
        'crowded': None
    }
    DENSITY_LEVELS = {
        'sparse': {'label': '稀疏', 'color': (0, 255, 0), 'range': '< 5人/区域'},
        'moderate': {'label': '适中', 'color': (0, 165, 255), 'range': '5-15人/区域'},
        'crowded': {'label': '拥挤', 'color': (0, 0, 255), 'range': '> 15人/区域'}
    }
    
    @staticmethod
    def init_app(app):
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
        os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)
        os.makedirs(os.path.dirname(Config.DATABASE_PATH), exist_ok=True)
