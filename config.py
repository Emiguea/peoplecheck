import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'peoplecheck-secret-key'
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
    OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), 'outputs')
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov', 'mkv'}
    
    MODEL_NAME = 'yolov5s.pt'
    CONFIDENCE_THRESHOLD = 0.5
    NMS_IOU_THRESHOLD = 0.45
    DETECTION_CLASSES = [0]
    
    @staticmethod
    def init_app(app):
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
