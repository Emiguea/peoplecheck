import os
import uuid
from werkzeug.utils import secure_filename
from pathlib import Path
import config

def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.Config.ALLOWED_EXTENSIONS

def generate_unique_filename(original_filename: str) -> str:
    ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else ''
    unique_id = uuid.uuid4().hex
    if ext:
        return f'{unique_id}.{ext}'
    return unique_id

def get_file_category(filename: str) -> str:
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    image_exts = {'png', 'jpg', 'jpeg'}
    video_exts = {'mp4', 'avi', 'mov', 'mkv'}
    
    if ext in image_exts:
        return 'image'
    elif ext in video_exts:
        return 'video'
    else:
        return 'unknown'

def clean_old_files(folder: str, max_age_hours: int = 24):
    import time
    now = time.time()
    cutoff = now - (max_age_hours * 3600)
    
    folder_path = Path(folder)
    if not folder_path.exists():
        return
    
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            if file_path.stat().st_mtime < cutoff:
                file_path.unlink()
