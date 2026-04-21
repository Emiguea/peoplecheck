import os
import uuid
from pathlib import Path
import config

def get_file_extension(filename: str) -> str:
    return filename.rsplit('.', 1)[1].lower() if '.' in filename else ''

def allowed_file(filename: str) -> bool:
    ext = get_file_extension(filename)
    return ext in config.Config.ALLOWED_EXTENSIONS if ext else False

def generate_unique_filename(original_filename: str) -> str:
    ext = get_file_extension(original_filename)
    unique_id = uuid.uuid4().hex
    if ext:
        return f'{unique_id}.{ext}'
    return unique_id

def get_file_category(filename: str) -> str:
    ext = get_file_extension(filename)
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
