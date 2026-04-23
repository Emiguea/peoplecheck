import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
import config

class DetectionLogger:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.Config.DATABASE_PATH
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                file_type TEXT NOT NULL,
                original_filename TEXT,
                stored_filename TEXT,
                total_detections INTEGER DEFAULT 0,
                avg_confidence REAL DEFAULT 0.0,
                density_level TEXT,
                avg_per_grid REAL DEFAULT 0.0,
                max_single_grid INTEGER DEFAULT 0,
                resolution TEXT,
                duration_seconds REAL,
                total_frames INTEGER DEFAULT 0,
                model_name TEXT,
                detection_data TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_details (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                log_id INTEGER,
                frame_number INTEGER DEFAULT 0,
                detection_index INTEGER,
                class_name TEXT,
                confidence REAL,
                bbox_x1 INTEGER,
                bbox_y1 INTEGER,
                bbox_x2 INTEGER,
                bbox_y2 INTEGER,
                grid_id INTEGER,
                grid_level TEXT,
                FOREIGN KEY (log_id) REFERENCES detection_logs (id)
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_detection_logs_timestamp 
            ON detection_logs(timestamp)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_detection_logs_file_type 
            ON detection_logs(file_type)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_detection_details_log_id 
            ON detection_details(log_id)
        ''')
        
        conn.commit()
        conn.close()
    
    def log_image_detection(
        self, 
        original_filename: str,
        stored_filename: str,
        result: Dict[str, Any],
        model_name: str = None
    ) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        density_stats = result.get('density', {}).get('overall_stats', {})
        avg_confidence = 0.0
        
        if result.get('detections'):
            confidences = [d['confidence'] for d in result['detections']]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        detection_data_json = json.dumps(result, ensure_ascii=False, default=str)
        
        cursor.execute('''
            INSERT INTO detection_logs (
                file_type, original_filename, stored_filename,
                total_detections, avg_confidence, density_level,
                avg_per_grid, max_single_grid, model_name, detection_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            'image',
            original_filename,
            stored_filename,
            result.get('count', 0),
            avg_confidence,
            density_stats.get('density_level'),
            density_stats.get('avg_per_grid'),
            density_stats.get('max_single_grid'),
            model_name or 'yolov5s.pt',
            detection_data_json
        ))
        
        log_id = cursor.lastrowid
        
        if result.get('detections'):
            for idx, det in enumerate(result['detections']):
                bbox = det.get('bbox', {})
                
                grid_info = None
                grids = result.get('density', {}).get('grids', [])
                center_x = (bbox.get('x1', 0) + bbox.get('x2', 0)) / 2
                center_y = (bbox.get('y1', 0) + bbox.get('y2', 0)) / 2
                
                for grid in grids:
                    bounds = grid.get('bounds', {})
                    if (bounds.get('x1', 0) <= center_x < bounds.get('x2', 0) and
                        bounds.get('y1', 0) <= center_y < bounds.get('y2', 0)):
                        grid_info = grid
                        break
                
                cursor.execute('''
                    INSERT INTO detection_details (
                        log_id, frame_number, detection_index,
                        class_name, confidence,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        grid_id, grid_level
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    log_id,
                    0,
                    idx,
                    det.get('class', 'person'),
                    det.get('confidence', 0),
                    bbox.get('x1', 0),
                    bbox.get('y1', 0),
                    bbox.get('x2', 0),
                    bbox.get('y2', 0),
                    grid_info.get('grid_id') if grid_info else None,
                    grid_info.get('level') if grid_info else None
                ))
        
        conn.commit()
        conn.close()
        
        return log_id
    
    def log_video_detection(
        self,
        original_filename: str,
        stored_filename: str,
        result: Dict[str, Any],
        model_name: str = None
    ) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        density_summary = result.get('density_summary', {})
        
        cursor.execute('''
            INSERT INTO detection_logs (
                file_type, original_filename, stored_filename,
                total_detections, avg_confidence, density_level,
                avg_per_grid, max_single_grid, resolution,
                duration_seconds, total_frames, model_name, detection_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            'video',
            original_filename,
            stored_filename,
            result.get('total_detections', 0),
            result.get('avg_detections_per_frame', 0),
            density_summary.get('most_common_level'),
            density_summary.get('avg_density_per_frame'),
            density_summary.get('max_avg_single_grid'),
            result.get('resolution'),
            result.get('total_frames', 0) / result.get('fps', 1) if result.get('fps') else None,
            result.get('total_frames', 0),
            model_name or 'yolov5s.pt',
            json.dumps(result, ensure_ascii=False, default=str)
        ))
        
        log_id = cursor.lastrowid
        
        all_detections = result.get('all_detections', [])
        for frame_data in all_detections:
            frame_num = frame_data.get('frame', 0)
            
            for idx, det in enumerate(frame_data.get('detections', [])):
                bbox = det.get('bbox', {})
                
                grid_info = None
                density = frame_data.get('density')
                if density and density.get('grids'):
                    center_x = (bbox.get('x1', 0) + bbox.get('x2', 0)) / 2
                    center_y = (bbox.get('y1', 0) + bbox.get('y2', 0)) / 2
                    
                    for grid in density.get('grids', []):
                        bounds = grid.get('bounds', {})
                        if (bounds.get('x1', 0) <= center_x < bounds.get('x2', 0) and
                            bounds.get('y1', 0) <= center_y < bounds.get('y2', 0)):
                            grid_info = grid
                            break
                
                cursor.execute('''
                    INSERT INTO detection_details (
                        log_id, frame_number, detection_index,
                        class_name, confidence,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        grid_id, grid_level
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    log_id,
                    frame_num,
                    idx,
                    det.get('class', 'person'),
                    det.get('confidence', 0),
                    bbox.get('x1', 0),
                    bbox.get('y1', 0),
                    bbox.get('x2', 0),
                    bbox.get('y2', 0),
                    grid_info.get('grid_id') if grid_info else None,
                    grid_info.get('level') if grid_info else None
                ))
        
        conn.commit()
        conn.close()
        
        return log_id
    
    def get_logs(
        self,
        limit: int = 100,
        offset: int = 0,
        file_type: str = None,
        start_date: str = None,
        end_date: str = None
    ) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        query = '''
            SELECT * FROM detection_logs 
            WHERE 1=1
        '''
        params = []
        
        if file_type:
            query += ' AND file_type = ?'
            params.append(file_type)
        
        if start_date:
            query += ' AND timestamp >= ?'
            params.append(start_date)
        
        if end_date:
            query += ' AND timestamp <= ?'
            params.append(end_date)
        
        query += ' ORDER BY timestamp DESC LIMIT ? OFFSET ?'
        params.extend([limit, offset])
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        logs = [dict(row) for row in rows]
        
        conn.close()
        
        return logs
    
    def get_log_by_id(self, log_id: int) -> Optional[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM detection_logs WHERE id = ?', (log_id,))
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return None
        
        log = dict(row)
        
        cursor.execute('SELECT * FROM detection_details WHERE log_id = ?', (log_id,))
        details = [dict(detail_row) for detail_row in cursor.fetchall()]
        
        log['details'] = details
        
        conn.close()
        
        return log
    
    def get_statistics(self, start_date: str = None, end_date: str = None) -> Dict:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        where_clause = ''
        params = []
        subquery_params = []
        
        if start_date or end_date:
            where_clause = 'WHERE '
            conditions = []
            
            if start_date:
                conditions.append('timestamp >= ?')
                params.append(start_date)
            
            if end_date:
                conditions.append('timestamp <= ?')
                params.append(end_date)
            
            where_clause += ' AND '.join(conditions)
            subquery_params = params.copy()
        
        cursor.execute(f'''
            SELECT 
                COUNT(*) as total_logs,
                SUM(CASE WHEN file_type='image' THEN 1 ELSE 0 END) as image_count,
                SUM(CASE WHEN file_type='video' THEN 1 ELSE 0 END) as video_count,
                SUM(total_detections) as total_detections,
                AVG(avg_confidence) as avg_confidence,
                MAX(total_detections) as max_detections_in_single,
                AVG(CASE WHEN file_type='video' THEN total_frames END) as avg_video_frames
            FROM detection_logs {where_clause}
        ''', params)
        
        stats = dict(cursor.fetchone())
        
        all_params_for_subquery = params + subquery_params if subquery_params else params
        
        cursor.execute(f'''
            SELECT 
                density_level,
                COUNT(*) as count,
                ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detection_logs {where_clause}), 1) as percentage
            FROM detection_logs {where_clause}
            GROUP BY density_level
        ''', all_params_for_subquery)
        
        stats['density_distribution'] = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute(f'''
            SELECT 
                DATE(timestamp) as date,
                COUNT(*) as detections_count,
                SUM(total_detections) as total_people
            FROM detection_logs {where_clause}
            GROUP BY DATE(timestamp)
            ORDER BY date DESC
            LIMIT 30
        ''', params)
        
        stats['daily_trend'] = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute(f'''
            SELECT 
                strftime('%H', timestamp) as hour,
                COUNT(*) as count
            FROM detection_logs {where_clause}
            GROUP BY hour
            ORDER BY hour
        ''', params)
        
        stats['hourly_distribution'] = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return stats
    
    def delete_log(self, log_id: int) -> bool:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM detection_details WHERE log_id = ?', (log_id,))
            cursor.execute('DELETE FROM detection_logs WHERE id = ?', (log_id,))
            
            conn.commit()
            conn.close()
            
            return True
        except Exception as e:
            print(f"删除日志失败: {e}")
            return False
    
    def clear_old_logs(self, days: int = 30) -> int:
        from datetime import datetime, timedelta
        
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT id FROM detection_logs WHERE timestamp < ?', (cutoff_date,))
        old_ids = [row[0] for row in cursor.fetchall()]
        
        if old_ids:
            placeholders = ','.join(['?'] * len(old_ids))
            cursor.execute(f'DELETE FROM detection_details WHERE log_id IN ({placeholders})', old_ids)
            cursor.execute(f'DELETE FROM detection_logs WHERE id IN ({placeholders})', old_ids)
        
        conn.commit()
        deleted_count = len(old_ids)
        conn.close()
        
        return deleted_count
