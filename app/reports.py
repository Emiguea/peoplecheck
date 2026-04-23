import os
import csv
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils.dataframe import dataframe_to_rows
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import inch, cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

import config


class ReportExporter:
    def __init__(self):
        self.output_folder = config.Config.REPORTS_FOLDER
        
        self.style_config = {
            'header_font': ('Helvetica-Bold', 14),
            'subheader_font': ('Helvetica-Bold', 12),
            'normal_font': ('Helvetica', 10),
            'title_color': (0.376, 0.937, 1.0),
            'header_bg': (0.102, 0.129, 0.180),
            'row_alt_bg': (0.098, 0.129, 0.243),
            'border_color': (0.376, 0.937, 1.0)
        }
    
    def export_to_csv(
        self,
        data: List[Dict],
        output_filename: str = None,
        include_headers: bool = True
    ) -> str:
        if not output_filename:
            output_filename = f'export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        
        filepath = os.path.join(self.output_folder, output_filename)
        
        if not data:
            with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['No Data Available'])
            return filepath
        
        all_keys = set()
        for item in data:
            all_keys.update(item.keys())
        
        fieldnames = sorted(list(all_keys))
        
        with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if include_headers:
                writer.writeheader()
            
            for row in data:
                clean_row = {}
                for key, value in row.items():
                    if isinstance(value, (dict, list)):
                        clean_row[key] = json.dumps(value, ensure_ascii=False)
                    else:
                        clean_row[key] = value
                
                writer.writerow(clean_row)
        
        return filepath
    
    def export_to_excel(
        self,
        logs_data: List[Dict],
        statistics: Dict = None,
        output_filename: str = None
    ) -> str:
        if not EXCEL_AVAILABLE:
            raise ImportError("openpyxl库未安装，请运行: pip install openpyxl")
        
        if not output_filename:
            output_filename = f'report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
        
        filepath = os.path.join(self.output_folder, output_filename)
        
        wb = Workbook()
        
        ws_summary = wb.active
        ws_summary.title = '统计摘要'
        
        header_fill = PatternFill(start_color='1A1A2E', end_color='1A1A2E', fill_type='solid')
        alt_fill = PatternFill(start_color='16213E', end_color='16213E', fill_type='solid')
        border = Border(
            left=Side(style='thin', color='60EFFF'),
            right=Side(style='thin', color='60EFFF'),
            top=Side(style='thin', color='60EFFF'),
            bottom=Side(style='thin', color='60EFFF')
        )
        header_font = Font(name='Arial', size=12, bold=True, color='60EFFF')
        normal_font = Font(name='Arial', size=10, color='FFFFFF')
        
        title_cell = ws_summary['A1']
        title_cell.value = 'PeopleCheck 行人检测系统 - 统计报表'
        title_cell.font = Font(name='Arial', size=16, bold=True, color='60EFFF')
        ws_summary.merge_cells('A1:D1')
        
        ws_summary['A2'] = f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        ws_summary['A2'].font = normal_font
        
        if statistics:
            stats_rows = [
                ['指标', '数值'],
                ['总检测次数', statistics.get('total_logs', 0)],
                ['图像检测数', statistics.get('image_count', 0)],
                ['视频检测数', statistics.get('video_count', 0)],
                ['总检测人数', int(statistics.get('total_detections', 0))],
                ['平均置信度', f"{statistics.get('avg_confidence', 0)*100:.1f}%"],
                ['单次最高检测', int(statistics.get('max_detections_in_single', 0))],
            ]
            
            for row_idx, row_data in enumerate(stats_rows, start=4):
                for col_idx, value in enumerate(row_data, start=1):
                    cell = ws_summary.cell(row=row_idx, column=col_idx, value=value)
                    cell.border = border
                    
                    if row_idx == 4:
                        cell.fill = header_fill
                        cell.font = header_font
                    else:
                        cell.font = normal_font
                        if row_idx % 2 == 1:
                            cell.fill = alt_fill
            
            density_dist = statistics.get('density_distribution', [])
            if density_dist:
                start_row = len(stats_rows) + 6
                
                density_header = ws_summary.cell(row=start_row, column=1, value='密度等级分布')
                density_header.font = header_font
                ws_summary.merge_cells(f'A{start_row}:B{start_row}')
                
                density_rows = [
                    ['等级', '数量', '占比'],
                ]
                
                level_names = {'sparse': '稀疏', 'moderate': '适中', 'crowded': '拥挤'}
                for d in density_dist:
                    level = d.get('density_level', d.get('level', 'unknown'))
                    density_rows.append([
                        level_names.get(level, level),
                        d.get('count', 0),
                        f"{d.get('percentage', 0)}%"
                    ])
                
                for row_idx, row_data in enumerate(density_rows, start=start_row+1):
                    for col_idx, value in enumerate(row_data, start=1):
                        cell = ws_summary.cell(row=row_idx, column=col_idx, value=value)
                        cell.border = border
                        
                        if row_idx == start_row + 1:
                            cell.fill = header_fill
                            cell.font = header_font
                        else:
                            cell.font = normal_font
                            if row_idx % 2 == 0:
                                cell.fill = alt_fill
        
        ws_logs = wb.create_sheet(title='检测日志')
        
        if logs_data:
            df = pd.DataFrame(logs_data)
            
            exclude_cols = ['detection_data']
            df_export = df.drop(columns=[c for c in exclude_cols if c in df.columns], errors='ignore')
            
            headers = list(df_export.columns)
            
            for col_idx, header in enumerate(headers, start=1):
                cell = ws_logs.cell(row=1, column=col_idx, value=header)
                cell.fill = header_fill
                cell.font = header_font
                cell.border = border
                cell.alignment = Alignment(horizontal='center')
            
            for row_idx, row_data in enumerate(df_export.values, start=2):
                for col_idx, value in enumerate(row_data, start=1):
                    if isinstance(value, (dict, list)):
                        value = json.dumps(value, ensure_ascii=False)
                    
                    cell = ws_logs.cell(row=row_idx, column=col_idx, value=str(value) if value is not None else '')
                    cell.font = normal_font
                    cell.border = border
                    
                    if row_idx % 2 == 0:
                        cell.fill = alt_fill
            
            for col_idx in range(1, len(headers) + 1):
                ws_logs.column_dimensions[ws_utils.get_column_letter(col_idx)].width = 15
        
        wb.save(filepath)
        
        return filepath
    
    def export_to_pdf(
        self,
        statistics: Dict,
        chart_paths: Dict[str, str] = None,
        output_filename: str = None
    ) -> str:
        if not PDF_AVAILABLE:
            raise ImportError("reportlab库未安装，请运行: pip install reportlab")
        
        if not output_filename:
            output_filename = f'report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        
        filepath = os.path.join(self.output_folder, output_filename)
        
        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            rightMargin=1*cm,
            leftMargin=1*cm,
            topMargin=1*cm,
            bottomMargin=1*cm
        )
        
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=self._to_color('#60efff'),
            alignment=TA_CENTER,
            spaceAfter=30
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=self._to_color('#60efff'),
            spaceBefore=20,
            spaceAfter=10
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=11,
            textColor=self._to_color('#ffffff'),
            spaceAfter=5
        )
        
        elements = []
        
        elements.append(Paragraph('PeopleCheck 行人检测系统', title_style))
        elements.append(Paragraph('统计分析报表', ParagraphStyle(
            'Subtitle',
            parent=styles['Normal'],
            fontSize=14,
            textColor=self._to_color('#a0a0a0'),
            alignment=TA_CENTER,
            spaceAfter=20
        )))
        
        elements.append(Paragraph(f'报告生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', normal_style))
        elements.append(Spacer(1, 20))
        
        elements.append(Paragraph('一、核心指标概览', heading_style))
        
        core_stats = [
            ['指标名称', '数值', '说明'],
            ['总检测次数', str(statistics.get('total_logs', 0)), '所有检测记录总数'],
            ['图像检测数', str(statistics.get('image_count', 0)), '静态图像检测次数'],
            ['视频检测数', str(statistics.get('video_count', 0)), '视频文件检测次数'],
            ['总检测人数', str(int(statistics.get('total_detections', 0))), '累计检测到的行人总数'],
            ['平均置信度', f"{statistics.get('avg_confidence', 0)*100:.1f}%", '平均检测置信度'],
            ['单次最高检测', str(int(statistics.get('max_detections_in_single', 0))), '单次检测最多人数'],
        ]
        
        table = Table(core_stats, colWidths=[4*cm, 3*cm, 7*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self._to_color('#1a1a2e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), self._to_color('#60efff')),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), self._to_color('#16213e')),
            ('TEXTCOLOR', (0, 1), (-1, -1), self._to_color('#ffffff')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, self._to_color('#60efff')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self._to_color('#16213e'), self._to_color('#1a2332')])
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 30))
        
        elements.append(Paragraph('二、密度等级分布', heading_style))
        
        density_dist = statistics.get('density_distribution', [])
        if density_dist:
            level_names = {'sparse': '稀疏 (<5人/区域)', 'moderate': '适中 (5-15人/区域)', 'crowded': '拥挤 (>15人/区域)'}
            
            density_data = [['密度等级', '检测次数', '占比']]
            for d in density_dist:
                level = d.get('density_level', d.get('level', 'unknown'))
                density_data.append([
                    level_names.get(level, level),
                    str(d.get('count', 0)),
                    f"{d.get('percentage', 0)}%"
                ])
            
            density_table = Table(density_data, colWidths=[6*cm, 4*cm, 4*cm])
            density_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self._to_color('#1a1a2e')),
                ('TEXTCOLOR', (0, 0), (-1, 0), self._to_color('#60efff')),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), self._to_color('#16213e')),
                ('TEXTCOLOR', (0, 1), (-1, -1), self._to_color('#ffffff')),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 1, self._to_color('#60efff')),
            ]))
            
            elements.append(density_table)
        else:
            elements.append(Paragraph('暂无密度分布数据', normal_style))
        
        elements.append(Spacer(1, 30))
        
        if chart_paths:
            elements.append(Paragraph('三、可视化图表', heading_style))
            
            chart_labels = {
                'trend': '检测趋势图',
                'density': '密度分布图',
                'hourly': '时段分布图',
                'summary': '综合统计图'
            }
            
            for chart_key, chart_path in chart_paths.items():
                if os.path.exists(chart_path):
                    try:
                        img = RLImage(chart_path, width=16*cm, height=9*cm)
                        label = chart_labels.get(chart_key, chart_key)
                        
                        elements.append(Paragraph(label, ParagraphStyle(
                            'ChartLabel',
                            parent=normal_style,
                            fontSize=12,
                            fontName='Helvetica-Bold',
                            spaceBefore=15,
                            spaceAfter=5
                        )))
                        elements.append(img)
                        elements.append(Spacer(1, 15))
                    except Exception as e:
                        print(f"添加图片失败 {chart_path}: {e}")
        
        elements.append(Spacer(1, 30))
        elements.append(Paragraph('四、系统信息', heading_style))
        
        system_info = [
            ['配置项', '值'],
            ['网格配置', f'{config.Config.DENSITY_GRID_ROWS}×{config.Config.DENSITY_GRID_COLS}'],
            ['稀疏阈值', f'< {config.Config.DENSITY_THRESHOLDS["sparse"]} 人/区域'],
            ['适中范围', f'{config.Config.DENSITY_THRESHOLDS["sparse"]}-{config.Config.DENSITY_THRESHOLDS["moderate"]} 人/区域'],
            ['拥挤阈值', f'> {config.Config.DENSITY_THRESHOLDS["moderate"]} 人/区域'],
            ['模型名称', config.Config.MODEL_NAME],
            ['置信度阈值', f'{config.Config.CONFIDENCE_THRESHOLD}'],
        ]
        
        sys_table = Table(system_info, colWidths=[5*cm, 8*cm])
        sys_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self._to_color('#1a1a2e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), self._to_color('#60efff')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), self._to_color('#16213e')),
            ('TEXTCOLOR', (0, 1), (-1, -1), self._to_color('#ffffff')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, self._to_color('#60efff')),
        ]))
        
        elements.append(sys_table)
        
        doc.build(elements)
        
        return filepath
    
    def _to_color(self, hex_color: str):
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        return (r, g, b)
    
    def generate_complete_report(
        self,
        logs_data: List[Dict],
        statistics: Dict,
        output_prefix: str = None
    ) -> Dict[str, str]:
        if not output_prefix:
            prefix = f'full_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        else:
            prefix = output_prefix
        
        results = {}
        
        try:
            csv_path = self.export_to_csv(logs_data, f'{prefix}.csv')
            results['csv'] = {
                'path': csv_path,
                'filename': os.path.basename(csv_path),
                'format': 'CSV',
                'size': os.path.getsize(csv_path)
            }
        except Exception as e:
            results['csv'] = {'error': str(e)}
        
        try:
            excel_path = self.export_to_excel(logs_data, statistics, f'{prefix}.xlsx')
            results['excel'] = {
                'path': excel_path,
                'filename': os.path.basename(excel_path),
                'format': 'Excel',
                'size': os.path.getsize(excel_path)
            }
        except Exception as e:
            results['excel'] = {'error': str(e)}
        
        return results
