import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import os
import config

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ChartGenerator:
    def __init__(self):
        self.output_folder = config.Config.REPORTS_FOLDER
        self.color_palette = {
            'sparse': '#00ff87',
            'moderate': '#00a5ff',
            'crowded': '#ff4d4d',
            'primary': '#60efff',
            'secondary': '#a0a0a0',
            'background': '#1a1a2e'
        }
        
        self.style_settings = {
            'figure.facecolor': '#1a1a2e',
            'axes.facecolor': '#16213e',
            'axes.edgecolor': '#ffffff',
            'axes.labelcolor': '#ffffff',
            'text.color': '#ffffff',
            'xtick.color': '#ffffff',
            'ytick.color': '#ffffff',
            'grid.color': 'rgba(255, 255, 255, 0.1)',
            'grid.alpha': 0.3
        }
    
    def _apply_style(self):
        for key, value in self.style_settings.items():
            plt.rcParams[key] = value
    
    def generate_detection_trend_chart(
        self,
        data: List[Dict],
        output_filename: str = None,
        title: str = '检测趋势图'
    ) -> str:
        self._apply_style()
        
        if not data:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, '暂无数据', ha='center', va='center', fontsize=16)
            ax.set_title(title)
            
            if not output_filename:
                output_filename = f'trend_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            
            filepath = os.path.join(self.output_folder, output_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
            plt.close()
            
            return filepath
        
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        fig, ax1 = plt.subplots(figsize=(14, 7))
        
        color1 = self.color_palette['primary']
        ax1.set_xlabel('日期', fontsize=12)
        ax1.set_ylabel('检测次数', color=color1, fontsize=12)
        
        line1 = ax1.plot(df['date'], df['detections_count'], 
                        color=color1, linewidth=2.5, marker='o', 
                        markersize=8, label='检测次数', alpha=0.9)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.fill_between(df['date'], df['detections_count'], alpha=0.3, color=color1)
        
        ax2 = ax1.twinx()
        color2 = self.color_palette['crowded']
        ax2.set_ylabel('检测人数', color=color2, fontsize=12)
        
        line2 = ax2.plot(df['date'], df['total_people'], 
                        color=color2, linewidth=2.5, marker='s', 
                        markersize=8, label='检测人数', linestyle='--', alpha=0.9)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', 
                  facecolor='#16213e', edgecolor='white', labelcolor='white')
        
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(df)//10)))
        plt.xticks(rotation=45, ha='right')
        
        ax1.grid(True, alpha=0.3)
        
        ax1.set_title(f'{title}\n(最近 {len(df)} 天)', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if not output_filename:
            output_filename = f'trend_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        filepath = os.path.join(self.output_folder, output_filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        
        return filepath
    
    def generate_density_distribution_chart(
        self,
        distribution_data: List[Dict],
        output_filename: str = None,
        title: str = '密度等级分布'
    ) -> str:
        self._apply_style()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        if not distribution_data:
            ax1.text(0.5, 0.5, '暂无数据', ha='center', va='center', fontsize=16)
            ax1.set_title('密度分布 - 饼图')
            ax2.text(0.5, 0.5, '暂无数据', ha='center', va='center', fontsize=16)
            ax2.set_title('密度分布 - 柱状图')
            
            if not output_filename:
                output_filename = f'density_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            
            filepath = os.path.join(self.output_folder, output_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
            plt.close()
            
            return filepath
        
        levels = [d.get('density_level', d.get('level', 'unknown')) for d in distribution_data]
        counts = [d.get('count', 0) for d in distribution_data]
        
        colors = [self.color_palette.get(level, '#808080') for level in levels]
        labels_map = {
            'sparse': '稀疏 (<5人)',
            'moderate': '适中 (5-15人)',
            'crowded': '拥挤 (>15人)'
        }
        labels = [labels_map.get(level, level) for level in levels]
        
        explode = [0.05] * len(levels)
        
        wedges, texts, autotexts = ax1.pie(
            counts, 
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            explode=explode,
            shadow=True,
            textprops={'fontsize': 11}
        )
        
        for autotext in autotexts:
            autotext.set_color('#1a1a2e')
            autotext.set_fontweight('bold')
        
        ax1.set_title(f'{title} - 饼图', fontsize=14, fontweight='bold', pad=20)
        
        x_pos = np.arange(len(labels))
        bars = ax2.bar(x_pos, counts, color=colors, edgecolor='white', linewidth=2, alpha=0.8)
        
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels, rotation=15, ha='right')
        ax2.set_xlabel('密度等级', fontsize=12)
        ax2.set_ylabel('数量', fontsize=12)
        
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax2.annotate(f'{count}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=12, fontweight='bold', color='white')
        
        ax2.grid(True, axis='y', alpha=0.3)
        ax2.set_title(f'{title} - 柱状图', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if not output_filename:
            output_filename = f'density_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        filepath = os.path.join(self.output_folder, output_filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        
        return filepath
    
    def generate_hourly_distribution_chart(
        self,
        hourly_data: List[Dict],
        output_filename: str = None,
        title: str = '时段分布分析'
    ) -> str:
        self._apply_style()
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        if not hourly_data:
            ax.text(0.5, 0.5, '暂无数据', ha='center', va='center', fontsize=16)
            ax.set_title(title)
            
            if not output_filename:
                output_filename = f'hourly_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            
            filepath = os.path.join(self.output_folder, output_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
            plt.close()
            
            return filepath
        
        hours = sorted([int(d.get('hour', 0)) for d in hourly_data])
        counts = []
        
        for hour in range(24):
            found = next((d for d in hourly_data if int(d.get('hour', 0)) == hour), None)
            counts.append(found.get('count', 0) if found else 0)
        
        colors = [self.color_palette['primary'] if c > 0 else self.color_palette['secondary'] for c in counts]
        
        bars = ax.bar(range(24), counts, color=colors, edgecolor='white', linewidth=1, alpha=0.8)
        
        peak_hour = max(range(24), key=lambda h: counts[h]) if any(counts) else 0
        
        ax.axvline(x=peak_hour, color=self.color_palette['crowded'], linestyle='--', 
                  linewidth=2, alpha=0.7, label=f'高峰时段: {peak_hour}:00')
        
        ax.fill_between([peak_hour-1, peak_hour+1], [max(counts)*1.1]*2, 
                       alpha=0.2, color=self.color_palette['crowded'])
        
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right', fontsize=9)
        ax.set_xlabel('时间', fontsize=12)
        ax.set_ylabel('检测次数', fontsize=12)
        ax.set_xlim(-0.5, 23.5)
        
        ax.legend(loc='upper right', facecolor='#16213e', edgecolor='white', labelcolor='white')
        ax.grid(True, axis='y', alpha=0.3)
        
        ax.set_title(f'{title}\n(高峰时段: {peak_hour}:00, 共 {counts[peak_hour]} 次)', 
                    fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if not output_filename:
            output_filename = f'hourly_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        filepath = os.path.join(self.output_folder, output_filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        
        return filepath
    
    def generate_comprehensive_report_charts(
        self,
        statistics: Dict,
        output_prefix: str = None
    ) -> Dict[str, str]:
        if not output_prefix:
            output_prefix = f'report_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        
        charts = {}
        
        daily_trend = statistics.get('daily_trend', [])
        if daily_trend:
            charts['trend'] = self.generate_detection_trend_chart(
                daily_trend,
                f'{output_prefix}_trend.png',
                '检测趋势分析'
            )
        
        density_dist = statistics.get('density_distribution', [])
        if density_dist:
            charts['density'] = self.generate_density_distribution_chart(
                density_dist,
                f'{output_prefix}_density.png',
                '密度等级分布'
            )
        
        hourly_dist = statistics.get('hourly_distribution', [])
        if hourly_dist:
            charts['hourly'] = self.generate_hourly_distribution_chart(
                hourly_dist,
                f'{output_prefix}_hourly.png',
                '时段分布分析'
            )
        
        return charts
    
    def generate_summary_stats_figure(
        self,
        statistics: Dict,
        output_filename: str = None
    ) -> str:
        self._apply_style()
        
        fig = plt.figure(figsize=(16, 10))
        
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
        
        total_logs = statistics.get('total_logs', 0) or 0
        total_detections = statistics.get('total_detections', 0) or 0
        avg_confidence = statistics.get('avg_confidence', 0) or 0
        image_count = statistics.get('image_count', 0) or 0
        video_count = statistics.get('video_count', 0) or 0
        max_single = statistics.get('max_detections_in_single', 0) or 0
        
        stats_data = [
            ('总检测次数', f'{total_logs:,}', self.color_palette['primary']),
            ('总检测人数', f'{int(total_detections):,}', self.color_palette['crowded']),
            ('平均置信度', f'{avg_confidence*100:.1f}%', self.color_palette['moderate']),
            ('图像检测', f'{image_count:,}', '#9b59b6'),
            ('视频检测', f'{video_count:,}', '#3498db'),
            ('单次最高', f'{int(max_single):,}人', '#e74c3c')
        ]
        
        for idx, (label, value, color) in enumerate(stats_data[:3]):
            ax = fig.add_subplot(gs[0, idx])
            ax.text(0.5, 0.65, value, ha='center', va='center', 
                   fontsize=36, fontweight='bold', color=color)
            ax.text(0.5, 0.25, label, ha='center', va='center', 
                   fontsize=14, color='#a0a0a0')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            
            rect = plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, 
                                edgecolor=color, linewidth=3, alpha=0.5)
            ax.add_patch(rect)
        
        for idx, (label, value, color) in enumerate(stats_data[3:]):
            ax = fig.add_subplot(gs[1, idx])
            ax.text(0.5, 0.65, value, ha='center', va='center', 
                   fontsize=28, fontweight='bold', color=color)
            ax.text(0.5, 0.25, label, ha='center', va='center', 
                   fontsize=13, color='#a0a0a0')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            
            rect = plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, 
                                edgecolor=color, linewidth=2, alpha=0.5)
            ax.add_patch(rect)
        
        density_dist = statistics.get('density_distribution', [])
        if density_dist:
            ax_pie = fig.add_subplot(gs[2, :2])
            
            levels = [d.get('density_level', 'unknown') for d in density_dist]
            counts = [d.get('count', 0) for d in density_dist]
            colors = [self.color_palette.get(l, '#808080') for l in levels]
            labels_map = {'sparse': '稀疏', 'moderate': '适中', 'crowded': '拥挤'}
            labels = [labels_map.get(l, l) for l in levels]
            
            wedges, texts, autotexts = ax_pie.pie(counts, labels=labels, colors=colors,
                                                autopct='%1.1f%%', startangle=90,
                                                textprops={'fontsize': 11})
            for autotext in autotexts:
                autotext.set_color('#1a1a2e')
                autotext.set_fontweight('bold')
            
            ax_pie.set_title('密度分布概览', fontsize=14, fontweight='bold', pad=15)
        
        ax_info = fig.add_subplot(gs[2, 2])
        ax_info.axis('off')
        
        info_text = (
            f"📊 数据统计摘要\n"
            f"━━━━━━━━━━━━━━━\n"
            f"📅 报告生成时间\n"
            f"   {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"📈 数据覆盖范围\n"
            f"   全部历史记录\n\n"
            f"⚙️ 系统配置\n"
            f"   网格: {config.Config.DENSITY_GRID_ROWS}×{config.Config.DENSITY_GRID_COLS}\n"
            f"   阈值: {config.Config.DENSITY_THRESHOLDS}"
        )
        
        ax_info.text(0.1, 0.95, info_text, transform=ax_info.transAxes,
                    fontsize=11, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='#16213e', 
                             edgecolor='#60efff', alpha=0.8),
                    color='white')
        
        fig.suptitle('PeopleCheck 行人检测系统 - 统计报表', 
                    fontsize=20, fontweight='bold', y=0.98, color='#60efff')
        
        if not output_filename:
            output_filename = f'summary_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        filepath = os.path.join(self.output_folder, output_filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        
        return filepath
