"""拓扑图可视化模块

使用matplotlib/networkx生成拓扑图可视化，D3.js生成交互式HTML图。
"""
import json
from pathlib import Path
from typing import Optional, List, Set

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import networkx as nx

from .graph_builder import TopologyBuilder
from .models import EventType, RelationType
from .anomaly_detectors import AnomalyReport
from .config import TEMPLATES_DIR, setup_logger

logger = setup_logger(__name__)


# 事件类型颜色映射
EVENT_TYPE_COLORS = {
    "SYMPTOM": "#3498db",      # 蓝色
    "EXAM": "#9b59b6",          # 紫色
    "DIAGNOSIS": "#e74c3c",    # 红色
    "TREATMENT": "#2ecc71",     # 绿色
    "SURGERY": "#e67e22",      # 橙色
    "NURSING": "#1abc9c",      # 青色
    "OTHER": "#95a5a6",        # 灰色
}

# 关系类型颜色映射
RELATION_TYPE_COLORS = {
    "BEFORE": "#7f8c8d",
    "AFTER": "#7f8c8d",
    "CAUSAL": "#e74c3c",
    "RESULT": "#27ae60",
    "CONTAINS": "#9b59b6",
    "SUPPORTS": "#3498db",
    "OPPOSES": "#e74c3c",
}

# 异常节点/边颜色
ANOMALY_NODE_COLOR = "#e74c3c"
ANOMALY_EDGE_COLOR = "#c0392b"


class GraphVisualizer:
    """拓扑图可视化器

    将临床事件拓扑图渲染为静态图像（PNG）和交互式HTML。
    """

    def __init__(self, topology_builder: TopologyBuilder):
        """初始化可视化器。

        Args:
            topology_builder: TopologyBuilder图构建器实例
        """
        self.builder = topology_builder
        self.graph = topology_builder.graph
        self.anomaly_report: Optional[AnomalyReport] = None
        self._anomaly_nodes: Set[str] = set()
        self._anomaly_edges: Set[tuple] = set()

    def highlight_anomalies(self, anomaly_report: AnomalyReport) -> None:
        """高亮显示异常节点和边。

        Args:
            anomaly_report: 异常检测报告
        """
        self.anomaly_report = anomaly_report
        self._anomaly_nodes = set()
        self._anomaly_edges = set()

        # 从环异常中提取节点和边
        for cycle in anomaly_report.cycle_anomalies:
            self._anomaly_nodes.update(cycle.nodes)
            for edge in cycle.edges:
                self._anomaly_edges.add(edge)

        # 从孤立节点异常中提取节点
        for isolated in anomaly_report.isolated_node_anomalies:
            self._anomaly_nodes.add(isolated.node_id)

        # 从过长路径异常中提取节点
        for path_anom in anomaly_report.long_path_anomalies:
            self._anomaly_nodes.update(path_anom.path)

        # 从反常关系异常中提取边
        for rel_anom in anomaly_report.anomalous_relation_anomalies:
            self._anomaly_edges.add((rel_anom.source_id, rel_anom.target_id))

        logger.info(f"Highlighted {len(self._anomaly_nodes)} anomaly nodes and "
                   f"{len(self._anomaly_edges)} anomaly edges")

    def plot_graph(
        self,
        figsize: tuple = (14, 10),
        title: str = "临床事件拓扑图",
        show_labels: bool = True,
        show_legend: bool = True,
        save_path: Optional[str] = None
    ) -> matplotlib.pyplot.Figure:
        """绘制拓扑图静态图（matplotlib）。

        Args:
            figsize: 图像尺寸 (width, height)
            title: 图像标题
            show_labels: 是否显示节点标签
            show_legend: 是否显示图例
            save_path: 保存路径（可选）

        Returns:
            matplotlib Figure对象
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        ax.set_facecolor('#fafafa')
        fig.patch.set_facecolor('white')

        # 如果图为空，绘制空图
        if self.graph.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "图中无节点", ha='center', va='center',
                   fontsize=16, transform=ax.transAxes)
            ax.set_title(title, fontsize=16, pad=20)
            ax.axis('off')
            plt.tight_layout()
            if save_path:
                fig.savefig(save_path, bbox_inches='tight', dpi=100)
                logger.info(f"Saved empty graph to {save_path}")
            return fig

        # 使用spring布局
        try:
            pos = nx.spring_layout(self.graph, k=2, iterations=50, seed=42)
        except Exception:
            pos = nx.circular_layout(self.graph)

        # 分离正常节点和异常节点
        normal_nodes = [n for n in self.graph.nodes() if n not in self._anomaly_nodes]
        anomaly_nodes = list(self._anomaly_nodes)

        # 绘制正常节点
        node_colors_normal = []
        for node in normal_nodes:
            event_type = self.graph.nodes[node].get('event_type', 'OTHER')
            node_colors_normal.append(EVENT_TYPE_COLORS.get(event_type, '#95a5a6'))

        nx.draw_networkx_nodes(
            self.graph, pos,
            nodelist=normal_nodes,
            node_color=node_colors_normal,
            node_size=800,
            alpha=0.8,
            ax=ax
        )

        # 绘制异常节点（红色高亮）
        if anomaly_nodes:
            nx.draw_networkx_nodes(
                self.graph, pos,
                nodelist=anomaly_nodes,
                node_color=ANOMALY_NODE_COLOR,
                node_size=900,
                alpha=0.9,
                linewidths=3,
                edgecolors='#c0392b',
                ax=ax
            )

        # 绘制正常边
        normal_edges = [(s, t) for s, t in self.graph.edges()
                       if (s, t) not in self._anomaly_edges]
        anomaly_edges = list(self._anomaly_edges)

        if normal_edges:
            nx.draw_networkx_edges(
                self.graph, pos,
                edgelist=normal_edges,
                edge_color='#999',
                alpha=0.5,
                arrows=True,
                arrowsize=15,
                connectionstyle="arc3,rad=0.1",
                ax=ax
            )

        # 绘制异常边（红色高亮）
        if anomaly_edges:
            nx.draw_networkx_edges(
                self.graph, pos,
                edgelist=anomaly_edges,
                edge_color=ANOMALY_EDGE_COLOR,
                alpha=0.8,
                arrows=True,
                arrowsize=15,
                width=2.5,
                connectionstyle="arc3,rad=0.1",
                ax=ax
            )

        # 绘制标签
        if show_labels:
            labels = {n: self.graph.nodes[n].get('name', n)
                     for n in self.graph.nodes()}
            nx.draw_networkx_labels(
                self.graph, pos,
                labels=labels,
                font_size=8,
                font_color='#333',
                ax=ax
            )

        # 绘制图例
        if show_legend:
            legend_elements = []
            from matplotlib.patches import Patch
            from matplotlib.lines import Line2D

            # 事件类型图例
            for event_type, color in EVENT_TYPE_COLORS.items():
                legend_elements.append(
                    Patch(facecolor=color, edgecolor='white', label=event_type)
                )

            # 异常节点图例
            if anomaly_nodes:
                legend_elements.append(
                    Patch(facecolor=ANOMALY_NODE_COLOR, edgecolor='#c0392b',
                         linewidth=2, label='异常节点')
                )

            ax.legend(handles=legend_elements, loc='upper left',
                     fontsize=8, framealpha=0.9)

        # 设置标题和样式
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        plt.tight_layout()

        # 保存图像
        if save_path:
            fig.savefig(save_path, bbox_inches='tight', dpi=150)
            logger.info(f"Saved graph to {save_path}")

        return fig

    def export_html(
        self,
        output_path: Optional[str] = None,
        anomaly_report: Optional[AnomalyReport] = None,
        narrative: Optional[str] = None
    ) -> str:
        """导出为D3.js交互式HTML报告。

        Args:
            output_path: 输出文件路径
            anomaly_report: 异常检测报告（用于高亮异常）
            narrative: LLM叙述性分析文本

        Returns:
            生成的HTML内容
        """
        if output_path is None:
            output_path = str(TEMPLATES_DIR / "report_template.html")

        # 如果提供了异常报告，更新高亮
        if anomaly_report is not None:
            self.highlight_anomalies(anomaly_report)

        # 准备图数据
        graph_dict = self.builder.to_dict()

        # 添加异常信息
        graph_dict["anomaly_nodes"] = list(self._anomaly_nodes)
        graph_dict["anomaly_edges"] = [
            {"source": s, "target": t} for s, t in self._anomaly_edges
        ]

        # 添加异常详情
        if anomaly_report is not None:
            anomalies = []

            # 环异常
            for cycle in anomaly_report.cycle_anomalies:
                severity_label = self._severity_to_label(cycle.severity)
                anomalies.append({
                    "type": "环状异常",
                    "severity": severity_label,
                    "description": cycle.explanation or f"检测到包含{len(cycle.nodes)}个节点的环状结构"
                })

            # 孤立节点异常
            for isolated in anomaly_report.isolated_node_anomalies:
                severity_label = self._severity_to_label(isolated.severity)
                anomalies.append({
                    "type": "孤立节点",
                    "severity": severity_label,
                    "description": isolated.explanation or f"节点'{isolated.event_name}'无连接"
                })

            # 过长路径异常
            for path_anom in anomaly_report.long_path_anomalies:
                severity_label = self._severity_to_label(path_anom.severity)
                anomalies.append({
                    "type": "过长路径",
                    "severity": severity_label,
                    "description": path_anom.explanation or f"路径包含{path_anom.path_length}个节点"
                })

            # 反常关系异常
            for rel_anom in anomaly_report.anomalous_relation_anomalies:
                severity_label = self._severity_to_label(rel_anom.severity)
                anomalies.append({
                    "type": "反常关系",
                    "severity": severity_label,
                    "description": rel_anom.reason
                })

            graph_dict["anomalies"] = anomalies

        # 添加叙述性分析
        graph_dict["narrative"] = narrative or "暂无叙述性分析"

        # 读取HTML模板
        template_path = TEMPLATES_DIR / "report_template.html"
        if template_path.exists():
            with open(template_path, "r", encoding="utf-8") as f:
                html_content = f.read()
        else:
            logger.warning(f"Template not found at {template_path}, using minimal template")
            html_content = self._minimal_html_template()

        # 替换图数据占位符
        graph_json = json.dumps(graph_dict, ensure_ascii=False)
        html_content = html_content.replace("__GRAPH_DATA__", graph_json)

        # 写入输出文件
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"Exported interactive HTML to {output_path}")
        return html_content

    def export_png(
        self,
        output_path: str,
        anomaly_report: Optional[AnomalyReport] = None,
        figsize: tuple = (14, 10),
        title: str = "临床事件拓扑图"
    ) -> None:
        """导出为PNG静态图像。

        Args:
            output_path: 输出文件路径
            anomaly_report: 异常检测报告（用于高亮异常）
            figsize: 图像尺寸
            title: 图像标题
        """
        if anomaly_report is not None:
            self.highlight_anomalies(anomaly_report)

        self.plot_graph(
            figsize=figsize,
            title=title,
            show_labels=True,
            show_legend=True,
            save_path=output_path
        )
        logger.info(f"Exported PNG to {output_path}")

    def _severity_to_label(self, severity: float) -> str:
        """将严重度数值转换为标签。

        Args:
            severity: 严重度 (0-1)

        Returns:
            'high', 'medium', 或 'low'
        """
        if severity >= 0.7:
            return "high"
        elif severity >= 0.4:
            return "medium"
        else:
            return "low"

    def _minimal_html_template(self) -> str:
        """生成最小HTML模板（当模板文件不存在时）。

        Returns:
            HTML字符串
        """
        graph_data = self.builder.to_dict()
        graph_data["anomaly_nodes"] = list(self._anomaly_nodes)
        graph_data["anomaly_edges"] = [{"source": s, "target": t}
                                        for s, t in self._anomaly_edges]
        graph_data["anomalies"] = []
        graph_data["narrative"] = "暂无叙述性分析"

        return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>临床事件拓扑图分析报告</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
</head>
<body>
    <h1>临床事件拓扑图分析报告</h1>
    <div id="graph"></div>
    <script>
        const graphData = {json.dumps(graph_data, ensure_ascii=False)};
        document.getElementById('graph').textContent = JSON.stringify(graphData, null, 2);
    </script>
</body>
</html>"""

    def get_figure(
        self,
        anomaly_report: Optional[AnomalyReport] = None,
        figsize: tuple = (14, 10)
    ):
        """获取matplotlib Figure对象（供进一步自定义）。

        Args:
            anomaly_report: 异常检测报告
            figsize: 图像尺寸

        Returns:
            matplotlib Figure
        """
        if anomaly_report is not None:
            self.highlight_anomalies(anomaly_report)

        return self.plot_graph(figsize=figsize, show_labels=True, show_legend=True)