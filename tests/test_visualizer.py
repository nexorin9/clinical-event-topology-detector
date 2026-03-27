"""测试拓扑图可视化模块"""
import json
import tempfile
from pathlib import Path

import pytest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from src.graph_builder import TopologyBuilder
from src.visualizer import GraphVisualizer, EVENT_TYPE_COLORS, ANOMALY_NODE_COLOR
from src.models import ClinicalEvent, EventRelation, EventType, RelationType
from src.anomaly_detectors import (
    CycleAnomaly, IsolatedNodeAnomaly, LongPathAnomaly,
    AnomalousRelationAnomaly, AnomalyReport
)


class TestGraphVisualizer:
    """GraphVisualizer测试类"""

    def setup_method(self):
        """每个测试方法前创建新的拓扑图构建器"""
        self.builder = TopologyBuilder()

    def _add_sample_events_and_relations(self):
        """添加示例事件和关系"""
        events = [
            ClinicalEvent(id="e1", event_type=EventType.SYMPTOM, name="头痛", confidence=0.9),
            ClinicalEvent(id="e2", event_type=EventType.EXAM, name="CT检查", confidence=0.9),
            ClinicalEvent(id="e3", event_type=EventType.DIAGNOSIS, name="脑肿瘤", confidence=0.8),
            ClinicalEvent(id="e4", event_type=EventType.TREATMENT, name="手术", confidence=0.9),
            ClinicalEvent(id="e5", event_type=EventType.SYMPTOM, name="恶心", confidence=0.7),
        ]
        relations = [
            EventRelation(id="r1", source_id="e1", target_id="e2",
                         relation_type=RelationType.CAUSAL, strength=0.8),
            EventRelation(id="r2", source_id="e2", target_id="e3",
                         relation_type=RelationType.SUPPORTS, strength=0.9),
            EventRelation(id="r3", source_id="e3", target_id="e4",
                         relation_type=RelationType.CAUSAL, strength=0.9),
            EventRelation(id="r4", source_id="e5", target_id="e3",
                         relation_type=RelationType.CAUSAL, strength=0.6),
        ]
        self.builder.add_events(events)
        self.builder.add_relations(relations)
        return events, relations

    def test_init(self):
        """测试初始化"""
        viz = GraphVisualizer(self.builder)
        assert viz.builder is self.builder
        assert viz.graph is self.builder.graph
        assert viz.anomaly_report is None
        assert len(viz._anomaly_nodes) == 0
        assert len(viz._anomaly_edges) == 0

    def test_plot_graph_empty(self):
        """测试空图绘制"""
        viz = GraphVisualizer(self.builder)
        fig = viz.plot_graph(title="Empty Graph Test")
        assert fig is not None
        assert len(fig.axes) == 1
        plt.close(fig)

    def test_plot_graph_with_data(self):
        """测试带数据的图绘制"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            save_path = f.name

        fig = viz.plot_graph(
            title="Test Graph",
            save_path=save_path
        )
        assert fig is not None
        plt.close(fig)
        try:
            Path(save_path).unlink()
        except PermissionError:
            # On Windows, file may still be locked briefly after close
            import time
            time.sleep(0.1)
            Path(save_path).unlink(missing_ok=True)

    def test_plot_graph_no_save(self):
        """测试不保存的图绘制"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)
        fig = viz.plot_graph(title="No Save Test", show_labels=True, show_legend=True)
        assert fig is not None
        plt.close(fig)

    def test_highlight_anomalies_cycle(self):
        """测试环异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        # 创建环异常
        anomaly_report = AnomalyReport(
            cycle_anomalies=[
                CycleAnomaly(
                    cycle_id="cycle_1",
                    nodes=["e1", "e2", "e3"],
                    edges=[("e1", "e2"), ("e2", "e3"), ("e3", "e1")],
                    severity=0.8,
                    cycle_type="simple",
                    causal_strength=0.8
                )
            ]
        )

        viz.highlight_anomalies(anomaly_report)
        assert "e1" in viz._anomaly_nodes
        assert "e2" in viz._anomaly_nodes
        assert "e3" in viz._anomaly_nodes
        assert ("e1", "e2") in viz._anomaly_edges
        assert ("e2", "e3") in viz._anomaly_edges
        assert ("e3", "e1") in viz._anomaly_edges

    def test_highlight_anomalies_isolated(self):
        """测试孤立节点异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            isolated_node_anomalies=[
                IsolatedNodeAnomaly(
                    node_id="e5",
                    event_type="SYMPTOM",
                    event_name="恶心",
                    severity=0.6,
                    isolation_type="isolated",
                    degree_in=0,
                    degree_out=0
                )
            ]
        )

        viz.highlight_anomalies(anomaly_report)
        assert "e5" in viz._anomaly_nodes

    def test_highlight_anomalies_long_path(self):
        """测试过长路径异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            long_path_anomalies=[
                LongPathAnomaly(
                    path=["e1", "e2", "e3", "e4"],
                    path_length=4,
                    severity=0.7,
                    path_type="symptom_to_diagnosis",
                    critical_nodes=["e3"]
                )
            ]
        )

        viz.highlight_anomalies(anomaly_report)
        assert "e1" in viz._anomaly_nodes
        assert "e2" in viz._anomaly_nodes
        assert "e3" in viz._anomaly_nodes
        assert "e4" in viz._anomaly_nodes

    def test_highlight_anomalies_anomalous_relation(self):
        """测试反常关系异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            anomalous_relation_anomalies=[
                AnomalousRelationAnomaly(
                    relation_id="r1",
                    source_id="e1",
                    target_id="e2",
                    relation_type="CAUSAL",
                    source_type="SYMPTOM",
                    target_type="EXAM",
                    severity=0.7,
                    reason="test reason"
                )
            ]
        )

        viz.highlight_anomalies(anomaly_report)
        assert ("e1", "e2") in viz._anomaly_edges

    def test_highlight_anomalies_combined(self):
        """测试多类型异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            cycle_anomalies=[
                CycleAnomaly(
                    cycle_id="cycle_1",
                    nodes=["e1", "e2"],
                    edges=[("e1", "e2"), ("e2", "e1")],
                    severity=0.8,
                    cycle_type="simple",
                    causal_strength=0.8
                )
            ],
            isolated_node_anomalies=[
                IsolatedNodeAnomaly(
                    node_id="e5",
                    event_type="SYMPTOM",
                    event_name="恶心",
                    severity=0.6,
                    isolation_type="isolated",
                    degree_in=0,
                    degree_out=0
                )
            ]
        )

        viz.highlight_anomalies(anomaly_report)
        assert "e1" in viz._anomaly_nodes
        assert "e2" in viz._anomaly_nodes
        assert "e5" in viz._anomaly_nodes
        assert ("e1", "e2") in viz._anomaly_edges
        assert ("e2", "e1") in viz._anomaly_edges

    def test_export_html(self):
        """测试HTML导出"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        with tempfile.NamedTemporaryFile(suffix='.html', delete=False, mode='w') as f:
            output_path = f.name

        try:
            html = viz.export_html(output_path=output_path, narrative="测试叙述")
            assert html is not None
            assert "__GRAPH_DATA__" not in html  # 应该被替换了
            assert "测试叙述" in html

            # 验证文件存在且内容正确
            with open(output_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "临床事件拓扑图分析报告" in content
            assert "d3.v7" in content  # D3.js引用
        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_export_html_with_anomalies(self):
        """测试带异常的HTML导出"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            isolated_node_anomalies=[
                IsolatedNodeAnomaly(
                    node_id="e5",
                    event_type="SYMPTOM",
                    event_name="恶心",
                    severity=0.6,
                    isolation_type="isolated",
                    degree_in=0,
                    degree_out=0
                )
            ]
        )

        with tempfile.NamedTemporaryFile(suffix='.html', delete=False, mode='w') as f:
            output_path = f.name

        try:
            html = viz.export_html(
                output_path=output_path,
                anomaly_report=anomaly_report,
                narrative="发现孤立节点"
            )
            assert html is not None
            assert "孤立节点" in html
            assert "e5" in html
        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_export_png(self):
        """测试PNG导出"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            output_path = f.name

        try:
            viz.export_png(output_path=output_path, title="Test PNG Export")
            assert Path(output_path).exists()
            assert Path(output_path).stat().st_size > 0
        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_export_png_with_anomalies(self):
        """测试带异常的PNG导出"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            cycle_anomalies=[
                CycleAnomaly(
                    cycle_id="cycle_1",
                    nodes=["e1", "e2", "e3"],
                    edges=[("e1", "e2"), ("e2", "e3"), ("e3", "e1")],
                    severity=0.8,
                    cycle_type="simple",
                    causal_strength=0.8
                )
            ]
        )

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            output_path = f.name

        try:
            viz.export_png(
                output_path=output_path,
                anomaly_report=anomaly_report,
                title="Anomaly Test"
            )
            assert Path(output_path).exists()
            assert Path(output_path).stat().st_size > 0
        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_severity_to_label(self):
        """测试严重度标签转换"""
        viz = GraphVisualizer(self.builder)

        assert viz._severity_to_label(0.9) == "high"
        assert viz._severity_to_label(0.8) == "high"
        assert viz._severity_to_label(0.7) == "high"
        assert viz._severity_to_label(0.69) == "medium"
        assert viz._severity_to_label(0.5) == "medium"
        assert viz._severity_to_label(0.4) == "medium"
        assert viz._severity_to_label(0.39) == "low"
        assert viz._severity_to_label(0.1) == "low"

    def test_minimal_html_template(self):
        """测试最小HTML模板生成"""
        viz = GraphVisualizer(self.builder)
        html = viz._minimal_html_template()

        assert "<!DOCTYPE html>" in html
        assert "d3.v7" in html
        assert "graphData" in html

    def test_get_figure(self):
        """测试获取Figure对象"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        fig = viz.get_figure(figsize=(10, 8))
        assert fig is not None
        plt.close(fig)

    def test_get_figure_with_anomalies(self):
        """测试获取带异常的Figure对象"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        anomaly_report = AnomalyReport(
            isolated_node_anomalies=[
                IsolatedNodeAnomaly(
                    node_id="e5",
                    event_type="SYMPTOM",
                    event_name="恶心",
                    severity=0.6,
                    isolation_type="isolated",
                    degree_in=0,
                    degree_out=0
                )
            ]
        )

        fig = viz.get_figure(anomaly_report=anomaly_report, figsize=(12, 8))
        assert fig is not None
        plt.close(fig)

    def test_export_html_updates_anomaly_highlight(self):
        """测试export_html会更新异常高亮"""
        self._add_sample_events_and_relations()
        viz = GraphVisualizer(self.builder)

        # 先设置异常
        anomaly_report = AnomalyReport(
            isolated_node_anomalies=[
                IsolatedNodeAnomaly(
                    node_id="e5",
                    event_type="SYMPTOM",
                    event_name="恶心",
                    severity=0.6,
                    isolation_type="isolated",
                    degree_in=0,
                    degree_out=0
                )
            ]
        )

        with tempfile.NamedTemporaryFile(suffix='.html', delete=False, mode='w') as f:
            output_path = f.name

        try:
            viz.export_html(output_path=output_path, anomaly_report=anomaly_report)
            assert "e5" in viz._anomaly_nodes
        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_event_type_colors_exist(self):
        """测试事件类型颜色映射存在"""
        assert "SYMPTOM" in EVENT_TYPE_COLORS
        assert "EXAM" in EVENT_TYPE_COLORS
        assert "DIAGNOSIS" in EVENT_TYPE_COLORS
        assert "TREATMENT" in EVENT_TYPE_COLORS
        assert "SURGERY" in EVENT_TYPE_COLORS
        assert "NURSING" in EVENT_TYPE_COLORS
        assert "OTHER" in EVENT_TYPE_COLORS

    def test_anomaly_node_color(self):
        """测试异常节点颜色"""
        assert ANOMALY_NODE_COLOR == "#e74c3c"