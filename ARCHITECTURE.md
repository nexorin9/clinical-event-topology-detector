# 项目架构

本文档介绍临床事件拓扑图异常检测系统的整体架构设计和模块关系。

## 系统概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        用户交互层 (CLI / API)                        │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │
│  │  Python CLI     │    │  Node.js CLI    │    │  Python Module  │  │
│  │  (src/cli.py)   │    │  (bin/cli.ts)   │    │  (import)       │  │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘  │
└───────────┼─────────────────────┼─────────────────────┼────────────┘
            │                     │                     │
            └──────────┬───────────┘                     │
                       │                                 │
            ┌──────────▼──────────┐                      │
            │   Python桥接层      │                      │
            │  (bridge.py /      │                      │
            │   python_bridge.ts) │                      │
            └──────────┬──────────┘                      │
                       │                                  │
┌──────────────────────▼──────────────────────────────────▼──────────┐
│                         数据处理层                                     │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │
│  │  病历解析器     │    │  事件抽取器     │    │  关系抽取器     │  │
│  │  emr_parser.py  │    │  event_extractor │    │  relation_      │  │
│  │                 │    │                 │    │  extractor.py   │  │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘  │
└───────────┼───────────────────────┼─────────────────────┼──────────┘
            │                       │                     │
            └───────────┬───────────┴─────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────────────────┐
│                         图算法层                                      │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                    拓扑图构建器 (graph_builder.py)                ││
│  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐ ││
│  │  │  NetworkX    │  │  事件节点     │  │  事件关系边           │ ││
│  │  │  DiGraph     │  │  ClinicalEvent│  │  EventRelation        │ ││
│  │  └───────────────┘  └───────────────┘  └───────────────────────┘ ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                    异常检测器 (anomaly_detectors.py)              ││
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────┐ ││
│  │  │ CycleDetector│  │ IsolatedNode│  │ LongPath   │  │ Anomalous│ ││
│  │  │ (环检测)    │  │ Detector    │  │ Detector   │  │ Relation │ ││
│  │  │             │  │ (孤立节点)  │  │ (过长路径) │  │ Detector │ ││
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────┘ ││
│  └─────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────────────────┐
│                         报告与可视化层                                 │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐   │
│  │  报告生成器    │    │  叙述生成器     │    │  可视化器       │   │
│  │  report_       │    │  narrative_    │    │  visualizer.py  │   │
│  │  generator.py  │    │  generator.py  │    │                 │   │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘   │
│           │                      │                      │             │
│           └──────────────┬───────┴──────────────────────┘             │
│                          ▼                                            │
│               ┌─────────────────────┐                                 │
│               │   HTML Report       │                                 │
│               │   (D3.js + 交互图)   │                                 │
│               └─────────────────────┘                                 │
└───────────────────────────────────────────────────────────────────────┘
```

## 核心模块

### 1. 病历解析器 (emr_parser.py)

**职责**：解析脱敏病历文本，按章节分割

**支持格式**：
- 纯文本（.txt）：使用【】标记区分章节
- JSON结构化格式

**章节识别**：
```
主诉、现病史、既往史、查体、辅助检查、诊断、
病程记录、手术记录、护理记录、治疗、出院小结、出院医嘱
```

**关键类**：
- `EMRParser`：主解析器类
- `Chapter`：章节数据类
- `ParsedEMR`：完整解析结果

### 2. 事件抽取器 (event_extractor.py)

**职责**：使用LLM从病历文本中提取临床事件节点

**事件类型**：
```
SYMPTOM（症状）| EXAM（检查）| DIAGNOSIS（诊断）|
TREATMENT（治疗）| SURGERY（手术）| NURSING（护理）| OTHER（其他）
```

**关键类**：
- `EventExtractor`：LLM事件抽取器
- `ClinicalEvent`：事件数据模型
- `EventType`：事件类型枚举

### 3. 关系抽取器 (relation_extractor.py)

**职责**：使用LLM从病历文本中抽取事件间的关系

**关系类型**：
```
BEFORE（时序：发生在...之前）| AFTER（时序：发生在...之后）|
CAUSAL（因果：导致）| RESULT（结果：是...的结果）|
CONTAINS（包含：包含于）| SUPPORTS（支持）| OPPOSES（反对）
```

**关键类**：
- `RelationExtractor`：LLM关系抽取器
- `EventRelation`：关系数据模型
- `RelationType`：关系类型枚举

### 4. 拓扑图构建器 (graph_builder.py)

**职责**：使用NetworkX构建有向拓扑图

**底层实现**：NetworkX DiGraph（有向图）

**关键类**：
- `TopologyBuilder`：拓扑图构建器
- 方法：`add_events()`, `add_relations()`, `to_dict()`, `to_json()`, `get_subgraph_by_type()`

### 5. 异常检测器 (anomaly_detectors.py)

**职责**：检测拓扑图中的异常结构

**检测器类型**：

| 检测器 | 检测内容 | 算法 |
|--------|---------|------|
| CycleDetector | 环结构（逻辑矛盾） | NetworkX simple_cycles() |
| IsolatedNodeDetector | 孤立节点（缺失关联） | 入度/出度分析 |
| LongPathDetector | 过长路径（遗漏步骤） | NetworkX dag_longest_path() |
| AnomalousRelationDetector | 反常关系（不符合临床逻辑） | 关系兼容性矩阵 |

**关键类**：
- `AnomalyReport`：异常报告聚合类
- 各检测器类的 `detect()` 方法

### 6. 报告生成器 (report_generator.py)

**职责**：聚合异常检测结果，生成结构化报告

**关键类**：
- `AnomalyReporter`：报告聚合器
- 方法：`aggregate_anomalies()`, `compute_overall_severity()`, `group_by_event()`, `generate_summary()`

### 7. 叙述生成器 (narrative_generator.py)

**职责**：使用LLM生成可读的叙述性分析报告

**关键类**：
- `NarrativeGenerator`：叙述性分析生成器

### 8. 可视化器 (visualizer.py)

**职责**：生成拓扑图可视化

**输出格式**：
- HTML：使用D3.js的交互式拓扑图
- PNG：使用matplotlib的静态图

**关键类**：
- `GraphVisualizer`：可视化器
- 方法：`plot_graph()`, `export_html()`, `export_png()`, `highlight_anomalies()`

## 数据流

```
输入病历文本
      │
      ▼
┌─────────────┐
│  病历解析器  │──→ ParsedEMR (章节列表)
└─────────────┘
      │
      ▼
┌─────────────┐
│  事件抽取器  │──→ ClinicalEvent[] (事件列表)
└─────────────┘
      │
      ▼
┌─────────────┐
│  关系抽取器  │──→ EventRelation[] (关系列表)
└─────────────┘
      │
      ▼
┌─────────────┐
│  拓扑图构建  │──→ NetworkX DiGraph
└─────────────┘
      │
      ├──────────────────┬─────────────────┐
      ▼                  ▼                  ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  环检测     │    │ 孤立节点检测 │    │ 过长路径检测 │
└─────────────┘    └─────────────┘    └─────────────┘
      │                  │                  │
      └──────────────────┼──────────────────┘
                          ▼
                 ┌─────────────────┐
                 │  异常报告聚合   │
                 └─────────────────┘
                          │
      ┌────────────────────┼────────────────────┐
      ▼                    ▼                    ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  JSON报告   │      │  HTML报告   │      │  PNG图片    │
└─────────────┘      └─────────────┘      └─────────────┘
```

## 技术栈

| 层次 | 技术 | 用途 |
|------|------|------|
| CLI | Python argparse | 命令行参数解析 |
| CLI | TypeScript + Node.js | 交互式CLI界面 |
| 数据处理 | Python | 病历解析、事件/关系抽取 |
| LLM集成 | OpenAI/DeepSeek API | 智能抽取（支持Mock模式） |
| 图算法 | NetworkX | 有向图构建与异常检测 |
| 可视化 | D3.js | 交互式HTML拓扑图 |
| 可视化 | Matplotlib | 静态PNG图 |
| 报告 | Jinja2 | HTML模板渲染 |
| 测试 | pytest + Jest | 单元测试与集成测试 |
| 缓存 | JSON文件 | LLM抽取结果缓存 |

## 项目目录结构

```
clinical-event-topology-detector/
├── src/                           # Python源码
│   ├── __init__.py
│   ├── config.py                  # 配置管理（日志、路径、API）
│   ├── models.py                  # 数据模型（ClinicalEvent、EventRelation）
│   ├── emr_parser.py              # 病历解析器
│   ├── event_extractor.py         # LLM事件抽取器
│   ├── relation_extractor.py      # LLM关系抽取器
│   ├── graph_builder.py           # NetworkX拓扑图构建
│   ├── anomaly_detectors.py       # 四大异常检测器
│   ├── report_generator.py        # 报告聚合生成
│   ├── narrative_generator.py    # LLM叙述生成
│   ├── visualizer.py              # D3.js/Matplotlib可视化
│   ├── cli.py                     # Python CLI入口
│   ├── bridge.py                  # Python子进程调用封装
│   └── python_bridge.ts            # TypeScript调用Python的桥接
├── bin/
│   └── cli.ts                     # Node.js CLI入口
├── data/                          # 示例病历数据
│   ├── sample_emr.txt             # 正常案例
│   ├── sample_emr_2.txt          # 复杂异常案例
│   └── sample_emr_3.txt          # 多异常案例
├── templates/
│   └── report_template.html       # HTML报告模板
├── tests/                         # 测试文件
│   ├── test_*.py                 # pytest单元测试
│   └── test_*.ts                 # Jest TypeScript测试
├── package.json                   # Node.js项目配置
├── tsconfig.json                 # TypeScript配置
├── requirements.txt              # Python依赖
├── .env.example                  # 环境变量示例
├── .etdrc.json.example           # CLI配置文件示例
├── .gitignore                    # Git忽略配置
├── README.md                     # 项目说明
├── EXAMPLES.md                   # 使用示例
└── ARCHITECTURE.md               # 架构文档（本文件）
```

## 配置文件

### .env（环境变量）

```bash
# LLM API配置
OPENAI_API_KEY=sk-your-api-key-here

# 或使用DeepSeek
DEEPSEEK_API_KEY=sk-your-api-key-here
```

### .etdrc.json（CLI配置）

```json
{
  "defaultOutput": "./output",
  "defaultFormat": "html",
  "enableCache": true,
  "enableVisualization": true,
  "apiKey": "sk-your-key"
}
```

## 扩展点

### 添加新的异常检测器

1. 在 `anomaly_detectors.py` 中创建新类，继承检测器基类模式
2. 实现 `detect()` 方法，返回 `AnomalyReport` 格式
3. 在 `detect_all_anomalies()` 函数中调用新检测器
4. 添加对应测试用例

### 支持新的LLM提供商

1. 在 `event_extractor.py` 和 `relation_extractor.py` 中添加新的API调用方法
2. 在 `config.py` 中添加新的API配置项
3. 支持 `base_url` 配置切换不同端点

### 添加新的可视化格式

1. 在 `visualizer.py` 中添加新的导出方法
2. 支持格式：SVG、PDF、WebGL等
3. 在CLI中添加新的 `--format` 选项

## 性能考虑

- **缓存机制**：LLM抽取结果默认缓存，避免重复API调用
- **批量处理**：支持将多个事件/关系合并为单次API调用
- **超时重试**：API调用支持超时处理和重试（最多3次）
- **内存优化**：大文件病历采用流式处理
