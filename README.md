# 临床事件拓扑图异常检测系统

## 项目简介

从电子病历文本中自动提取临床事件节点（症状、检查、诊断、治疗等）和事件间关系（时序/因果），构建有向拓扑图，用图算法检测异常结构（环、孤立节点、过长路径），生成可视化报告和LLM叙述性分析，帮助质控科和信息科发现病历逻辑缺陷。

## 功能特性

- **病历文本解析**：支持纯文本和JSON格式的脱敏病历，按章节（主诉、现病史、查体、辅助检查、诊断、治疗等）分割
- **临床事件抽取**：使用LLM从病历中提取症状、检查、诊断、治疗等临床事件节点
- **关系抽取**：自动识别事件间的时序关系和因果关系
- **拓扑图构建**：使用NetworkX构建有向拓扑图
- **异常检测**：
  - 环结构检测（逻辑矛盾）
  - 孤立节点检测（缺失关联）
  - 过长路径检测（遗漏步骤）
  - 反常关系检测（不符合临床逻辑）
- **可视化报告**：生成D3.js交互式拓扑图和静态PNG图像
- **叙述性分析**：LLM生成可读的异常解释报告

## 技术栈

- **Python**：数据处理、LLM调用、图算法（NetworkX）
- **TypeScript/Node.js**：CLI界面
- **D3.js**：拓扑图可视化
- **NetworkX**：图算法

## 目录结构

```
clinical-event-topology-detector/
├── src/                         # Python源码
│   ├── __init__.py
│   ├── config.py                # 配置管理（日志、路径、API）
│   ├── models.py                # 数据模型（ClinicalEvent、EventRelation）
│   ├── emr_parser.py            # 病历解析器
│   ├── event_extractor.py       # LLM事件抽取器
│   ├── relation_extractor.py    # LLM关系抽取器
│   ├── graph_builder.py         # NetworkX拓扑图构建
│   ├── anomaly_detectors.py     # 四大异常检测器
│   ├── report_generator.py      # 报告聚合生成
│   ├── narrative_generator.py   # LLM叙述生成
│   ├── visualizer.py            # D3.js/Matplotlib可视化
│   ├── cli.py                   # Python CLI入口
│   ├── bridge.py                # Python子进程封装
│   └── python_bridge.ts         # TypeScript调用Python桥接
├── bin/                         # Node.js CLI入口
│   └── cli.ts
├── data/                        # 示例病历数据
│   ├── sample_emr.txt          # 正常案例
│   ├── sample_emr_2.txt        # 复杂异常案例
│   └── sample_emr_3.txt        # 多异常案例
├── templates/                   # HTML模板
│   └── report_template.html
├── tests/                       # 测试文件
├── package.json                 # Node.js项目配置
├── tsconfig.json               # TypeScript配置
├── requirements.txt            # Python依赖
├── .env.example                # 环境变量示例
├── .etdrc.json.example         # CLI配置文件示例
├── .gitignore
├── README.md                   # 项目说明（本文）
├── EXAMPLES.md                 # 详细使用示例
├── ARCHITECTURE.md             # 项目架构文档
└── buymeacoffee.png            # 打赏图片
```

## 安装

### Python依赖

```bash
pip install -r requirements.txt
```

### Node.js依赖

```bash
npm install
```

### 环境配置

复制 `.env.example` 为 `.env`，填入您的API密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```bash
# OpenAI API（可选）
OPENAI_API_KEY=sk-your-api-key-here

# 或使用DeepSeek API（可选）
DEEPSEEK_API_KEY=sk-your-api-key-here

# 日志级别（可选，默认INFO）
LOG_LEVEL=DEBUG

# 最大路径长度阈值（可选，默认8）
MAX_PATH_LENGTH=8
```

**注意**：不提供API密钥时，系统会以Mock模式运行，使用预设的模拟数据进行演示，适合验证流程。

## 使用方法

### 快速开始

```bash
# 1. 进入项目目录
cd clinical-event-topology-detector

# 2. 运行分析（Mock模式，无需API密钥）
python -m src.cli --input data/sample_emr.txt --output output/
```

### Python CLI

```bash
# 基本分析（Mock模式）
python -m src.cli --input data/sample_emr.txt --output output/

# 使用真实LLM API
python -m src.cli --input data/sample_emr.txt --output output/ --api-key sk-xxx

# 禁用可视化，仅输出JSON
python -m src.cli --input data/sample_emr.txt --output output/ --no-viz

# 详细日志模式
python -m src.cli --input data/sample_emr.txt --output output/ --verbose

# 清除缓存重新分析
python -m src.cli --input data/sample_emr.txt --output output/ --no-cache
```

### Node.js CLI

```bash
# 分析病历文件
npx ts-node bin/cli.ts analyze data/sample_emr.txt

# 指定输出目录
npx ts-node bin/cli.ts analyze data/sample_emr.txt --output ./my-results/

# 启动本地Web服务器查看HTML报告
npx ts-node bin/cli.ts serve

# 可视化已有的JSON结果
npx ts-node bin/cli.ts visualize output/sample_emr_graph.json
```

### Python模块导入

```python
from src.emr_parser import EMRParser
from src.event_extractor import EventExtractor
from src.relation_extractor import RelationExtractor
from src.graph_builder import TopologyBuilder
from src.anomaly_detectors import detect_all_anomalies

# 解析病历
parser = EMRParser()
parsed = parser.parse_file("data/sample_emr.txt")

# 抽取事件
extractor = EventExtractor(api_key="sk-your-key")
events = extractor.extract_from_parsed_emr(parsed)

# 抽取关系
rel_extractor = RelationExtractor(api_key="sk-your-key")
relations = rel_extractor.extract_and_complete(parsed.raw_text, events.all_events)

# 构建拓扑图
builder = TopologyBuilder()
builder.add_events(events.all_events)
builder.add_relations(relations.all_relations)

# 检测异常
anomaly_report = detect_all_anomalies(builder.graph)
```

### 命令行参数详解

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input`, `-i` | 输入病历文件路径（.txt或.json） | 必需 |
| `--output`, `-o` | 输出目录路径 | ./output/ |
| `--format`, `-f` | 输出格式（json/html/png） | json |
| `--api-key`, `-k` | LLM API密钥 | 从环境变量读取 |
| `--no-viz` | 禁用可视化生成 | False（默认生成） |
| `--no-cache` | 禁用缓存，强制重新抽取 | False（默认使用缓存） |
| `--verbose`, `-v` | 启用详细日志输出 | False（INFO级别） |

## 输入病历格式

### 文本格式（.txt）

病历文本使用【】标记区分章节：

```text
【主诉】
反复头晕伴心悸1月余，加重1周。

【现病史】
患者1月余前无明显诱因出现头晕，伴心悸...

【辅助检查】
心电图：窦性心律，正常心电图。

【诊断】
1. 心律失常 室性早搏
2. 神经性头晕

【治疗】
1. 盐酸胺碘酮片 0.2g tid po
```

支持的章节标记：主诉、现病史、既往史、查体、辅助检查、诊断、病程记录、手术记录、护理记录、治疗、出院小结、出院医嘱。

### JSON格式（.json）

```json
{
  "主诉": "反复头晕伴心悸1月余，加重1周。",
  "现病史": "患者1月余前无明显诱因出现头晕...",
  "诊断": "1. 心律失常 室性早搏\n2. 神经性头晕",
  "治疗": "1. 盐酸胺碘酮片 0.2g tid po"
}
```

## 输出文件说明

分析完成后，在指定输出目录下生成以下文件：

| 文件名 | 说明 |
|--------|------|
| `{输入名}_report.json` | 完整分析报告（JSON格式），包含元数据、图结构、异常报告、聚合报告和摘要 |
| `{输入名}_graph.json` | 拓扑图的JSON表示，可用于后续可视化或与其他工具集成 |
| `{输入名}_report.html` | 交互式HTML报告，包含D3.js拓扑图和异常标注 |
| `{输入名}_graph.png` | 拓扑图的静态PNG图片 |

### JSON报告结构

```json
{
  "metadata": {
    "input_file": "data/sample_emr.txt",
    "output_format": "html",
    "graph_stats": {
      "nodes": 12,
      "edges": 12
    }
  },
  "graph": {
    "nodes": [...],
    "edges": [...],
    "metadata": {...}
  },
  "anomaly_report": {
    "cycle_anomalies": [...],
    "isolated_node_anomalies": [...],
    "long_path_anomalies": [...],
    "anomalous_relation_anomalies": [...]
  },
  "aggregated_report": {...},
  "summary": {
    "total_anomalies": 3,
    "overall_severity": 0.45,
    "key_findings": [...]
  }
}
```

## 适用场景

- **质控科**：发现病历中的逻辑缺陷和时间序错误
- **信息科**：验证病历数据的完整性和一致性
- **医保审核**：检查医疗行为的时间逻辑合理性
- **教学培训**：帮助实习生理解临床思维和病历规范

## 注意事项

- 输入病历必须已脱敏处理
- 本系统仅提供辅助参考，最终判断需结合临床实际情况
- LLM生成的分析报告需人工核实

## 相关文档

- [使用示例](EXAMPLES.md) - 详细的完整使用示例
- [架构文档](ARCHITECTURE.md) - 项目架构设计和模块关系

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
