# 使用示例

本文档提供临床事件拓扑图异常检测系统的完整使用示例。

## 示例一：基本分析（Mock模式）

不提供API密钥时，系统使用Mock模式运行，适合快速验证流程和测试输出格式。

```bash
# 进入项目目录
cd clinical-event-topology-detector

# 使用Python CLI进行分析（Mock模式）
python -m src.cli --input data/sample_emr.txt --output output/

# 或使用Node.js CLI
npx ts-node bin/cli.ts analyze data/sample_emr.txt
```

**预期输出**：
```
============================================================
Clinical Event Topology Detector
============================================================
Input: data/sample_emr.txt
Output: output/
Format: html
Visualization: enabled
Cache: enabled
API Key: not provided (using mock mode)
------------------------------------------------------------
[Step 1/6] Parsing EMR file: data/sample_emr.txt
  -> Parsed 10 chapters
[Step 2/6] Extracting clinical events with LLM
  -> Extracted 12 unique events (3 duplicates removed)
[Step 3/6] Extracting event relations with LLM
  -> Extracted 8 direct relations, 4 inferred relations
[Step 4/6] Building topology graph
  -> Graph: 12 nodes, 12 edges
[Step 5/6] Detecting anomalies in topology graph
  -> Detected 3 anomalies:
     - Cycles: 0
     - Isolated nodes: 2
     - Long paths: 1
     - Anomalous relations: 0
[Step 6/6] Generating analysis report
  -> JSON report: output/sample_emr_report.json
  -> Graph JSON: output/sample_emr_graph.json
  -> HTML report: output/sample_emr_report.html
  -> PNG image: output/sample_emr_graph.png
============================================================
Analysis Complete!
Total anomalies: 3
Overall severity: 0.450
```

## 示例二：使用真实LLM API

提供API密钥后，系统会调用LLM进行真实的事件和关系抽取。

```bash
# 设置API密钥（方式一：命令行参数）
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --api-key sk-your-api-key-here

# 设置API密钥（方式二：环境变量）
export OPENAI_API_KEY=sk-your-api-key-here
python -m src.cli --input data/sample_emr.txt --output output/

# 设置API密钥（方式三：.env文件）
echo "OPENAI_API_KEY=sk-your-api-key-here" > .env
python -m src.cli --input data/sample_emr.txt --output output/
```

## 示例三：JSON格式病历输入

系统支持JSON格式的结构化病历输入。

**JSON格式示例** (`sample_emr.json`)：
```json
{
  "主诉": "反复头晕伴心悸1月余，加重1周。",
  "现病史": "患者1月余前无明显诱因出现头晕，伴心悸、乏力...",
  "既往史": "平素体健。否认高血压、糖尿病、冠心病病史。",
  "查体": "体温36.5℃，脉搏78次/分...",
  "辅助检查": "心电图：窦性心律，正常心电图...",
  "诊断": "1. 心律失常 室性早搏\n2. 神经性头晕",
  "治疗": "1. 盐酸胺碘酮片 0.2g tid po\n2. 盐酸倍他司汀片 8mg tid po",
  "出院小结": "患者经治疗后头晕、心悸症状明显好转..."
}
```

```bash
# 分析JSON格式病历
python -m src.cli --input data/sample_emr.json --output output/
```

## 示例四：禁用可视化

如果只需要JSON格式的分析结果，可以禁用可视化以加快处理速度。

```bash
# 禁用HTML和PNG可视化
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --no-viz

# 仅输出JSON格式
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --format json \
  --no-viz
```

## 示例五：详细调试模式

启用详细日志输出，查看完整的处理过程。

```bash
# 启用DEBUG级别日志
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --verbose

# 同时启用详细日志和真实API
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --api-key sk-your-key \
  --verbose
```

## 示例六：清除缓存重新分析

禁用缓存后，系统将重新进行LLM抽取，不使用之前缓存的结果。

```bash
# 禁用缓存，强制重新抽取
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --no-cache

# 组合使用：清除缓存+verbose模式
python -m src.cli \
  --input data/sample_emr.txt \
  --output output/ \
  --no-cache \
  --verbose
```

## 示例七：Node.js CLI完整命令

Node.js CLI提供更丰富的交互功能。

```bash
# 分析病历文件
npx ts-node bin/cli.ts analyze data/sample_emr.txt

# 指定输出目录
npx ts-node bin/cli.ts analyze data/sample_emr.txt --output ./my-results/

# 启动本地Web服务器查看HTML报告
npx ts-node bin/cli.ts serve

# 可视化已有的JSON结果
npx ts-node bin/cli.ts visualize output/sample_emr_graph.json

# 使用配置文件
npx ts-node bin/cli.ts analyze data/sample_emr.txt --config .etdrc.json
```

## 示例八：Python模块导入使用

系统也支持作为Python模块导入使用。

```python
from src.emr_parser import EMRParser
from src.event_extractor import EventExtractor
from src.relation_extractor import RelationExtractor
from src.graph_builder import TopologyBuilder
from src.anomaly_detectors import detect_all_anomalies

# 1. 解析病历
parser = EMRParser()
parsed = parser.parse_file("data/sample_emr.txt")
print(f"解析到 {len(parsed.chapters)} 个章节")

# 2. 抽取事件
extractor = EventExtractor(api_key="sk-your-key", mock_mode=False)
events = extractor.extract_from_parsed_emr(parsed)
print(f"抽取到 {len(events.all_events)} 个事件")

# 3. 抽取关系
rel_extractor = RelationExtractor(api_key="sk-your-key", mock_mode=False)
relations = rel_extractor.extract_and_complete(
    emr_text=parsed.raw_text,
    events=events.all_events
)
print(f"抽取到 {len(relations.all_relations)} 个关系")

# 4. 构建拓扑图
builder = TopologyBuilder()
builder.add_events(events.all_events)
builder.add_relations(relations.all_relations)

# 5. 检测异常
anomaly_report = detect_all_anomalies(builder.graph)
print(f"检测到 {anomaly_report.total_anomalies()} 个异常")
```

## 示例九：异常案例分析

系统内置了多个测试用例，包括异常案例。

**复杂异常案例** (`sample_emr_2.txt`)：
- 包含时序矛盾（如先治疗再诊断）
- 包含环结构异常
- 包含反常关系

```bash
# 分析复杂异常案例
python -m src.cli \
  --input data/sample_emr_2.txt \
  --output output/ \
  --verbose

# 多异常类型案例
python -m src.cli \
  --input data/sample_emr_3.txt \
  --output output/
```

## 示例十：批量处理多个病历

使用Shell脚本批量处理多个病历文件。

```bash
#!/bin/bash
# batch_analyze.sh

INPUT_DIR="data/"
OUTPUT_DIR="output/batch/"

mkdir -p "$OUTPUT_DIR"

for file in "$INPUT_DIR"/*.txt; do
    filename=$(basename "$file")
    echo "Processing: $filename"
    python -m src.cli \
        --input "$file" \
        --output "$OUTPUT_DIR" \
        --no-viz
done

echo "Batch processing complete!"
```

运行批量处理：
```bash
chmod +x batch_analyze.sh
./batch_analyze.sh
```

## 输出文件说明

分析完成后，`output/` 目录下会生成以下文件：

| 文件名 | 说明 |
|--------|------|
| `{input}_report.json` | 完整的分析报告（JSON格式），包含元数据、图结构、异常报告、聚合报告和摘要 |
| `{input}_graph.json` | 拓扑图的JSON表示，可用于后续可视化或与其他工具集成 |
| `{input}_report.html` | 交互式HTML报告，包含D3.js拓扑图和异常标注 |
| `{input}_graph.png` | 拓扑图的静态PNG图片 |

## 查看HTML报告

生成HTML报告后，可以通过以下方式查看：

```bash
# 使用Python内置HTTP服务器
cd output
python -m http.server 8080
# 然后在浏览器中访问 http://localhost:8080/sample_emr_report.html

# 或使用Node.js CLI的服务功能
npx ts-node bin/cli.ts serve
# 默认在 http://localhost:3000 提供服务
```

## 故障排除

### 常见问题

**Q: 提示 "No chapter markers found"**
A: 病历文本缺少【主诉】、【诊断】等章节标记。请确保输入病历包含标准章节标记。

**Q: 提示 "No events extracted"**
A: 可能是API调用失败或输入病历内容不足。尝试使用 `--verbose` 查看详细日志。

**Q: PNG导出失败**
A: 可能是matplotlib后端问题。在Windows上可能需要设置 `set MPLBACKEND=Qt5Agg`。

**Q: 缓存相关问题**
A: 删除 `.cache/` 目录清除所有缓存，或使用 `--no-cache` 参数禁用缓存。
