# Clinical Event Topology Anomaly Detection System

## Project Overview

Automatically extract clinical event nodes (symptoms, examinations, diagnoses, treatments, etc.) and inter-event relationships (temporal/causal) from electronic medical record (EMR) text, construct directed topology graphs, use graph algorithms to detect anomalous structures (cycles, isolated nodes, overly long paths), generate visualization reports and LLM narrative analysis to help quality control and information technology departments discover logical defects in medical records.

## Features

- **EMR Text Parsing**: Supports plain text and JSON format of de-identified medical records, segmented by sections (chief complaint, present illness, physical examination, auxiliary examination, diagnosis, treatment, etc.)
- **Clinical Event Extraction**: Use LLM to extract clinical event nodes such as symptoms, examinations, diagnoses, and treatments from medical records
- **Relation Extraction**: Automatically identify temporal and causal relationships between events
- **Topology Graph Construction**: Build directed topology graphs using NetworkX
- **Anomaly Detection**:
  - Cycle structure detection (logical contradictions)
  - Isolated node detection (missing associations)
  - Overly long path detection (omitted steps)
  - Anomalous relation detection (non-compliant with clinical logic)
- **Visualization Reports**: Generate D3.js interactive topology graphs and static PNG images
- **Narrative Analysis**: LLM generates readable anomaly explanation reports

## Tech Stack

- **Python**: Data processing, LLM calls, graph algorithms (NetworkX)
- **TypeScript/Node.js**: CLI interface
- **D3.js**: Topology graph visualization
- **NetworkX**: Graph algorithms

## Directory Structure

```
clinical-event-topology-detector/
├── src/                         # Python source code
│   ├── __init__.py
│   ├── config.py                # Configuration management (logging, paths, API)
│   ├── models.py                # Data models (ClinicalEvent, EventRelation)
│   ├── emr_parser.py            # EMR parser
│   ├── event_extractor.py       # LLM event extractor
│   ├── relation_extractor.py    # LLM relation extractor
│   ├── graph_builder.py         # NetworkX topology graph builder
│   ├── anomaly_detectors.py     # Four major anomaly detectors
│   ├── report_generator.py      # Report aggregation generator
│   ├── narrative_generator.py   # LLM narrative generator
│   ├── visualizer.py            # D3.js/Matplotlib visualization
│   ├── cli.py                   # Python CLI entry point
│   ├── bridge.py                # Python subprocess wrapper
│   └── python_bridge.ts         # TypeScript-Python bridge
├── bin/                         # Node.js CLI entry point
│   └── cli.ts
├── data/                        # Sample EMR data
│   ├── sample_emr.txt          # Normal case
│   ├── sample_emr_2.txt        # Complex anomaly case
│   └── sample_emr_3.txt        # Multiple anomaly case
├── templates/                   # HTML templates
│   └── report_template.html
├── tests/                       # Test files
├── package.json                 # Node.js project configuration
├── tsconfig.json               # TypeScript configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables example
├── .etdrc.json.example         # CLI configuration file example
├── .gitignore
├── README.md                   # Project documentation (this file)
├── EXAMPLES.md                 # Detailed usage examples
├── ARCHITECTURE.md             # Project architecture documentation
└── buymeacoffee.png            # Donation image
```

## Installation

### Python Dependencies

```bash
pip install -r requirements.txt
```

### Node.js Dependencies

```bash
npm install
```

### Environment Configuration

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

Edit the `.env` file:

```bash
# OpenAI API (optional)
OPENAI_API_KEY=sk-your-api-key-here

# Or use DeepSeek API (optional)
DEEPSEEK_API_KEY=sk-your-api-key-here

# Log level (optional, default INFO)
LOG_LEVEL=DEBUG

# Max path length threshold (optional, default 8)
MAX_PATH_LENGTH=8
```

**Note**: When no API key is provided, the system runs in Mock mode using preset simulated data, suitable for verifying the workflow.

## Usage

### Quick Start

```bash
# 1. Navigate to project directory
cd clinical-event-topology-detector

# 2. Run analysis (Mock mode, no API key required)
python -m src.cli --input data/sample_emr.txt --output output/
```

### Python CLI

```bash
# Basic analysis (Mock mode)
python -m src.cli --input data/sample_emr.txt --output output/

# Use real LLM API
python -m src.cli --input data/sample_emr.txt --output output/ --api-key sk-xxx

# Disable visualization, output JSON only
python -m src.cli --input data/sample_emr.txt --output output/ --no-viz

# Verbose logging mode
python -m src.cli --input data/sample_emr.txt --output output/ --verbose

# Clear cache and re-analyze
python -m src.cli --input data/sample_emr.txt --output output/ --no-cache
```

### Node.js CLI

```bash
# Analyze EMR file
npx ts-node bin/cli.ts analyze data/sample_emr.txt

# Specify output directory
npx ts-node bin/cli.ts analyze data/sample_emr.txt --output ./my-results/

# Start local web server to view HTML report
npx ts-node bin/cli.ts serve

# Visualize existing JSON results
npx ts-node bin/cli.ts visualize output/sample_emr_graph.json
```

### Python Module Import

```python
from src.emr_parser import EMRParser
from src.event_extractor import EventExtractor
from src.relation_extractor import RelationExtractor
from src.graph_builder import TopologyBuilder
from src.anomaly_detectors import detect_all_anomalies

# Parse EMR
parser = EMRParser()
parsed = parser.parse_file("data/sample_emr.txt")

# Extract events
extractor = EventExtractor(api_key="sk-your-key")
events = extractor.extract_from_parsed_emr(parsed)

# Extract relations
rel_extractor = RelationExtractor(api_key="sk-your-key")
relations = rel_extractor.extract_and_complete(parsed.raw_text, events.all_events)

# Build topology graph
builder = TopologyBuilder()
builder.add_events(events.all_events)
builder.add_relations(relations.all_relations)

# Detect anomalies
anomaly_report = detect_all_anomalies(builder.graph)
```

### Command Line Arguments

| Parameter | Description | Default |
|----------|-------------|---------|
| `--input`, `-i` | Input EMR file path (.txt or .json) | Required |
| `--output`, `-o` | Output directory path | ./output/ |
| `--format`, `-f` | Output format (json/html/png) | json |
| `--api-key`, `-k` | LLM API key | Read from environment variable |
| `--no-viz` | Disable visualization generation | False (generate by default) |
| `--no-cache` | Disable cache, force re-extraction | False (use cache by default) |
| `--verbose`, `-v` | Enable verbose log output | False (INFO level) |

## Input EMR Format

### Text Format (.txt)

Medical record text uses 【】brackets to distinguish sections:

```text
【Chief Complaint】
Repeated dizziness with palpitations for more than 1 month, aggravated for 1 week.

【Present Illness】
Patient developed dizziness without obvious cause more than 1 month ago, accompanied by palpitations...

【Auxiliary Examination】
ECG: Sinus rhythm, normal ECG.

【Diagnosis】
1. Cardiac arrhythmia - Ventricular premature beats
2. Neurogenic dizziness

【Treatment】
1. Amiodarone hydrochloride tablets 0.2g tid po
```

Supported section markers: Chief Complaint, Present Illness, Past History, Physical Examination, Auxiliary Examination, Diagnosis, Progress Notes, Surgery Records, Nursing Records, Treatment, Discharge Summary, Discharge Instructions.

### JSON Format (.json)

```json
{
  "Chief Complaint": "Repeated dizziness with palpitations for more than 1 month, aggravated for 1 week.",
  "Present Illness": "Patient developed dizziness without obvious cause more than 1 month ago...",
  "Diagnosis": "1. Cardiac arrhythmia - Ventricular premature beats\n2. Neurogenic dizziness",
  "Treatment": "1. Amiodarone hydrochloride tablets 0.2g tid po"
}
```

## Output File Description

After analysis, the following files are generated in the specified output directory:

| Filename | Description |
|----------|-------------|
| `{input_name}_report.json` | Complete analysis report (JSON format), containing metadata, graph structure, anomaly report, aggregated report, and summary |
| `{input_name}_graph.json` | JSON representation of the topology graph, can be used for subsequent visualization or integration with other tools |
| `{input_name}_report.html` | Interactive HTML report containing D3.js topology graph and anomaly annotations |
| `{input_name}_graph.png` | Static PNG image of the topology graph |

### JSON Report Structure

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

## Use Cases

- **Quality Control Department**: Discover logical defects and temporal errors in medical records
- **Information Technology Department**: Verify completeness and consistency of medical record data
- **Medical Insurance Review**: Check temporal logic rationality of medical behaviors
- **Teaching and Training**: Help interns understand clinical thinking and medical record standards

## Notes

- Input medical records must be de-identified
- This system provides auxiliary reference only; final judgment must be combined with actual clinical situation
- LLM-generated analysis reports require manual verification

## Related Documentation

- [Usage Examples](EXAMPLES.md) - Detailed complete usage examples
- [Architecture Documentation](ARCHITECTURE.md) - Project architecture design and module relationships

## License

MIT License
