# 🚢 Ship RAG Identification System

> 基于 **Qwen3-Embedding-0.6B** + **Qwen3.5-VL** + **Qwen3.5-2B** + **YOLOv8** 的智能船舶识别与检索系统

---

## 📋 项目概述

本项目实现了一个完整的**船舶智能识别 RAG 系统**：

1. **YOLOv8** 检测图像中的船只目标
2. **Qwen3.5-VL**（视觉语言模型）识别船只的弦号、颜色、详细描述
3. **Qwen3-Embedding-0.6B** 将船只描述向量化，进行数据库检索
4. **哈希表数据库**存储已知船只信息，支持精确匹配和相似度检索
5. **Qwen3.5-2B** 基于检索结果生成自然语言识别报告

### 核心逻辑

```
输入图像 → YOLOv8 船只检测 → Qwen3.5-VL 属性识别 → 精确匹配弦号？
    ├─ 匹配 → 输出对应船只信息
    └─ 不匹配 → Qwen3-Embedding 向量化 → 余弦相似度排序 → 输出 Top-3 相似船只
```

---

## 🏗️ 项目结构

```
ship-rag-system/
├── ship_rag_pipeline.py      # 主流水线入口（CLI）
├── config.py                 # 全局配置（模型地址、参数）
├── demo.py                   # 离线演示脚本（不需要模型服务）
├── requirements.txt          # Python 依赖
├── README.md                 # 本文档
├── utils/
│   ├── __init__.py
│   ├── detector.py           # YOLOv8 船只检测模块
│   ├── recognizer.py         # Qwen3.5-VL 视觉识别模块
│   ├── embedding.py          # Qwen3-Embedding 向量化模块
│   ├── ship_database.py      # 哈希表数据库模块
│   └── rag.py                # RAG 生成报告模块
├── ship_database.json        # 数据库文件（运行时生成）
├── demo_ships.json           # 演示数据库
└── crops/                    # 检测裁剪图保存目录
```

---

## 🔧 环境准备

### 1. Python 依赖

```bash
pip install -r requirements.txt
```

依赖清单：
| 包 | 用途 |
|---|---|
| `openai` | 调用 OpenAI 兼容接口 |
| `ultralytics` | YOLOv8 目标检测 |
| `opencv-python` | 图像处理 |
| `numpy` | 向量计算 |

### 2. 模型服务部署

本系统需要三个模型服务同时运行：

#### (a) Qwen3-Embedding-0.6B — 文本向量化

使用 SGLang 部署：

```bash
sglang serve \
  --model-path /path/to/Qwen3-Embedding-0.6B \
  --host 0.0.0.0 \
  --port 30000 \
  --is-embedding
```

验证：访问 `http://localhost:30000/docs`

#### (b) Qwen3.5-VL — 视觉语言模型（船属性识别）

使用 SGLang 或 vLLM 部署：

```bash
sglang serve \
  --model-path /path/to/Qwen3.5-VL \
  --host 0.0.0.0 \
  --port 8000
```

#### (c) Qwen3.5-2B — 文本生成模型（RAG 回答）

```bash
sglang serve \
  --model-path /path/to/Qwen3.5-2B \
  --host 0.0.0.0 \
  --port 8001
```

### 3. 修改配置

编辑 `config.py`，将模型地址修改为你的实际服务地址：

```python
# Embedding 模型
EMBED_BASE_URL = "http://localhost:30000/v1"

# 视觉语言模型
VLM_BASE_URL = "http://localhost:8000/v1"

# 生成模型
LLM_BASE_URL = "http://localhost:8001/v1"
```

---

## 🚀 使用指南

### 命令一览

| 命令 | 功能 |
|---|---|
| `python ship_rag_pipeline.py --image <图片>` | 运行完整识别流水线 |
| `python ship_rag_pipeline.py --image <图片> --add-to-db` | 识别并加入数据库 |
| `python ship_rag_pipeline.py --interactive` | 交互模式 |
| `python ship_rag_pipeline.py --manage-db seed` | 填充演示数据 |
| `python ship_rag_pipeline.py --manage-db list` | 列出数据库中所有船只 |
| `python ship_rag_pipeline.py --manage-db add --side-number X --color Y --description Z` | 手动添加船只 |
| `python ship_rag_pipeline.py --manage-db remove --side-number X` | 删除船只 |
| `python demo.py` | 离线演示（无需模型服务） |

### 完整识别流水线

```bash
# 1. 先填充一些演示数据
python ship_rag_pipeline.py --manage-db seed

# 2. 对一张船只图片运行识别
python ship_rag_pipeline.py --image demo_images/ship_photo.jpg

# 3. 识别结果自动入库（可选）
python ship_rag_pipeline.py --image demo_images/ship_photo.jpg --add-to-db
```

### 流水线执行过程（4 步）

#### Step 1: YOLOv8 船只检测

```
🚢 Step 1: YOLOv8 Ship Detection
  Detection 1: boat (conf=0.87) bbox=[120, 45, 890, 520]
```

- 输入原始图像
- YOLOv8 检测所有船只目标
- 自动裁剪每个检测区域到 `crops/` 目录

#### Step 2: Qwen3.5-VL 属性识别

```
🔍 Step 2: Qwen3.5-VL Ship Recognition
  Side Number : CN-001
  Color       : 白色船体、蓝色甲板
  Description : 大型集装箱货轮，长约300米...
```

- 将裁剪图发送给 Qwen3.5-VL
- 模型返回结构化 JSON：弦号、颜色、详细描述

#### Step 3: 数据库检索

```
📊 Step 3: Embedding & Database Search
  ✅ Exact match found: side_number=CN-001
```

或无精确匹配时：

```
📊 Step 3: Embedding & Database Search
  ⚠️  No exact match for 'XX-999', searching similar...
  #1: CN-001  similarity=0.8234
  #2: US-042  similarity=0.7156
  #3: KR-015  similarity=0.6891
```

- 先用弦号做哈希表精确查找
- 命中 → 直接返回
- 未命中 → Qwen3-Embedding 向量化描述文本 → 余弦相似度排序 → 取 Top-3

#### Step 4: RAG 报告生成

```
📝 Step 4: RAG Report Generation (Qwen3.5-2B)
──────────────────────────────────────────────
识别报告：

弦号: CN-001
船体颜色: 白色船体、蓝色甲板
详细描述: 大型集装箱货轮，长约300米...

数据库匹配结果: 精确匹配成功，该船信息如下...
──────────────────────────────────────────────
```

- 将识别结果 + 数据库检索结果组装为 Prompt
- Qwen3.5-2B 生成人类可读的识别报告

### 交互模式

```bash
python ship_rag_pipeline.py --interactive

ship-rag> detect demo_images/ship.jpg   # 检测+识别
ship-rag> list                           # 查看数据库
ship-rag> add                            # 手动添加
ship-rag> quit                           # 退出
```

---

## 📊 数据库设计

数据库以 JSON 文件形式存储，结构如下：

```json
{
  "CN-001": {
    "color": "白色船体、蓝色甲板",
    "description": "大型集装箱货轮，长约300米，船头有中国远洋标志...",
    "embedding": [0.012, -0.045, 0.031, ..., 0.008]
  },
  "CN-002": {
    "color": "灰色涂装",
    "description": "海军驱逐舰，约150米长，配备舰炮...",
    "embedding": [0.021, 0.003, -0.017, ..., 0.041]
  }
}
```

- **Key**: 弦号（side_number），字符串
- **Value**: `{ color, description, embedding }`
- **Embedding**: Qwen3-Embedding-0.6B 生成的 1024 维向量（JSON 中以数组存储）
- **扩展性**: 通过 `add_ship()` 方法自动追加，无需修改结构

### 检索逻辑

```
输入弦号 → hash 查找（O(1)）
    ├─ 命中 → 返回精确结果
    └─ 未命中 → 将输入描述向量化 → 与数据库中所有 embedding 做余弦相似度 → 返回 Top-K
```

---

## ⚙️ 配置说明

编辑 `config.py` 可调整所有参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `YOLO_MODEL` | `yolov8n.pt` | YOLOv8 权重（首次自动下载） |
| `YOLO_CONFIDENCE` | `0.35` | 检测置信度阈值 |
| `YOLO_DEVICE` | `""` | 运行设备（空=自动） |
| `EMBED_BASE_URL` | `http://localhost:30000/v1` | Embedding 服务地址 |
| `EMBED_MODEL` | `Qwen3-Embedding-0.6B` | Embedding 模型名 |
| `VLM_BASE_URL` | `http://localhost:8000/v1` | 视觉模型服务地址 |
| `VLM_MODEL` | `Qwen3.5-VL` | 视觉模型名 |
| `LLM_BASE_URL` | `http://localhost:8001/v1` | 生成模型服务地址 |
| `LLM_MODEL` | `Qwen3.5-2B` | 生成模型名 |
| `DB_PATH` | `ship_database.json` | 数据库文件路径 |
| `SIMILARITY_TOP_K` | `3` | 相似度检索返回数量 |
| `CROP_OUTPUT_DIR` | `crops` | 检测裁剪图保存目录 |

也可以通过自定义配置文件覆盖：

```bash
python ship_rag_pipeline.py --config my_config.py --image ship.jpg
```

---

## 🧠 各模块详解

### 1. `detector.py` — YOLOv8 船只检测

- 基于 `ultralytics` YOLOv8
- 输入图像 → 输出检测框 + 置信度 + 裁剪图
- 自动保存裁剪区域供下游识别

### 2. `recognizer.py` — Qwen3.5-VL 视觉识别

- 将裁剪图编码为 base64 发送给视觉语言模型
- 通过精心设计的 System Prompt 引导模型输出结构化 JSON
- 返回 `{ side_number, color, description }`

### 3. `embedding.py` — Qwen3-Embedding 向量化

- 封装 OpenAI 兼容接口
- `embed_ship_description()` 将颜色和描述组合后生成统一格式的嵌入向量
- 支持单条和批量嵌入

### 4. `ship_database.py` — 哈希表数据库

- 以弦号为 Key 的字典结构（O(1) 精确查找）
- 支持 CRUD 操作 + 持久化到 JSON
- `find_similar()` 实现余弦相似度排序

### 5. `rag.py` — RAG 报告生成

- 组装检索结果为上下文 Prompt
- 调用 Qwen3.5-2B 生成自然语言识别报告
- 区分精确匹配和相似度推荐两种模式

---

## 🔬 离线演示

无需启动任何模型服务，即可测试数据库逻辑：

```bash
python demo.py
```

输出示例：

```
🚢 Ship RAG System — Demo Mode
📦 Adding ships to database...
  Total ships: 5

🔍 Exact match test: CN-001
  Found: 白色船体、蓝色甲板 — 大型集装箱货轮，长约300米...

🔍 Similarity search (random query vector):
  #1: JP-007 (sim=0.0523) — 黑色船体、黄色烟囱
  #2: US-042 (sim=0.0391) — 深灰色涂装
  #3: CN-002 (sim=0.0218) — 灰色涂装

🔍 Non-existent side number 'XX-999' → similarity fallback:
  No exact match, falling back to similarity search...
  ...

✅ Demo complete.
```

---

## 🛠️ 扩展方向

- **更大模型**：替换为 Qwen3-Embedding-4B/8B 获得更好的向量质量
- **向量数据库**：生产环境用 Milvus / Chroma 替代 JSON 文件
- **批量处理**：支持目录批量识别
- **Web UI**：用 Gradio / Streamlit 构建可视化界面
- **重排序**：加入 Qwen3-Reranker 精排提升准确率
- **增量学习**：新船只自动入库，系统越用越准

---

## 📄 License

MIT
