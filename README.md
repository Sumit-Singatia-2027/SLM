# Small Language Model (SLM) - Math Problem Solver

An AI-powered math problem solver with intelligent routing, tool-calling capabilities, rich input processing (PDF, OCR, LaTeX, speech), and a modern React frontend. Built with FastAPI + PyTorch transformers on `Qwen2.5-Math-1.5B-Instruct`, with a LoRA adapter fine-tuned by rejection sampling (RFT) on GSM8K train.

### Headline results (GSM8K test, 200-problem seed-42 subset; full results [below](#-results))

| Configuration | Accuracy |
|---|---|
| Base model, greedy chain-of-thought | **91.0%** |
| + LoRA v2 + self-consistency (maj@5) | **92.5%** |
| Tool-enabled loop + LoRA v2 | **87.5%** |

On the **full 1,319-problem test set**: base 84.6% → LoRA v2 **85.9%** (+1.3pp). The base number matches Qwen's published 84.8%, which is a check that the eval harness is sound.

---

## 🎯 Features

### Core Capabilities
- **Intelligent Agent System**: Router-based architecture that distinguishes between math problems and general chat using Google Gemini Flash 2.5
- **Multi-format Input Processing**: Supports text, LaTeX, PDF, OCR (images), and speech input via `UniversalMathInputProcessor`
- **Tool-Calling Framework**: Regex-routed tool loop (`src/generation/tool_loop.py`, max 5 tool calls). Runs Qwen-native ```` ```python ```` blocks in the sandbox and `<tool_call>` JSON through the tool router. Tool output goes back into the same assistant turn, and code state persists across the code blocks of one solution
- **LoRA Fine-tuning**: RFT-trained adapter (r=16, all attention + MLP projections) in `models/lora_adapter/`. It loads on top of the Instruct model and falls back to the base model if not found
- **Reproducible Evaluation**: Batched, greedy GSM8K harness (`evals/eval_gsm8k.py`) with optional self-consistency voting; every run is saved to `evals/results/*.json`
- **Conversation Memory**: Maintains context across multiple interactions using LangChain's `ConversationBufferWindowMemory` (3-turn window)
- **Modern Frontend**: Beautiful React UI with LaTeX rendering (KaTeX), markdown support, and real-time chat interface

### Available Tools
1. **SymPy Solver** (`sympy_solver`): Symbolic mathematics (derivatives, integrals, equation solving, simplification)
2. **NumPy Calculator** (`numpy_calculator`): Numerical computations (trigonometry, arithmetic, exponentials)
3. **Matplotlib Plotter** (`matplotlib_plotter`): Function visualization and graph generation
4. **Code Executor** (`code_executor`): Safe Python code execution sandbox for custom algorithms
5. **Wolfram Alpha** (`wolfram_alpha`): Advanced computations and real-world data (optional, requires API key)

---

## 🏗️ Architecture & Workflow

### System Architecture
```
User Input → Router (Gemini Flash 2.5) → Math Agent → Math Solver Inference → Tools → Response
                ↓
         Conversation Memory (3-turn window)
```

### Processing Pipeline

1. **Input Normalization**: `src/input_processing` processes various input formats:
   - Text cleaning (`text_cleaner.py`) - Unicode normalization, whitespace cleaning
   - LaTeX parsing (`latex_parser.py`) - LaTeX expression extraction
   - OCR processing (`ocr_parser.py`) - Image-to-text conversion for math expressions
   - PDF extraction (`pdf_processor.py`) - PDF text extraction with OCR fallback
   - Speech recognition (`speech_processor.py`) - Speech-to-text conversion
   - Unified formatting (`unified_formatter.py`) - `UniversalMathInputProcessor` coordinates all input types

2. **Intelligent Routing**: `src/input_processing/router.py` uses Google Gemini Flash 2.5 Preview (`gemini-2.5-flash-preview-09-2025`) to:
   - Distinguish math problems from casual chat
   - Refine contextual references (e.g., "solve that" → full problem statement)
   - Route to appropriate handler (math solver or chat response)
   - Returns JSON with `type` ("math" or "chat") and `content` (refined problem)

3. **Math Solving**: `src/agent/core.py` (`MathAgent` class) coordinates:
   - Conversation memory management (3-turn window)
   - Problem routing and refinement via router
   - Solution generation with tool-calling via `MathSolverInference`
   - LaTeX cleaning for frontend display

4. **Model & Inference**: `src/transformer/model.py` and `src/generation/inference.py`:
   - **Base Model**: `Qwen/Qwen2.5-Math-1.5B-Instruct` (loaded via HuggingFace)
   - **LoRA Adapter**: Loaded from `models/lora_adapter/` (currently LoRA v2) if present
   - **Device**: Auto-detects CUDA, falls back to CPU
   - **Decoding defaults**: greedy (temperature 0), no repetition penalty, 1024 new tokens, Qwen's official CoT prompt (`Please reason step by step, and put your final answer within \boxed{}.`). The old sampling + `repetition_penalty=1.1` setup hurt arithmetic because it penalises repeated digits
   - **Generation**: `MathGenerator.generate_with_tools` delegates to `ToolLoop` (max 5 tool calls, batched)
   - **Tool Detection**: Regex routing. ```` ```python ```` blocks go to `code_executor`, and `<tool_call>…</tool_call>` JSON goes to `ToolRouter`. Generation stops at ```` ```output ```` or `</tool_call>`, the tool runs, and its result is appended inside the same assistant turn
   - **Output Formatting**: LaTeX delimiter cleaning, final answer extraction

5. **Tool Execution**: `src/tools/` provides:
   - **Tool Registry** (`tool_registry.py`): Centralized tool management
   - **Tool Router** (`tool_router.py`): Parses and routes tool calls from model output
   - **Base Tool** (`base_tool.py`): Abstract base class for all tools
   - **Automatic Detection**: Regex-based tool call detection from model output
   - **Result Injection**: Tool results injected back into conversation context
   - **Error Handling**: Graceful error handling with formatted error messages
   - **Code Executor Sandbox**: RestrictedPython with a cross-platform timeout (`sys.settrace` deadline; the old `signal.SIGALRM` version failed on every call on Windows). Only pure-math modules can be imported (`math`, `numpy`, `sympy`, `fractions`, `itertools`, `statistics`, `datetime`, …), and there is no `os`, `open` or dunder access. `evals/security_regression.py` still passes

6. **Output Formatting**: `src/output/formatter.py`:
   - Cleans LaTeX delimiters (`\[`, `\]`, `\(`, `\)` → `$$`, `$`)
   - Extracts final answers (boxed LaTeX or "Final Answer:" patterns)
   - Formats reasoning traces with markdown

---

## 📁 Project Structure

```
SLM/
├── backend/
│   ├── api/
│   │   └── server.py              # FastAPI application and endpoints
│   ├── data/
│   │   └── rft_train.jsonl        # Rejection-sampled self-distillation data (GSM8K train)
│   ├── evals/
│   │   ├── eval_gsm8k.py          # GSM8K eval harness (cot / tools, --vote-k)
│   │   ├── results/               # Per-run JSON (summary + per-problem rows)
│   │   ├── *.log                  # Raw logs of every eval / training run
│   │   ├── security_regression.py # Sandbox escape probes
│   │   ├── tool_benchmark_v2.py   # Tool functional benchmark
│   │   └── eval_router_v2.py      # Router eval
│   ├── models/
│   │   └── lora_adapter/          # LoRA v2 adapter (RFT, r=16)
│   │       ├── adapter_config.json
│   │       ├── adapter_model.safetensors
│   │       └── train_args.json    # Exact training hyper-parameters
│   ├── scripts/
│   │   ├── deploy.py              # Deployment helper script
│   │   ├── gen_rft_data.py        # Sample K solutions/problem, keep correct ones
│   │   └── train_lora.py          # LoRA SFT (bf16, grad checkpointing, prompt-masked loss)
│   ├── src/
│   │   ├── agent/
│   │   │   └── core.py            # MathAgent - main orchestration
│   │   ├── generation/
│   │   │   ├── generator.py       # MathGenerator with tool-calling
│   │   │   ├── inference.py       # MathSolverInference pipeline
│   │   │   ├── tool_loop.py       # Regex-routed, batched tool loop (<=5 calls)
│   │   │   └── prompts.py         # Prompt templates (with_tools = Qwen TIR, with_json_tools, step_by_step, etc.)
│   │   ├── input_processing/
│   │   │   ├── __init__.py        # Exports UniversalMathInputProcessor
│   │   │   ├── router.py          # Gemini-based routing logic
│   │   │   ├── latex_parser.py    # LaTeX expression parsing
│   │   │   ├── ocr_parser.py      # OCR for math images
│   │   │   ├── pdf_processor.py   # PDF text extraction
│   │   │   ├── speech_processor.py # Speech-to-text conversion
│   │   │   ├── text_cleaner.py    # Text normalization
│   │   │   └── unified_formatter.py # UniversalMathInputProcessor
│   │   ├── output/
│   │   │   └── formatter.py       # Output formatting and LaTeX cleaning
│   │   ├── tools/
│   │   │   ├── base_tool.py       # Abstract base class for tools
│   │   │   ├── tool_registry.py   # Tool registration system
│   │   │   ├── tool_router.py     # Tool routing and execution logic
│   │   │   ├── sympy_solver.py    # Symbolic math tool
│   │   │   ├── numpy_calculator.py # Numerical computation tool
│   │   │   ├── matplotlib_plotter.py # Visualization tool
│   │   │   ├── code_executor.py   # Python code execution sandbox
│   │   │   └── wolfram_alpha.py   # Wolfram Alpha integration
│   │   └── transformer/
│   │       └── model.py           # Model wrapper with LoRA support
│   ├── requirements.txt           # Python dependencies
│   └── setup.py                   # Package configuration
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Main React component with chat UI
│   │   ├── main.jsx               # Entry point
│   │   └── index.css              # Styles (currently empty, styles in App.jsx)
│   ├── package.json               # Frontend dependencies
│   ├── vite.config.js             # Vite configuration
│   └── index.html                 # HTML entry point
├── DECISIONS.md                   # Dated log of every design decision + result
├── PLAN.md                        # Completion plan and targets
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python**: 3.10 or higher
- **Node.js**: 18+ (for frontend)
- **System Dependencies** (for PDF/OCR features):
  - Windows: Install [poppler](https://github.com/oschwartz10612/poppler-windows/releases/) and [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
  - Linux: `apt-get install tesseract-ocr poppler-utils`
  - macOS: `brew install tesseract poppler`
- **GPU** (optional): CUDA-compatible GPU for faster inference
- **API Keys** (required/optional):
  - `GOOGLE_API_KEY`: **Required** for Gemini Flash router functionality
  - `WOLFRAM_API_KEY`: Optional, for Wolfram Alpha integration

### Backend Setup

#### 1. Create Virtual Environment

**Windows:**
```powershell
cd backend
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
```

#### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 3. Configure Environment Variables

Create a `.env` file in the `backend` directory:

```env
# Required for router functionality
GOOGLE_API_KEY=your_google_api_key_here

# Optional: Wolfram Alpha integration
WOLFRAM_API_KEY=your_wolfram_api_key_here

# Optional: GPU selection
CUDA_VISIBLE_DEVICES=0
```

**Getting API Keys:**
- **Google API Key**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
- **Wolfram Alpha API Key**: Get from [Wolfram Alpha API](https://products.wolframalpha.com/api/)

#### 4. Start the Server

```bash
# Development mode with auto-reload
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

# Or use the deployment script
python scripts/deploy.py --mode local --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

**Note**: On first run, the base model (`Qwen/Qwen2.5-Math-1.5B-Instruct`) will be downloaded from HuggingFace (~3GB). This may take several minutes depending on your internet connection.

### Frontend Setup

#### 1. Install Dependencies

```bash
cd frontend
npm install
```

#### 2. Start Development Server

```bash
npm run dev
```

The frontend will be available at `http://localhost:5173`

#### 3. Build for Production

```bash
npm run build
npm run preview  # Preview production build
```
---

## 🎨 Frontend Features

- **Modern UI**: Dark theme with gradient accents and animations
- **LaTeX Rendering**: Full support for mathematical notation via KaTeX (`rehype-katex`)
- **Markdown Support**: Rich text formatting with `react-markdown`
- **Real-time Chat**: Smooth scrolling and loading indicators
- **Responsive Design**: Works on desktop and mobile devices
- **Visual Effects**: Animated snowfall (`react-snowfall`) and gradient backgrounds
- **Auto-scroll**: Automatically scrolls to latest message
- **Memory Reset**: Automatically resets backend memory on page load

---

## 📊 Results

GSM8K test set, `backend/evals/eval_gsm8k.py`, single RTX 3050 (6 GB), bf16. Accuracy is the exact match of the last `\boxed{}` answer. Every number below comes from the JSON file named in the last column (`backend/evals/results/`).

| Configuration | 200-subset (seed 42) | Full test (1,319) | s / problem* | Result file(s) |
|---|---|---|---|---|
| Base Qwen2.5-Math-1.5B-Instruct (greedy CoT) | **91.0%** | 84.6% | 1.5 | `cot_base_200`, `cot_base_full` |
| + LoRA v2 (RFT, greedy) — **shipped** | 89.5% | **85.9%** | 1.4 | `cot_lorav2_200`, `cot_v2_full` |
| + LoRA v2 + self-consistency (maj@5, T=0.7) | **92.5%** | – | 9.6 | `cot_v2_maj5_200` |
| + LoRA v3 (hard-problem RFT, greedy) | 90.5% | 85.1% | 2.9 | `cot_lorav3_200`, `cot_v3_full` |
| Tool-enabled loop, base | 85.0% | – | 4.1 | `tools2_base_200` |
| Tool-enabled loop + LoRA v2 | **87.5%** | – | 5.4 | `tools2_v2_200` |
| Tool-enabled loop + LoRA v2 + maj@5 | 89.5% | – | 21.3 | `tools_v2_maj5_200` |
| Old LoRA adapter (trained on non-Instruct base) | 86.5% | – | 1.8 | `cot_oldlora_200` |

\*Seconds per problem on the 200-subset with batched decoding (full-set runs are slower per problem: 4–5 s).

**How to read these numbers**
- At n=200 the noise is about ±2pp, so the subset alone cannot rank LoRA v2 against v3. The full 1,319-problem run does: v2 is the only adapter that beats the base model (+1.3pp, +17 problems). The base model's full-set 84.6% matches Qwen's published 84.8%.
- Self-consistency (maj@5) is reported separately from greedy decoding. It costs about 5× the compute.
- In tool mode, 100% of problems used at least one tool call. Single-run LoRA v2 + tools (87.5%, ~5 s) is the default tool configuration. Voting stays as an eval option.
- The old adapter was trained on `Qwen2.5-Math-1.5B` (base) but loaded onto the Instruct model. That mismatch cost 4.5pp, so it was replaced.

### What changed to get here
1. **Decoding fix**: greedy decoding with the official CoT prompt replaced temperature 0.1 sampling with a repetition penalty, and the token limit went from 512 to 1024. This alone lifted the base model to 91.0% on the subset.
2. **LoRA v2, trained by rejection-sampling fine-tuning (RFT)**:
   - Data: sample K=4 solutions per GSM8K *train* problem at T=0.8 (first 3,072 problems) and keep only boxed-correct ones, at most the 2 shortest per problem. That gives 5,965 examples.
   - Training: LoRA r=16, α=32 on all attention + MLP projections, lr 5e-5, 1 epoch, prompt-masked loss, bf16 with gradient checkpointing. Exact settings are in `models/lora_adapter/train_args.json`.
   - No test data is used anywhere.
3. **Tool loop rewrite**: uses the Qwen tool-integrated-reasoning (TIR) prompt, and tool output stays in the same turn. Code state persists across code blocks; before this fix, 10 of 30 wrong answers were "name not defined" errors from code blocks that each started with empty state. The sandbox also now works on Windows.

### Reproduce
```bash
cd backend
# eval (subset 0 = full 1,319 test problems)
python evals/eval_gsm8k.py --mode cot   --subset 200
python evals/eval_gsm8k.py --mode cot   --adapter models/lora_adapter --subset 0
python evals/eval_gsm8k.py --mode cot   --adapter models/lora_adapter --vote-k 5
python evals/eval_gsm8k.py --mode tools --adapter models/lora_adapter --subset 200

# LoRA training
python scripts/gen_rft_data.py --k 4 --temperature 0.8 --end 3072
python scripts/train_lora.py --out models/lora_adapter
```

Every design decision and intermediate result is logged with dates in [`DECISIONS.md`](DECISIONS.md).
