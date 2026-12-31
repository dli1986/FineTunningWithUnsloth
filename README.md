# D3 Knowledge SFT + RAG Integration

A specialized fine-tuning project that combines Supervised Fine-Tuning (SFT) with Retrieval-Augmented Generation (RAG) for D3 database documentation. This project creates a domain-specific language model capable of answering questions about D3 database operations and syntax.

## 🎯 Project Overview

This project enhances Llama 3.1 (8B) with domain-specific knowledge of D3 database systems by:
- Fine-tuning on custom Q&A pairs generated from D3 documentation
- Implementing RAG for dynamic context retrieval
- Using structured data extraction and AI-assisted dataset preparation

## 🏗️ Architecture

```
D3 Documentation → Data Extraction → SFT Dataset → Fine-tuned Model
                                          ↓
PDF Manual → RAG Database → Context Retrieval → Enhanced Inference
```

## ✅ Verified SFT Reference: `sft_mask_walkthrough.py`

The correct single-turn SFT recipe, verified end to end on 2026-12-30 (measured output: `sft_demo_output.txt`).
Treat it as the reference. The SFT cells in `FineTunningWithUnslothAndRAG.ipynb` predate it and have known pitfalls:
Alpaca text on a ChatML model, loss over the whole sequence, `max_steps=60`, no refusal samples, 64-token sampled eval.

Run it cell by cell (`# %%`) in VS Code. It uses Qwen2.5-0.5B-Instruct from the local HF cache; on Colab set `MODEL_ID` to `unsloth/Meta-Llama-3.1-8B-Instruct`.

| Step | What it shows | Measured |
|---|---|---|
| 1. Model card | bos / eos / pad, does the template contain bos | eos `<\|im_end\|>`, pad `<\|endoftext\|>`, pad ≠ eos |
| 2–3. JSONL → chat template → tokens | `add_special_tokens=False`; prompt is a prefix of full | 281 tokens = prompt 173 + answer 108 |
| 4. Loss mask | `labels = [-100]*len(prompt) + full[len(prompt):]` (nanoGPT x/y plus -100) | 108 / 280 positions trained, eos included |
| 5. Original LoRA recipe (CodeLlama-7b-Instruct) | input/output tokenized separately, pad == eos | 109 positions predict answer tokens from pad, 0 `</s>` |
| 6. Why mask | per-region loss before training | prompt 3.991 / answer 1.401 / unmasked 2.992 |
| 7–9. HF Trainer + LoRA | answer-only eval loss, generation stops at eos | eval loss 1.620 → 1.325 (30 steps) |

## 📊 Dataset Preparation

### SFT Dataset Creation
- **Source**: D3 Online Reference Manual
- **Extraction**: `pandas` + `async_playwright` for web scraping
- **Enhancement**: Claude 4 for Q&A pair generation
- **Format**: Structured training pairs following SFT best practices

### RAG Database Construction
- **Source**: D3 Manual PDF files
- **Structure**: JSON format with comprehensive metadata
- **Schema**:
  ```json
  {
    "id": "doc_0598",
    "title": " - GE",
    "content": "denotes a 'greater than or equal' conditional between two elements.",
    "syntax": "Syntax\nexpression GE expression",
    "examples": ["Example\nif date ge \"6/1\" then print \"yes\""],
    "options": "",
    "metadata": {
      "level": 1,
      "page_number": 284,
      "segment_type": "content",
      "section_component": "FlashBASIC",
      "has_syntax": true,
      "has_examples": true,
      "has_options": false,
      "example_count": 1,
      "content_length": 67,
      "syntax_length": 31,
      "options_length": 0
    }
  }
  ```

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas playwright transformers torch datasets
playwright install
```

### Base Model
This project uses the Llama 3.1 (8B) Alpaca configuration as the foundation:
- **Notebook**: [Llama3.1_(8B)-Alpaca.ipynb](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_(8B)-Alpaca.ipynb)
- **Model**: Meta-Llama/Llama-3.1-8B-Instruct
- **Fine-tuning**: LoRA/QLoRA for efficient training

### Training Process

1. **Data Collection**
   ```python
   # Web scraping D3 documentation
   from playwright.async_api import async_playwright
   import pandas as pd
   
   # Extract content from D3 Online Reference Manual
   # Clean and structure data for SFT preparation
   ```

2. **SFT Dataset Generation**
   - Load extracted D3 documentation
   - Use Claude 4 API with custom prompt (`prompt_sft.txt`)
   - Generate high-quality Q&A pairs
   - Format for Alpaca-style training

3. **Model Fine-tuning**
   - Follow the Colab notebook structure
   - Replace dataset with D3-specific Q&A pairs
   - Maintain same hyperparameters and training loop

4. **RAG Integration**
   - Build vector database from PDF extractions
   - Implement retrieval mechanism
   - Use same prompt template for consistency

## 📁 Project Structure

```
├── data/
│   ├── d3_manual.pdf                 # Source PDF documentation
│   ├── scraped_content.csv          # Raw scraped data
│   ├── sft_dataset.json            # Processed SFT training data
│   └── rag_database.json           # RAG vector database
├── prompts/
│   └── prompt_sft.txt              # SFT prompt template
├── scripts/
│   ├── scrape_d3_docs.py          # Web scraping script
│   ├── generate_qa_pairs.py       # Claude 4 Q&A generation
│   ├── prepare_sft_data.py        # SFT dataset preparation
│   └── extract_pdf_rag.py         # RAG database creation
├── notebooks/
│   └── d3_sft_training.ipynb      # Modified Alpaca training notebook
├── models/
│   └── d3_llama_sft/              # Fine-tuned model output
└── README.md
```

## 🔧 Configuration

### SFT Prompt Template
The project uses a consistent prompt template stored in `prompt_sft.txt` for both:
- Training data generation (with Claude 4)
- Model inference (fine-tuned model)

### Training Parameters
- **Base Model**: Llama 3.1 8B Instruct
- **Method**: LoRA fine-tuning
- **Dataset Size**: Generated from complete D3 documentation
- **Training Steps**: Optimized for domain knowledge retention

## 💡 Usage

### Training
```python
# Follow the modified Alpaca notebook with D3 dataset
# Ensure prompt consistency between SFT and inference
```

### Inference with RAG
```python
# Load fine-tuned model
# Retrieve relevant context from RAG database
# Apply same prompt template for consistent responses
```

## 🎯 Results

The fine-tuned model demonstrates improved performance on:
- D3 database syntax questions
- FlashBASIC programming queries
- System configuration and setup
- Error troubleshooting and debugging

## 🤝 Contributing

This is a personal research project focused on domain-specific fine-tuning techniques. The methodology can be adapted for other technical documentation domains.

## 📄 License

This project is for educational and research purposes. Please respect the original D3 documentation licensing terms.

## 🔗 References

- [Original Alpaca Training Notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_(8B)-Alpaca.ipynb)
- D3 Online Reference Manual
- Meta Llama 3.1 Model Documentation

---

**Note**: This project demonstrates the integration of traditional fine-tuning with modern RAG techniques for specialized domain knowledge enhancement.
