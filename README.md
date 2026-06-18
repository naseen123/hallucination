# RAG Hallucination Detection System

A complete Python-based system to detect hallucinations in Retrieval-Augmented Generation (RAG) pipelines.

## Features

- **Retriever**: Uses FAISS and `sentence-transformers/all-MiniLM-L6-v2` for efficient similarity search.
- **Generator**: Uses LangChain and OpenAI GPT-3.5/4 to generate context-aware answers.
- **Detectors**:
  - **RAGAS**: Uses the RAGAS `faithfulness` metric for a normalized scoring approach.
  - **LLM-as-Judge**: Uses GPT-4o to perform a high-level reasoning assessment of faithfulness.
- **Evaluator**: Calculates Precision, Recall, and F1-score for each detection method on an expanded 10-query benchmark dataset.

## Installation

1. Clone or download the project.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your OpenAI API key:
   ```env
   OPENAI_API_KEY=sk-your-key-here
   ```

## Usage

Run the main orchestration script:

```bash
python main.py
```

This will:

1. Index a small sample corpus.
2. Run several sample queries through the RAG pipeline.
3. Detect hallucinations using multiple methods (NLI, LLM Judge, and RAGAS).
4. Run an expanded 10-point benchmark evaluation and print a performance comparison table.

Run the web app in your browser:

```bash
streamlit run app.py
```

The web app lets you upload documents, ask questions, inspect the retrieved source passages, view the generated answer with citations, and run the benchmark evaluator from a browser UI.

Supported uploads include PDF, DOCX, TXT, MD, CSV, and LOG files. Scanned PDFs can be read if OCR tools are installed locally.

The evaluation path now treats explicit abstentions such as "I don't know" as a separate class, so hallucination metrics are computed only on non-abstaining answers.

The Streamlit UI includes a clean light theme, a report-style results section, and a CSV download for benchmark output.

## Project Structure

- `retriever.py`: Vector store initialization and retrieval logic.
- `generator.py`: LLM prompting and answer generation.
- `detector.py`: Hallucination detection implementations (NLI, LLM Judge).
- `evaluator.py`: Performance metrics and benchmark logic.
- `main.py`: Entry point for the system.
- `app.py`: Streamlit web interface for interactive checking.
- `requirements.txt`: Python dependencies.
