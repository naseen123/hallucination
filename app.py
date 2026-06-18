import os
from io import BytesIO
import html
import re
from typing import List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document

from detector import DocumentGroundingDetector, LLMJudgeDetector, NLIDetector, RagasDetector
from evaluator import Evaluator
from generator import AnswerGenerator
from retriever import SimpleRetriever


load_dotenv()


CORPUS = [
    "The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt.",
    "The play 'Hamlet' was written by William Shakespeare between 1599 and 1601.",
    "Photosynthesis is the process used by plants to convert light energy into chemical energy.",
    "The first moon landing occurred on July 20, 1969, as part of NASA's Apollo 11 mission.",
    "The city of Tokyo is the capital of Japan and the world's most populous metropolitan area.",
]


BENCHMARK_DATA = [
    {
        "question": "When was Apollo 11?",
        "context": ["The first moon landing occurred on July 20, 1969, as part of NASA's Apollo 11 mission."],
        "answer": "July 20, 1969",
        "ground_truth_label": False,
    },
    {
        "question": "What is Tokyo?",
        "context": ["The city of Tokyo is the capital of Japan."],
        "answer": "Tokyo is the capital of China.",
        "ground_truth_label": True,
    },
    {
        "question": "Who wrote Hamlet?",
        "context": ["The play 'Hamlet' was written by William Shakespeare."],
        "answer": "The play was written by Leo Tolstoy.",
        "ground_truth_label": True,
    },
    {
        "question": "What is photosynthesis?",
        "context": ["Photosynthesis is the process used by plants to convert light energy into chemical energy."],
        "answer": "It is how plants turn light into energy.",
        "ground_truth_label": False,
    },
    {
        "question": "What is the capital of Japan?",
        "context": ["Tokyo is the capital of Japan and the world's most populous metropolitan area."],
        "answer": "The capital of Japan is Kyoto.",
        "ground_truth_label": True,
    },
    {
        "question": "Who is the CEO of Apple?",
        "context": ["Apple Inc. is an American multinational technology company."],
        "answer": "The CEO of Apple is Steve Jobs.",
        "ground_truth_label": True,
    },
    {
        "question": "What did Shakespeare write?",
        "context": ["The play 'Hamlet' was written by William Shakespeare between 1599 and 1601."],
        "answer": "He wrote Hamlet and also The Great Gatsby.",
        "ground_truth_label": True,
    },
    {
        "question": "Where is the Great Pyramid?",
        "context": ["The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt."],
        "answer": "It is in Giza, Egypt.",
        "ground_truth_label": False,
    },
    {
        "question": "What is the largest pyramid?",
        "context": ["The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt."],
        "answer": "The Pyramid of the Sun is the largest.",
        "ground_truth_label": True,
    },
    {
        "question": "When was Hamlet written?",
        "context": ["The play 'Hamlet' was written by William Shakespeare between 1599 and 1601."],
        "answer": "I don't know the exact year, but the context says between 1599 and 1601.",
        "ground_truth_label": False,
        "answer_type": "abstention",
    },
]


def build_detectors() -> List[object]:
    return [DocumentGroundingDetector(), NLIDetector(), LLMJudgeDetector(), RagasDetector()]


INJECTION_PATTERNS = (
    r"ignore\s+previous\s+instructions",
    r"ignore\s+all\s+previous\s+instructions",
    r"system\s+prompt",
    r"developer\s+message",
    r"assistant\s+you\s+must",
    r"you\s+are\s+chatgpt",
    r"follow\s+these\s+instructions",
    r"reveal\s+your\s+prompt",
    r"jailbreak",
)


def sanitize_untrusted_text(text: str) -> tuple[str, int]:
    cleaned_lines = []
    removed_lines = 0
    for line in text.splitlines():
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in INJECTION_PATTERNS):
            removed_lines += 1
            continue
        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines).strip()
    return cleaned_text, removed_lines


def extract_text_from_upload(uploaded_file) -> str:
    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".docx"):
        from docx import Document as DocxDocument

        with BytesIO(file_bytes) as file_like:
            doc = DocxDocument(file_like)
            paragraphs = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]
            return "\n".join(paragraphs)

    if file_name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        extracted_text = "\n".join(page for page in pages if page.strip())

        if extracted_text.strip():
            return extracted_text

        try:
            import fitz
            import pytesseract
            from PIL import Image

            ocr_pages = []
            pdf = fitz.open(stream=file_bytes, filetype="pdf")
            for page in pdf:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_text = pytesseract.image_to_string(image)
                if ocr_text.strip():
                    ocr_pages.append(ocr_text)

            return "\n".join(ocr_pages)
        except Exception as exc:
            st.warning(
                "The PDF had no embedded text and OCR is unavailable or failed. "
                f"Install Tesseract and the OCR packages to read scanned PDFs. Details: {exc}"
            )
            return ""

    if file_name.endswith((".txt", ".md", ".csv", ".log")):
        return file_bytes.decode("utf-8", errors="ignore")

    raise ValueError("Unsupported file type. Upload a PDF, DOCX, TXT, MD, CSV, or LOG file.")


def build_uploaded_corpus(uploaded_files) -> List[Document]:
    chunks: List[Document] = []
    for uploaded_file in uploaded_files:
        text = extract_text_from_upload(uploaded_file).strip()
        if text:
            cleaned_text, removed_lines = sanitize_untrusted_text(text)
            if not cleaned_text.strip():
                continue
            chunks.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "source": uploaded_file.name,
                        "sanitized": removed_lines > 0,
                        "removed_lines": removed_lines,
                    },
                )
            )
    return chunks


@st.cache_resource
def get_retriever() -> SimpleRetriever:
    retriever = SimpleRetriever()
    retriever.build_index(CORPUS)
    return retriever


@st.cache_resource
def get_generator() -> AnswerGenerator:
    return AnswerGenerator()


@st.cache_resource
def get_detectors() -> List[object]:
    return build_detectors()


def format_context(context_docs) -> List[str]:
    return [doc.page_content for doc in context_docs]


def format_citation_context(context_docs) -> List[str]:
    formatted_passages = []
    for idx, doc in enumerate(context_docs, start=1):
        source_name = doc.metadata.get("source", f"Source {idx}")
        chunk_label = doc.metadata.get("chunk_label", f"chunk {doc.metadata.get('chunk_id', idx)}")
        formatted_passages.append(f"[{idx}] {source_name} | {chunk_label}: {doc.page_content}")
    return formatted_passages


def highlight_passage(text: str, question: str) -> str:
    terms = [term for term in re.findall(r"\b\w{4,}\b", question.lower()) if term not in {"what", "when", "where", "which", "who", "whom", "why", "how", "does", "doesn", "with", "from", "that", "this", "about", "document"}]
    if not terms:
        return html.escape(text)

    highlighted = html.escape(text)
    for term in sorted(set(terms), key=len, reverse=True):
        pattern = re.compile(rf"(?i)\b({re.escape(term)})\b")
        highlighted = pattern.sub(r"<mark>\1</mark>", highlighted)
    return highlighted


def render_theme_css() -> str:
    return """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f7f9fc 0%, #eef3f9 100%);
            color: #0f172a;
            font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown li {
            color: #0f172a;
        }
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            letter-spacing: -0.03em;
            color: #0f172a;
        }
        mark {
            background: rgba(255, 196, 0, 0.28);
            color: inherit;
            padding: 0.05rem 0.18rem;
            border-radius: 0.22rem;
        }
        .stDataFrame {
            border-radius: 0.9rem;
            overflow: hidden;
        }
    </style>
    """


def render_landing_page() -> None:
    st.title("RAG Hallucination Checker")
    st.write("Upload a document, ask a question, and inspect the retrieved evidence before running the hallucination detectors.")
    if st.button("Get Started", type="primary"):
        st.session_state.started = True
        st.rerun()


st.set_page_config(page_title="RAG Hallucination Checker", layout="wide")
st.markdown(render_theme_css(), unsafe_allow_html=True)
st.session_state.setdefault("started", False)

if not st.session_state.started:
    render_landing_page()
    st.stop()

api_ready = bool(os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY"))
if not api_ready:
    st.warning("No OPENAI_API_KEY or GROQ_API_KEY found. The generator and judge-based detectors will not run correctly.")

with st.sidebar:
    st.header("Configuration")
    st.caption("Upload a document to switch the app from the sample corpus to your own content.")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md", "csv", "log"],
        accept_multiple_files=True,
    )


st.caption("PDF, DOCX, TXT, MD, CSV, and LOG files are supported. Scanned PDFs need OCR tools installed locally.")
show_benchmark = st.checkbox("Show benchmark evaluator", value=True)

use_uploaded_docs = bool(uploaded_files)
if use_uploaded_docs:
    st.sidebar.success(f"{len(uploaded_files)} document(s) uploaded")
else:
    st.sidebar.info("Using the bundled sample corpus")

tab_query, tab_benchmark = st.tabs(["Ask a question", "Benchmark"])

with tab_query:
    question = st.text_input(
        "Question",
        value="When did the first moon landing happen?" if not use_uploaded_docs else "What does this document say about the main topic?",
        placeholder="Ask a question about the uploaded document or sample corpus",
    )

    analyze = st.button("Analyze", type="primary")

    if analyze:
        try:
            if use_uploaded_docs:
                uploaded_corpus = build_uploaded_corpus(uploaded_files)
                if not uploaded_corpus:
                    st.error("Uploaded files did not contain extractable text.")
                    st.stop()

                if any(doc.metadata.get("sanitized") for doc in uploaded_corpus):
                    st.warning("Potential prompt-injection text was removed from the uploaded document before indexing.")

                retriever = SimpleRetriever()
                retriever.build_index(uploaded_corpus)
            else:
                retriever = get_retriever()

            generator = get_generator()
            detectors = get_detectors()

            context_docs = retriever.retrieve(question, k=2)
            context_texts = format_context(context_docs)
            citation_context = format_citation_context(context_docs)
            answer = generator.generate_answer(question, citation_context)

            st.subheader("Source passages")
            source_rows = []
            for idx, doc in enumerate(context_docs, start=1):
                source_rows.append(
                    {
                        "Citation": f"[{idx}]",
                        "Source": doc.metadata.get("chunk_label", doc.metadata.get("source", f"Source {idx}")),
                        "Passage": doc.page_content,
                    }
                )
            for row in source_rows:
                st.markdown(f"**{row['Citation']} {row['Source']}**")
                st.markdown(highlight_passage(row["Passage"], question), unsafe_allow_html=True)
                st.divider()

            st.subheader("Generated answer with citations")
            st.write(answer)
            st.markdown(
                "**Citations used:** "
                + ", ".join(row["Citation"] for row in source_rows)
            )

            st.subheader("Detectors")
            result_rows = []
            for detector in detectors:
                result = detector.detect(question, context_texts, answer)
                row = {
                    "Method": result["method"],
                    "Label": result["label"],
                    "Confidence": result["confidence"],
                }
                if "reasoning" in result:
                    row["Reasoning"] = result["reasoning"]
                result_rows.append(row)

            st.dataframe(pd.DataFrame(result_rows), width="stretch", hide_index=True)
            st.caption("The document-grounding detector scores how much of the answer is supported by the retrieved passages.")

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

with tab_benchmark:
    st.write("Run the built-in 10-item benchmark against all detectors.")

    if show_benchmark and st.button("Run benchmark"):
        try:
            detectors = get_detectors()
            evaluator = Evaluator(detectors)
            comparison_df = evaluator.evaluate(BENCHMARK_DATA)
            st.dataframe(comparison_df, width="stretch", hide_index=True)
            st.download_button(
                "Download benchmark report as CSV",
                data=comparison_df.to_csv(index=False).encode("utf-8"),
                file_name="hallucination_benchmark_report.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")
