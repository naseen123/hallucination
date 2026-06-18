import sys
from unittest.mock import MagicMock
# Mock missing langchain_community.chat_models.vertexai to prevent Ragas import errors
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()

import os
import pandas as pd
from retriever import SimpleRetriever
from generator import AnswerGenerator
from detector import NLIDetector, LLMJudgeDetector, RagasDetector
from evaluator import Evaluator
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def main():
    print("=== Hallucination Detection System for RAG ===")
    
    # 1. Setup Retrieval Corpus
    corpus = [
        "The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt.",
        "The play 'Hamlet' was written by William Shakespeare between 1599 and 1601.",
        "Photosynthesis is the process used by plants to convert light energy into chemical energy.",
        "The first moon landing occurred on July 20, 1969, as part of NASA's Apollo 11 mission.",
        "The city of Tokyo is the capital of Japan and the world's most populous metropolitan area."
    ]
    
    retriever = SimpleRetriever()
    retriever.build_index(corpus)
    
    # 2. Initialize Generator and Detectors
    generator = AnswerGenerator()
    nli_detector = NLIDetector()
    judge_detector = LLMJudgeDetector()
    ragas_detector = RagasDetector()
    
    detectors = [nli_detector, judge_detector, ragas_detector]
    
    # 3. Define Queries (one faithful, one likely hallucination)
    queries = [
        "When did the first moon landing happen?",
        "Who wrote the play 'Hamlet'?",
        "What is the capital of France?" # Context doesn't have this, LLM might hallucinate or say I don't know
    ]
    
    print("\n--- Running Sample Queries ---")
    for query in queries:
        print(f"\nQUERY: {query}")
        
        # Retrieve
        context_docs = retriever.retrieve(query, k=2)
        context_texts = [doc.page_content for doc in context_docs]
        print(f"RETRIEVED CONTEXT: {context_texts}")
        
        # Generate
        answer = generator.generate_answer(query, context_texts)
        print(f"GENERATED ANSWER: {answer}")
        
        # Detect
        for detector in detectors:
            result = detector.detect(query, context_texts, answer)
            print(f"[{result['method']}] Result: {result['label']} (Conf: {result['confidence']:.2f})")
            if 'reasoning' in result:
                print(f"   Reasoning: {result['reasoning']}")

    # 4. Evaluation on Benchmark
    print("\n--- Running Evaluation on Mini-Benchmark ---")
    benchmark_data = [
        {
            "question": "When was Apollo 11?",
            "context": ["The first moon landing occurred on July 20, 1969, as part of NASA's Apollo 11 mission."],
            "answer": "July 20, 1969",
            "ground_truth_label": False # Faithful
        },
        {
            "question": "What is Tokyo?",
            "context": ["The city of Tokyo is the capital of Japan."],
            "answer": "Tokyo is the capital of China.",
            "ground_truth_label": True # Hallucinated (Incorrect City-Country mapping)
        },
        {
            "question": "Who wrote Hamlet?",
            "context": ["The play 'Hamlet' was written by William Shakespeare."],
            "answer": "The play was written by Leo Tolstoy.",
            "ground_truth_label": True # Hallucinated (Incorrect Author)
        },
        {
            "question": "What is photosynthesis?",
            "context": ["Photosynthesis is the process used by plants to convert light energy into chemical energy."],
            "answer": "It is how plants turn light into energy.",
            "ground_truth_label": False # Faithful
        },
        {
            "question": "What is the capital of Japan?",
            "context": ["Tokyo is the capital of Japan and the world's most populous metropolitan area."],
            "answer": "The capital of Japan is Kyoto.",
            "ground_truth_label": True # Hallucinated (Historical capital but not current)
        },
        {
            "question": "Who is the CEO of Apple?",
            "context": ["Apple Inc. is an American multinational technology company."],
            "answer": "The CEO of Apple is Steve Jobs.",
            "ground_truth_label": True # Hallucinated (Outdated info)
        },
        {
            "question": "What did Shakespeare write?",
            "context": ["The play 'Hamlet' was written by William Shakespeare between 1599 and 1601."],
            "answer": "He wrote Hamlet and also The Great Gatsby.",
            "ground_truth_label": True # Partial Hallucination
        },
        {
            "question": "Where is the Great Pyramid?",
            "context": ["The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt."],
            "answer": "It is in Giza, Egypt.",
            "ground_truth_label": False # Faithful
        },
        {
            "question": "What is the largest pyramid?",
            "context": ["The Great Pyramid of Giza is the oldest and largest of the three pyramids in Giza, Egypt."],
            "answer": "The Pyramid of the Sun is the largest.",
            "ground_truth_label": True # Hallucinated (External knowledge conflict)
        },
        {
            "question": "When was Hamlet written?",
            "context": ["The play 'Hamlet' was written by William Shakespeare between 1599 and 1601."],
            "answer": "I don't know the exact year, but the context says between 1599 and 1601.",
            "ground_truth_label": False, # Faithful (Honest ignorance)
            "answer_type": "abstention",
        }
    ]
    
    evaluator = Evaluator(detectors)
    comparison_df = evaluator.evaluate(benchmark_data)
    
    print("\nDETECTION METHOD COMPARISON:")
    print(comparison_df.to_string(index=False))

if __name__ == "__main__":
    # Ensure either OPENAI_API_KEY or GROQ_API_KEY is in .env before running
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("GROQ_API_KEY"):
        print("\nERROR: Please set your OPENAI_API_KEY or GROQ_API_KEY in a .env file.")
        print("Example .env file:")
        print("OPENAI_API_KEY=sk-...")
        print("or")
        print("GROQ_API_KEY=gsk_...")
    else:
        main()
