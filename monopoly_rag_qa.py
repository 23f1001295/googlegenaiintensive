"""OCR + RAG question answering for a Monopoly rulebook image.

This script is a portable Python version of the Kaggle notebook created for the
Google Gen AI Intensive Hackathon. It extracts text from a rulebook image,
indexes the extracted chunks with Sentence Transformers + FAISS, and answers
questions with a Hugging Face question-answering pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
import pytesseract
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import pipeline


DEFAULT_IMAGE_PATH = "/kaggle/input/monopoly-rule-image/monopoly-rule-image.png"
DEFAULT_QUESTIONS = [
    "What is the objective of Monopoly?",
    "How does a player win?",
    "How do you set up the game?",
]
SUMMARY_QUESTIONS = {
    "Setup": "How do you set up Monopoly?",
    "Objective": "What is the objective of Monopoly?",
    "Gameplay": "How is Monopoly played?",
    "Winning Condition": "How do you win Monopoly?",
}


def extract_text_from_image(image_path: str | Path) -> str:
    """Run OCR over the supplied image and return extracted text."""
    image = Image.open(image_path)
    return pytesseract.image_to_string(image)


def chunk_text(text: str) -> list[str]:
    """Split OCR text into non-empty paragraph-style chunks."""
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]


def build_faiss_index(
    chunks: list[str],
    embedding_model_name: str = "all-MiniLM-L6-v2",
) -> tuple[SentenceTransformer, faiss.IndexFlatL2]:
    """Embed text chunks and load them into a FAISS L2 index."""
    if not chunks:
        raise ValueError("No text chunks were created from the OCR output.")

    model = SentenceTransformer(embedding_model_name)
    embeddings = model.encode(chunks)

    dimension = embeddings[0].shape[0]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype=np.float32))
    return model, index


def answer_question(
    question: str,
    chunks: list[str],
    embedding_model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    qa_pipeline,
    top_k: int = 1,
) -> dict[str, object]:
    """Retrieve the closest rule chunk and answer a natural-language question."""
    query_embedding = embedding_model.encode([question])
    distances, indices = index.search(np.array(query_embedding, dtype=np.float32), k=top_k)
    context = chunks[int(indices[0][0])]

    result = qa_pipeline(question=question, context=context)
    return {
        "question": question,
        "answer": result["answer"],
        "score": float(result["score"]),
        "context": context,
        "distance": float(distances[0][0]),
    }


def summarize_rules(
    chunks: list[str],
    embedding_model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    qa_pipeline,
) -> dict[str, str]:
    """Return a small JSON-friendly summary of core game rules."""
    return {
        label: str(
            answer_question(question, chunks, embedding_model, index, qa_pipeline)[
                "answer"
            ]
        )
        for label, question in SUMMARY_QUESTIONS.items()
    }


def run_questions(
    questions: Iterable[str],
    image_path: str | Path,
    embedding_model_name: str,
    qa_model_name: str,
    include_context: bool,
) -> list[dict[str, object]]:
    """Execute the full OCR, retrieval, and QA pipeline."""
    ocr_text = extract_text_from_image(image_path)
    print("Extracted Text Snippet:\n", ocr_text[:1000])

    chunks = chunk_text(ocr_text)
    embedding_model, index = build_faiss_index(chunks, embedding_model_name)
    qa_pipeline = pipeline("question-answering", model=qa_model_name)

    answers = [
        answer_question(question, chunks, embedding_model, index, qa_pipeline)
        for question in questions
    ]

    if not include_context:
        for answer in answers:
            answer.pop("context", None)

    return answers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer Monopoly rulebook questions from an OCR-indexed image."
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE_PATH,
        help="Path to the rulebook image. Defaults to the original Kaggle input path.",
    )
    parser.add_argument(
        "--question",
        action="append",
        dest="questions",
        help="Question to ask. Repeat this flag to ask multiple questions.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a JSON summary for setup, objective, gameplay, and winning condition.",
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Include the retrieved OCR chunk in the JSON output.",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Sentence Transformers model used for chunk embeddings.",
    )
    parser.add_argument(
        "--qa-model",
        default="distilbert-base-uncased-distilled-squad",
        help="Hugging Face question-answering model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Could not find image at {image_path}. Pass a local path with --image."
        )

    ocr_text = extract_text_from_image(image_path)
    print("Extracted Text Snippet:\n", ocr_text[:1000])

    chunks = chunk_text(ocr_text)
    embedding_model, index = build_faiss_index(chunks, args.embedding_model)
    qa_pipeline = pipeline("question-answering", model=args.qa_model)

    if args.summary:
        print(json.dumps(summarize_rules(chunks, embedding_model, index, qa_pipeline), indent=2))
        return

    questions = args.questions or DEFAULT_QUESTIONS
    answers = [
        answer_question(question, chunks, embedding_model, index, qa_pipeline)
        for question in questions
    ]

    if not args.include_context:
        for answer in answers:
            answer.pop("context", None)

    print(json.dumps(answers, indent=2))


if __name__ == "__main__":
    main()
