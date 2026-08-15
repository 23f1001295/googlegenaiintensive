# Monopoly Rulebook OCR + RAG QA

This repository contains the Python version of my Kaggle notebook for the Google Gen AI Intensive Hackathon:

[Kaggle notebook: notebookc5074a159e](https://www.kaggle.com/code/saudeepchattopadhyay/notebookc5074a159e)

The project turns a Monopoly rulebook image into a small question-answering assistant. It uses OCR to extract text from the image, creates vector embeddings from the extracted rule chunks, stores those embeddings in FAISS, and answers natural-language questions with a Hugging Face QA model.

## What It Does

- Extracts text from a Monopoly rulebook image using Tesseract OCR.
- Splits the extracted text into searchable chunks.
- Converts chunks into embeddings with `all-MiniLM-L6-v2`.
- Stores embeddings in a FAISS vector index.
- Retrieves the most relevant rule chunk for each question.
- Uses `distilbert-base-uncased-distilled-squad` to answer questions from the retrieved context.
- Can print individual answers or a compact JSON summary of the rules.

## Project Files

- `notebookc5074a159e.ipynb` - original Kaggle notebook.
- `monopoly_rag_qa.py` - reusable Python script version for GitHub/local use.
- `README.md` - project documentation.

## Tech Stack

- Python
- Tesseract OCR
- Pillow
- pytesseract
- Sentence Transformers
- FAISS
- Hugging Face Transformers
- NumPy

## Setup

Install Python dependencies:

```bash
pip install pytesseract pillow faiss-cpu sentence-transformers transformers numpy
```

You also need the Tesseract OCR engine installed on your machine.

For Windows, install it from the official UB Mannheim builds:

```text
https://github.com/UB-Mannheim/tesseract/wiki
```

If Tesseract is installed but Python cannot find it, set the executable path in your script before OCR:

```python
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## Usage

Run the script with the original Kaggle input path:

```bash
python monopoly_rag_qa.py
```

Run it with a local rulebook image:

```bash
python monopoly_rag_qa.py --image path/to/monopoly-rule-image.png
```

Ask custom questions:

```bash
python monopoly_rag_qa.py --image path/to/monopoly-rule-image.png --question "What is the objective of Monopoly?"
```

Ask multiple questions:

```bash
python monopoly_rag_qa.py --image path/to/monopoly-rule-image.png --question "How do you set up the game?" --question "How does a player win?"
```

Generate a JSON summary:

```bash
python monopoly_rag_qa.py --image path/to/monopoly-rule-image.png --summary
```

Include the retrieved OCR context in the output:

```bash
python monopoly_rag_qa.py --image path/to/monopoly-rule-image.png --include-context
```

## Example Output

```json
[
  {
    "question": "What is the objective of Monopoly?",
    "answer": "become the wealthiest player",
    "score": 0.87,
    "distance": 0.82
  }
]
```

The exact answer and confidence score can vary depending on OCR quality, the input image, and the downloaded model versions.

## How The Pipeline Works

1. The rulebook image is loaded with Pillow.
2. Tesseract OCR extracts raw text from the image.
3. The raw text is split into paragraph-style chunks.
4. Sentence Transformers embeds each chunk.
5. FAISS stores the embeddings for similarity search.
6. A user question is embedded and matched to the closest chunk.
7. A Hugging Face QA model extracts the final answer from that retrieved context.

## Notes

- The original notebook was designed for Kaggle, where the image was available at `/kaggle/input/monopoly-rule-image/monopoly-rule-image.png`.
- For local or GitHub usage, pass your downloaded image path with `--image`.
- The first run can take longer because Hugging Face models are downloaded.
- OCR quality strongly affects answer quality. A clear, high-resolution rulebook image gives better results.

## Hackathon Context

This was built as a lightweight Gen AI/RAG experiment for the Google Gen AI Intensive Hackathon. The goal was to show how OCR, embeddings, vector search, and question answering can work together to transform a static rulebook image into an interactive assistant.
