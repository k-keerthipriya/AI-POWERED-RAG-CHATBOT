import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from rag_pipeline import RAGPipeline


def main():

    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest.py <file_path>")
        return

    file_path = Path(sys.argv[1])

    if not file_path.exists():
        print("File not found:", file_path)
        return

    if file_path.suffix.lower() == ".txt":
        text = file_path.read_text(encoding="utf-8-sig")

    elif file_path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    else:
        print("Only TXT and PDF files are supported")
        return

    pipeline = RAGPipeline()
    count = pipeline.ingest_text(text)

    print("Document ingestion completed!")
    print("File:", file_path.name)
    print("Chunks created:", count)


if __name__ == "__main__":
    main()

