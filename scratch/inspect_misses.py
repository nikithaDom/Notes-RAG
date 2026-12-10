from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate


def get_expected_pdf(source_raw: str, pdf_map: dict):
    for key, path in pdf_map.items():
        if key.lower() in source_raw.lower():
            return path
    return None


def main():
    test_cases = evaluate.parse_test_set(evaluate.TEST_FILE)
    embedder = SentenceTransformer(evaluate.EMBED_MODEL)
    all_chunks, embeddings = evaluate.build_index(evaluate.DATA_DIR, embedder)

    pdf_map = {}
    for p in sorted(evaluate.DATA_DIR.glob("*.pdf")):
        if "Unit3" in p.name:
            pdf_map["Unit 3"] = p
        elif "Unit4" in p.name:
            pdf_map["Unit 4"] = p
        elif "Unit5" in p.name:
            pdf_map["Unit 5"] = p

    for tc in test_cases:
        if not tc["pages"]:
            continue

        results_k5 = evaluate.retrieve(
            tc["question"], all_chunks, embeddings, embedder, top_k=5
        )
        hit_k5 = evaluate.is_hit(results_k5, tc["pages"])
        hit_k3 = evaluate.is_hit(results_k5[:3], tc["pages"])

        if not hit_k5:
            print("=" * 75)
            print(f"Q{tc['id']:02d} [MISS at top-5] (top-3: {'HIT' if hit_k3 else 'MISS'})")
            print(f"Question: {tc['question']}")
            print(f"Expected Source: {tc['source_raw']} | Pages: {tc['pages']}")

            pdf_path = get_expected_pdf(tc["source_raw"], pdf_map)
            if pdf_path:
                reader = PdfReader(pdf_path)
                for pg in tc["pages"]:
                    txt = reader.pages[pg - 1].extract_text() or "(no text)"
                    print(f"\n--- Expected Page Text ({pdf_path.name}, p.{pg}) ---")
                    print(txt.strip())

            print("\n--- Top 5 Retrieved Chunks ---")
            for rank, (chunk, score) in enumerate(results_k5, start=1):
                print(
                    f"  [{rank}] {chunk['filename']} | Page {chunk['page']} | score={float(score):.4f}"
                )
                print(f"      {chunk['text'].strip()}")
                print()


if __name__ == "__main__":
    main()
