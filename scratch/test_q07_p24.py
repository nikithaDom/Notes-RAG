"""
test_q07_p24.py
---------------
Sends Gemini ONLY page 24 of Unit 4 PDF + Q07 using evaluate.build_prompt(),
then prints the prompt and full raw response.
"""

import sys
from pathlib import Path
# pyrefly: ignore[missing-import]
from pypdf import PdfReader
# pyrefly: ignore[missing-import]
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate


def main():
    pdf_path = evaluate.DATA_DIR / "Unit4 IO Interrupts CPU Organization.pdf"
    reader = PdfReader(pdf_path)
    page_24_text = reader.pages[23].extract_text() or ""

    test_cases = evaluate.parse_test_set(evaluate.TEST_FILE)
    q07 = next(tc for tc in test_cases if tc["id"] == 7)

    chunk = {
        "text": page_24_text,
        "filename": pdf_path.name,
        "page": 24,
    }
    prompt = evaluate.build_prompt(q07["question"], [(chunk, 1.0)])

    print("=== PROMPT ===")
    print(prompt)
    print()

    client = genai.Client(api_key=evaluate.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=evaluate.GEMINI_MODEL,
        contents=prompt,
    )

    print("=== FULL RAW RESPONSE OBJECT ===")
    print(repr(response))
    print("\n=== RESPONSE TEXT ===")
    print(response.text)


if __name__ == "__main__":
    main()
