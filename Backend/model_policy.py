import os

from .processors.image_processor import get_available_ocr_models


# Optional: OCR_ENGINE=paddleocr (or doctr, tesseract, easyocr, rapidocr) runs only that
# engine instead of racing every installed one. Unset keeps the multi-engine race.
# Digital PDFs and DOCX are still read directly (no OCR), whatever this is set to.
forced_ocr_engine = os.environ.get("OCR_ENGINE", "").strip().lower()


digital_pdf_extractors = ["pypdf", "pymupdf", "pdfminer", "pdfplumber"]
scanned_pdf_ocr_models = ["doctr", "paddleocr", "easyocr"]
image_ocr_models = ["doctr", "tesseract", "paddleocr", "easyocr"]

document_engine_preferences = {
    "aadhaar_full": ["paddleocr", "easyocr", "doctr"],
    "aadhaar_front": ["paddleocr", "easyocr", "doctr"],
    "aadhaar_back": ["paddleocr", "easyocr", "doctr"],
    "pan_card": ["tesseract", "doctr", "paddleocr", "easyocr"],
    "passbook": ["doctr", "paddleocr", "easyocr"],
    "invoice": ["doctr", "paddleocr", "easyocr"],
}


def get_available_models_in_policy_order(policy_models):
    available_models = set(get_available_ocr_models())

    if forced_ocr_engine:
        if forced_ocr_engine not in available_models:
            raise RuntimeError(
                f"OCR_ENGINE={forced_ocr_engine} is not installed. Available: {sorted(available_models)}"
            )
        return [forced_ocr_engine]

    return [model_name for model_name in policy_models if model_name in available_models]


def get_image_ocr_policy():
    return get_available_models_in_policy_order(image_ocr_models)


def get_scanned_pdf_ocr_policy():
    return get_available_models_in_policy_order(scanned_pdf_ocr_models)


def get_document_engine_preference(document_type, engine):
    preferred_engines = document_engine_preferences.get(document_type, [])

    if engine not in preferred_engines:
        return 0

    return len(preferred_engines) - preferred_engines.index(engine)
