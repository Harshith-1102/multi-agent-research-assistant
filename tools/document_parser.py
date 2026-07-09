"""
Document Parser
Extracts plain text from uploaded PPT, PDF, and DOCX files.

WHY THIS FILE EXISTS:
PPT/PDF/DOCX are binary formats — Python can't just read them as text.
Each format needs its own library to unpack the content. This file
hides that complexity behind ONE simple function: parse_document().

WHY WE TAG EACH CHUNK WITH A LOCATION:
This is what makes the "reasoning" feature possible later. When the
Compiler Agent writes the final report, it can say "According to Slide 4"
or "According to Page 2" instead of just giving an unsourced answer.
Without location tags, we'd lose this traceability.
"""

import os
from typing import List, Dict


def parse_pptx(filepath: str) -> List[Dict]:
    """
    Extracts text from a .pptx file, one chunk per slide.
    Returns: [{"text": str, "source_type": "ppt", "location": "Slide 1"}, ...]
    """
    from pptx import Presentation

    chunks = []
    prs = Presentation(filepath)

    for i, slide in enumerate(prs.slides, start=1):
        slide_text_parts = []

        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in paragraph.runs)
                    if text.strip():
                        slide_text_parts.append(text.strip())

            # Also grab text from tables, if present
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            slide_text_parts.append(cell.text.strip())

        slide_text = "\n".join(slide_text_parts)

        if slide_text.strip():
            chunks.append({
                "text": slide_text,
                "source_type": "ppt",
                "location": f"Slide {i}",
            })

    return chunks


def parse_pdf(filepath: str) -> List[Dict]:
    """
    Extracts text from a .pdf file, one chunk per page.
    Returns: [{"text": str, "source_type": "pdf", "location": "Page 1"}, ...]
    """
    from pypdf import PdfReader

    chunks = []
    reader = PdfReader(filepath)

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            chunks.append({
                "text": text.strip(),
                "source_type": "pdf",
                "location": f"Page {i}",
            })

    return chunks


def parse_docx(filepath: str) -> List[Dict]:
    """
    Extracts text from a .docx file, grouped into chunks of ~10 paragraphs.
    DOCX has no natural "page" boundary in the file format itself, so we
    group paragraphs into numbered sections instead.
    Returns: [{"text": str, "source_type": "docx", "location": "Section 1"}, ...]
    """
    from docx import Document

    doc = Document(filepath)
    chunks = []

    paragraphs_per_section = 10
    current_section = []
    section_num = 1

    for para in doc.paragraphs:
        if para.text.strip():
            current_section.append(para.text.strip())

        if len(current_section) >= paragraphs_per_section:
            chunks.append({
                "text": "\n".join(current_section),
                "source_type": "docx",
                "location": f"Section {section_num}",
            })
            current_section = []
            section_num += 1

    # Add any leftover paragraphs as a final section
    if current_section:
        chunks.append({
            "text": "\n".join(current_section),
            "source_type": "docx",
            "location": f"Section {section_num}",
        })

    return chunks


def parse_document(filepath: str) -> List[Dict]:
    """
    Main entry point — detects file type from extension and routes
    to the correct parser.

    Args:
        filepath: path to the uploaded file

    Returns:
        List of chunks: [{"text": str, "source_type": str, "location": str}, ...]

    Raises:
        ValueError if the file extension isn't supported
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pptx":
        return parse_pptx(filepath)
    elif ext == ".pdf":
        return parse_pdf(filepath)
    elif ext == ".docx":
        return parse_docx(filepath)
    else:
        raise ValueError(
            f"Unsupported file type: '{ext}'. Supported formats: .pptx, .pdf, .docx"
        )
