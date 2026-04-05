#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Requirements (pip):
- pillow
- pandas
- openpyxl
- xlrd>=2.0.1
- segno
- reportlab

Script de generation de tickets PDF haute qualite:
- Lit `billets.xls` ou `billets.xlsx` (colonne ID_BILLET)
- Assigne un template selon le numero sequentiel GCR5-0001 a GCR5-7999
- Ajoute QR code vectoriel (sans numero imprime)
- Assemble 4 tickets par page A4 selon le modele `alignement_billet.pdf`
- Produit les PDF dans le dossier `pdf_output/`
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import segno
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


MM_PER_INCH = 25.4
DPI_TARGET = 300
PX_PER_MM = DPI_TARGET / MM_PER_INCH

PAGE_W_PX = int(round(210 * PX_PER_MM))  # 2480 px a 300 DPI
PAGE_H_PX = int(round(297 * PX_PER_MM))  # 3508 px a 300 DPI

# Alignement cale sur le modele alignement_billet.pdf (2480x3508 px)
MODEL_TICKET_W_PX = 2251
MODEL_TICKET_H_PX = 749
MODEL_SLOTS_TOP_LEFT = [
    (115, 201),
    (115, 1007),
    (115, 1797),
    (115, 2593),
]

QR_SIZE_PX = 150  # 2x2 cm approx a 300 DPI

DEFAULT_OUTPUT_FULL = "tickets_complet.pdf"
DEFAULT_OUTPUT_TEST = "tickets_test_20.pdf"
OUTPUT_DIR_NAME = "pdf_output"
TOTAL_TICKETS_EXPECTED = 7999


@dataclass
class TicketData:
    index: int
    seq_num: int
    code: str
    qr_value: str
    template_path: Path


@dataclass
class Layout:
    page_w_px: int
    page_h_px: int
    ticket_w_px: int
    ticket_h_px: int
    slots_top_left: List[tuple[int, int]]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def px_to_pt(px: float) -> float:
    return px * 72.0 / DPI_TARGET


def resolve_paths(base_dir: Path) -> tuple[Path, Path, Path]:
    template_dir = base_dir / "template"

    excel_candidates = [base_dir / "billets.xls", base_dir / "billets.xlsx"]
    excel_path = next((p for p in excel_candidates if p.exists()), None)
    if excel_path is None:
        raise FileNotFoundError("Fichier Excel introuvable: billets.xls ou billets.xlsx")

    if not template_dir.exists() or not template_dir.is_dir():
        raise FileNotFoundError("Dossier template introuvable")

    return base_dir, template_dir, excel_path


def find_template_file(template_dir: Path, logical_name: str) -> Path:
    exts = [".jpg", ".jpeg", ".JPG", ".JPEG"]
    for ext in exts:
        candidate = template_dir / f"{logical_name}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Template manquant: {logical_name}.jpg/.jpeg dans {template_dir}")


def load_template_map(template_dir: Path) -> Dict[str, Path]:
    return {
        "VVIP": find_template_file(template_dir, "VVIP"),
        "VIP": find_template_file(template_dir, "VIP"),
        "GP": find_template_file(template_dir, "GP"),
    }


def validate_template_quality(template_map: Dict[str, Path]) -> None:
    for name, path in template_map.items():
        with Image.open(path) as img:
            dpi = img.info.get("dpi", (DPI_TARGET, DPI_TARGET))
            logging.info(
                "Template %s -> %s | taille=%sx%s | dpi=%s",
                name,
                path.name,
                img.width,
                img.height,
                dpi,
            )


def autocrop_near_white(img: Image.Image, threshold: int = 245, padding: int = 0) -> Image.Image:
    """Recadre les bordures quasi blanches du template pour reduire les marges visibles."""
    arr = np.array(img.convert("RGB"))
    mask = np.any(arr < threshold, axis=2)

    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return img

    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(img.width, int(xs.max()) + 1 + padding)
    y1 = min(img.height, int(ys.max()) + 1 + padding)

    return img.crop((x0, y0, x1, y1))


def prepare_template_readers(template_map: Dict[str, Path]) -> Dict[Path, ImageReader]:
    """Charge les templates, applique auto-crop, puis cree les ImageReader caches."""
    readers: Dict[Path, ImageReader] = {}
    for _, path in template_map.items():
        with Image.open(path) as img:
            src = img.convert("RGB")
            cropped = autocrop_near_white(src, threshold=245, padding=0)
            readers[path] = ImageReader(cropped)
            logging.info(
                "Template crop %s | src=%sx%s -> crop=%sx%s",
                path.name,
                src.width,
                src.height,
                cropped.width,
                cropped.height,
            )
    return readers


def load_excel(excel_path: Path) -> List[str]:
    """Charge la colonne ID_BILLET depuis le fichier Excel."""
    df = pd.read_excel(excel_path)
    if "ID_BILLET" not in df.columns:
        raise ValueError("Colonne ID_BILLET absente du fichier Excel")

    values = df["ID_BILLET"].dropna().astype(str).tolist()
    if not values:
        raise ValueError("Aucune valeur trouvee dans ID_BILLET")

    return values


def get_template(num: int, template_map: Dict[str, Path]) -> Path:
    """Retourne le template selon la plage sequentielle."""
    if 1 <= num <= 300:
        return template_map["VVIP"]
    if 301 <= num <= 801:
        return template_map["VIP"]
    if 802 <= num <= 7999:
        return template_map["GP"]
    raise ValueError(f"Numero hors plage attendue: {num}")


def gen_ticket_img(i: int, qr_values: Sequence[str], template_map: Dict[str, Path]) -> TicketData:
    """
    Construit les donnees ticket pour l'index i (0-based).
    Le rendu final est vectoriel/haute qualite dans le PDF.
    """
    seq_num = i + 1
    qr_value = qr_values[i]
    template_path = get_template(seq_num, template_map)

    return TicketData(
        index=i,
        seq_num=seq_num,
        code=f"GCR5-{seq_num:04d}",
        qr_value=qr_value,
        template_path=template_path,
    )


def build_layout() -> Layout:
    slots = MODEL_SLOTS_TOP_LEFT

    return Layout(
        page_w_px=PAGE_W_PX,
        page_h_px=PAGE_H_PX,
        ticket_w_px=MODEL_TICKET_W_PX,
        ticket_h_px=MODEL_TICKET_H_PX,
        slots_top_left=slots,
    )


def draw_vector_qr(
    pdf: canvas.Canvas,
    qr_value: str,
    x_top_left_px: float,
    y_top_left_px: float,
    size_px: float,
    page_h_px: int,
) -> None:
    qr = segno.make(qr_value, error="m")
    matrix = qr.matrix

    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if rows == 0 or cols == 0:
        return

    quiet = 4
    full_modules = cols + 2 * quiet
    module_px = size_px / full_modules

    x_pt = px_to_pt(x_top_left_px)
    y_bottom_pt = px_to_pt(page_h_px - (y_top_left_px + size_px))
    module_pt = px_to_pt(module_px)

    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(x_pt, y_bottom_pt, px_to_pt(size_px), px_to_pt(size_px), stroke=0, fill=1)

    pdf.setFillColorRGB(0, 0, 0)
    for r in range(rows):
        row = matrix[r]
        for c in range(cols):
            if row[c]:
                mod_x = x_pt + (c + quiet) * module_pt
                mod_y = y_bottom_pt + (rows - 1 - r + quiet) * module_pt
                pdf.rect(mod_x, mod_y, module_pt, module_pt, stroke=0, fill=1)


def draw_ticket(
    pdf: canvas.Canvas,
    ticket: TicketData,
    slot_top_left: tuple[int, int],
    layout: Layout,
    template_readers: Dict[Path, ImageReader],
) -> None:
    x_px, y_px = slot_top_left

    # Fond ticket (template image) en haute resolution
    x_pt = px_to_pt(x_px)
    y_pt = px_to_pt(layout.page_h_px - (y_px + layout.ticket_h_px))
    w_pt = px_to_pt(layout.ticket_w_px)
    h_pt = px_to_pt(layout.ticket_h_px)

    pdf.drawImage(
        template_readers[ticket.template_path],
        x_pt,
        y_pt,
        width=w_pt,
        height=h_pt,
        preserveAspectRatio=False,
        mask="auto",
    )

    # QR code: bas-droite, x=85% largeur ticket, y=10% hauteur (repere bas)
    qr_center_x = x_px + 0.85 * layout.ticket_w_px
    qr_left = qr_center_x - (QR_SIZE_PX / 2)
    qr_top = y_px + layout.ticket_h_px - (0.10 * layout.ticket_h_px) - QR_SIZE_PX

    draw_vector_qr(
        pdf=pdf,
        qr_value=ticket.qr_value,
        x_top_left_px=qr_left,
        y_top_left_px=qr_top,
        size_px=QR_SIZE_PX,
        page_h_px=layout.page_h_px,
    )


def assemble_page(
    pdf: canvas.Canvas,
    tickets_list: Sequence[TicketData],
    layout: Layout,
    template_readers: Dict[Path, ImageReader],
) -> None:
    """Assemble jusqu'a 4 tickets sur une page A4."""
    for idx, ticket in enumerate(tickets_list):
        draw_ticket(pdf, ticket, layout.slots_top_left[idx], layout, template_readers)


def generate_pdf(
    qr_values: Sequence[str],
    template_map: Dict[str, Path],
    template_readers: Dict[Path, ImageReader],
    output_pdf: Path,
    total_tickets: int,
) -> None:
    layout = build_layout()

    pdf = canvas.Canvas(str(output_pdf), pagesize=A4, pageCompression=0)
    pdf.setAuthor("Ticket Generator")
    pdf.setTitle("Billets evenement")
    pdf.setSubject("Generation de tickets avec QR")

    pages = math.ceil(total_tickets / 4)
    logging.info(
        "Generation PDF: %s | tickets=%s | pages=%s | A4=%sx%s px a %s DPI",
        output_pdf.name,
        total_tickets,
        pages,
        layout.page_w_px,
        layout.page_h_px,
        DPI_TARGET,
    )

    for page_idx in range(pages):
        start = page_idx * 4
        end = min(start + 4, total_tickets)

        page_tickets: List[TicketData] = []
        for i in range(start, end):
            ticket = gen_ticket_img(i, qr_values, template_map)
            page_tickets.append(ticket)

            if ticket.seq_num == 1 or ticket.seq_num % 100 == 0 or ticket.seq_num == total_tickets:
                logging.info("Ticket %s/%s OK (%s)", ticket.seq_num, total_tickets, ticket.code)

        assemble_page(pdf, page_tickets, layout, template_readers)
        pdf.showPage()

        if (page_idx + 1) % 100 == 0 or (page_idx + 1) == pages:
            logging.info("Page %s/%s ecrite", page_idx + 1, pages)

    pdf.save()
    logging.info("PDF genere avec succes: %s", output_pdf)


def run_generation(base_dir: Path, run_test_first_20: bool, skip_full: bool) -> None:
    _, template_dir, excel_path = resolve_paths(base_dir)
    output_dir = base_dir / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    template_map = load_template_map(template_dir)
    validate_template_quality(template_map)
    template_readers = prepare_template_readers(template_map)

    qr_values = load_excel(excel_path)

    if run_test_first_20:
        test_count = min(20, len(qr_values))
        if test_count == 0:
            raise ValueError("Aucune ligne exploitable dans ID_BILLET pour le test")
        logging.info("Test: generation des 20 premiers tickets")
        generate_pdf(
            qr_values=qr_values,
            template_map=template_map,
            template_readers=template_readers,
            output_pdf=output_dir / DEFAULT_OUTPUT_TEST,
            total_tickets=test_count,
        )

    if not skip_full:
        if len(qr_values) < TOTAL_TICKETS_EXPECTED:
            raise ValueError(
                f"Nombre de lignes insuffisant dans ID_BILLET: {len(qr_values)} "
                f"(attendu >= {TOTAL_TICKETS_EXPECTED})"
            )
        if len(qr_values) > TOTAL_TICKETS_EXPECTED:
            logging.warning(
                "ID_BILLET contient %s lignes, seules les %s premieres seront utilisees",
                len(qr_values),
                TOTAL_TICKETS_EXPECTED,
            )
        logging.info("Generation complete: %s tickets", TOTAL_TICKETS_EXPECTED)
        generate_pdf(
            qr_values=qr_values,
            template_map=template_map,
            template_readers=template_readers,
            output_pdf=output_dir / DEFAULT_OUTPUT_FULL,
            total_tickets=TOTAL_TICKETS_EXPECTED,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generation de tickets PDF A4 haute qualite")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",
        help="Dossier contenant billets.xls/xlsx et template/",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Desactive le test des 20 premiers tickets",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Genere uniquement tickets_test_20.pdf",
    )
    return parser.parse_args()


def main() -> int:
    setup_logging()
    args = parse_args()

    try:
        base_dir = Path(args.base_dir).resolve()
        run_generation(
            base_dir=base_dir,
            run_test_first_20=not args.no_test,
            skip_full=args.test_only,
        )
        return 0
    except Exception as exc:
        logging.exception("Erreur: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
