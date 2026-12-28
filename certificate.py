"""
PDF verification certificate (fpdf2).

Includes the file identity (SHA-256), a QR code, the overall verdict and the
per-axis results. All text that can come from users or models is normalised
to the Latin-1 range supported by the built-in PDF fonts and length-capped,
so arbitrary Unicode (Arabic, emoji, smart quotes) can never crash rendering.
"""

import datetime
import logging
import unicodedata
from typing import Any

import qrcode
from fpdf import FPDF
from fpdf.enums import XPos, YPos

logger = logging.getLogger("trustcheck.certificate")

ACCENT = (0, 200, 83)
AMBER = (255, 145, 0)
PURPLE = (156, 39, 176)
BLUE = (33, 150, 243)
RED = (255, 23, 68)

_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u2022": "*",
    "\u00a0": " ",
    "\u2192": "->",
    "\u2190": "<-",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00d7": "x",
}


def pdf_text(value: Any, max_chars: int = 600) -> str:
    """Render-safe text for the core PDF fonts (Latin-1), length-capped."""
    if value is None:
        return ""
    text = str(value)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    out = []
    for ch in text:
        if ch in "\n\t" or (ch >= " " and ord(ch) < 256 and ch != "\x7f"):
            out.append(ch)
            continue
        decomposed = unicodedata.normalize("NFKD", ch)
        ascii_part = "".join(c for c in decomposed if ord(c) < 128 and c.isprintable())
        out.append(ascii_part if ascii_part else "?")
    return "".join(out)


def _label(value: Any, default: str = "N/A") -> str:
    if not value:
        return default
    return pdf_text(str(value).replace("_", " ").title(), 80)


def _pct(value: Any) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"


class TrustCheckCertificate(FPDF):
    """FPDF subclass with a branded header and footer."""

    generated_at = ""

    def header(self):
        self.set_fill_color(14, 17, 23)
        self.rect(0, 0, 210, 25, "F")
        self.set_xy(10, 6)
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(*ACCENT)
        self.cell(100, 12, "TRUSTCHECK", align="L")
        self.set_xy(100, 6)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(170, 170, 170)
        self.cell(100, 12, "Digital Content Verification Certificate", align="R")
        self.set_xy(10, 33)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} | Generated {self.generated_at}", align="C")


def _qr_image(data: str):
    qr = qrcode.QRCode(version=None, box_size=6, border=2, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#00C853", back_color="#0E1117")
    return img.get_image() if hasattr(img, "get_image") else img


def _section(pdf: FPDF, title: str, color: tuple = ACCENT):
    if pdf.get_y() > 250:
        pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*color)
    pdf.cell(0, 10, pdf_text(title, 80), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(*color)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_text_color(50, 50, 50)
    pdf.set_font("Helvetica", "", 10)


def _kv(pdf: FPDF, key: str, value: Any, width: float = 0, max_chars: int = 300):
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(55, 7, pdf_text(f"{key}:", 60))
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(width, 7, pdf_text(value, max_chars), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _paragraph(pdf: FPDF, text: Any, max_chars: int = 800, style: str = ""):
    if not text:
        return
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", style, 9)
    pdf.multi_cell(0, 5.5, pdf_text(text, max_chars), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def generate_certificate(
    file_hash: str,
    filename: str,
    authenticity_result: dict | None = None,
    context_result: dict | None = None,
    fact_check_result: dict | None = None,
    geo_result: dict | None = None,
    credibility_result: dict | None = None,
    heatmap_result: dict | None = None,
    synthesis_result: dict | None = None,
    verify_url: str | None = None,
) -> bytes:
    """Build the PDF certificate and return it as bytes."""
    now = datetime.datetime.now(datetime.UTC)
    pdf = TrustCheckCertificate()
    pdf.generated_at = now.strftime("%Y-%m-%d %H:%M UTC")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # File identity, with the QR code to the right of it.
    qr_data = verify_url or f"sha256:{file_hash}"
    try:
        pdf.image(_qr_image(qr_data), x=160, y=33, w=38)
    except Exception as exc:  # the certificate is still valid without the QR code
        logger.warning("QR code rendering failed (%s)", type(exc).__name__)
    _section(pdf, "FILE IDENTITY")
    identity_width = 95
    _kv(pdf, "Filename", filename or "uploaded file", identity_width, 120)
    _kv(pdf, "SHA-256", file_hash[:32], identity_width)
    pdf.set_x(pdf.l_margin + 55)
    pdf.multi_cell(identity_width, 7, pdf_text(file_hash[32:64]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    _kv(pdf, "Analysis date", now.strftime("%Y-%m-%d %H:%M:%S UTC"), identity_width)
    pdf.set_y(max(pdf.get_y(), 75))
    pdf.ln(2)

    if synthesis_result:
        risk_level = str(synthesis_result.get("risk_level") or "").upper()
        color = RED if risk_level in ("CRITICAL", "HIGH") else AMBER if risk_level == "MEDIUM" else ACCENT
        _section(pdf, "OVERALL VERDICT", color)
        _kv(pdf, "Verdict", _label(synthesis_result.get("verdict")))
        if synthesis_result.get("trust_score") is not None:
            _kv(pdf, "Trust score", f"{synthesis_result.get('trust_score')} / 100")
        _kv(pdf, "Risk level", f"{risk_level or 'N/A'} ({_pct(synthesis_result.get('risk_score'))})")
        if synthesis_result.get("confidence") is not None:
            _kv(pdf, "Confidence", _pct(synthesis_result.get("confidence")))
        _paragraph(pdf, synthesis_result.get("narrative") or synthesis_result.get("reasoning"), 900, "I")
        pdf.ln(4)

    if authenticity_result:
        _section(pdf, "AXIS A: CONTENT AUTHENTICITY")
        _kv(pdf, "Verdict", _label(authenticity_result.get("verdict")))
        _kv(pdf, "Confidence", _pct(authenticity_result.get("confidence", 0)))
        _kv(pdf, "Model", authenticity_result.get("model_used", "N/A"), 0, 120)
        _paragraph(pdf, authenticity_result.get("details"), 700)
        pdf.ln(4)

    if context_result:
        _section(pdf, "AXIS B.1: CONTEXTUAL CONSISTENCY", AMBER)
        _kv(pdf, "Verdict", _label(context_result.get("verdict")))
        _kv(pdf, "Match score", _pct(context_result.get("match_score", 0)))
        _paragraph(pdf, context_result.get("analysis"), 700)
        pdf.ln(4)

    if fact_check_result:
        _section(pdf, "AXIS B.2: FACT CHECK", AMBER)
        _kv(pdf, "Verdict", _label(fact_check_result.get("verdict")))
        _kv(pdf, "Score", _pct(fact_check_result.get("score", 0)))
        _kv(pdf, "Source", fact_check_result.get("source", "N/A"), 0, 80)
        _paragraph(pdf, fact_check_result.get("details"), 500)
        pdf.ln(4)

    if geo_result:
        _section(pdf, "AXIS B.3: GEOLOCATION", AMBER)
        _kv(pdf, "GPS data", "Found" if geo_result.get("has_gps") else "Not found")
        loc = geo_result.get("geocoded_location") or {}
        if loc:
            _kv(pdf, "Location", loc.get("display_name", "N/A"), 0, 200)
        comparison = geo_result.get("location_comparison") or {}
        if comparison.get("distance_km") is not None:
            _kv(pdf, "Distance to claim", f"{comparison['distance_km']} km")
        _kv(pdf, "Verdict", _label(geo_result.get("verdict")))
        pdf.ln(4)

    if heatmap_result:
        _section(pdf, "ERROR LEVEL ANALYSIS (ELA)", PURPLE)
        _kv(pdf, "Method", str(heatmap_result.get("method", "ELA")).upper(), 0, 60)
        try:
            _kv(pdf, "Avg error level", f"{float(heatmap_result.get('ela_mean', 0) or 0):.3f}")
            _kv(pdf, "Max error level", f"{float(heatmap_result.get('ela_max', 0) or 0):.3f}")
        except (TypeError, ValueError):
            pass
        _kv(pdf, "Hotspots detected", str(len(heatmap_result.get("hotspots") or [])))
        _paragraph(pdf, heatmap_result.get("overall_assessment"), 400, "I")
        pdf.ln(4)

    if credibility_result:
        _section(pdf, "AXIS C: SOURCE CREDIBILITY", BLUE)
        _kv(pdf, "Verdict", _label(credibility_result.get("verdict")))
        _kv(pdf, "Score", _pct(credibility_result.get("credibility_score", 0)))
        _kv(
            pdf,
            "Bias",
            f"{credibility_result.get('bias_direction', 'N/A')} "
            f"({credibility_result.get('bias_severity', 'N/A')})",
            0,
            80,
        )
        _paragraph(pdf, credibility_result.get("analysis"), 500)
        risks = credibility_result.get("risk_indicators") or []
        if risks:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(0, 6, "Risk indicators:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", "", 9)
            for risk in risks[:6]:
                pdf.multi_cell(0, 5, pdf_text(f"  - {risk}", 200), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(128, 128, 128)
    pdf.multi_cell(
        0,
        5,
        "DISCLAIMER: This report is produced by automated forensic and machine-learning analysis. "
        "Results are probabilistic, not definitive, and should be used as one input among many in a "
        "verification workflow.",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    return bytes(pdf.output())
