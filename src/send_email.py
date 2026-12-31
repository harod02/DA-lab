"""Gmail SMTP Report Mailer for DA-lab Automated Monthly Analysis & Quarter-End Reviews.

Reads credentials strictly from environment variables (GitHub Actions Secrets):
  - GMAIL_ADDRESS       : Sender Gmail address (also default recipient)
  - GMAIL_APP_PASSWORD  : 16-char Google App Password (requires 2-Step Verification)
  - RECIPIENT_EMAIL     : Optional override recipient (defaults to GMAIL_ADDRESS)

Features:
  - Converts Markdown report (headings, tables, lists, blockquotes, inline bold/code) to clean HTML
  - Embeds the latest simulation chart PNG inline + attaches original Markdown report
  - Gracefully skips (exit 0) if SMTP secrets are not yet configured, so CI never breaks
"""

from __future__ import annotations

import argparse
import html
import os
import re
import smtplib
import ssl
from email.mime.application import MIMEApplication
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent


def _format_inline(text: str) -> str:
    """Format inline Markdown (**bold**, `code`, *italic*, links) safely into HTML."""
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code style='background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:90%;'>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"<a href='\2' style='color:#1d4ed8;'>\1</a>", escaped)
    return escaped


def markdown_to_html(md_text: str) -> str:
    """Lightweight stdlib Markdown-to-HTML converter tailored for DA-lab tables & reports."""
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    in_ul = False

    def close_ul() -> None:
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            close_ul()
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***"):
            close_ul()
            out.append("<hr style='border:none;border-top:1px solid #e5e7eb;margin:18px 0;'/>")
            i += 1
            continue

        # Headings
        m_head = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if m_head:
            close_ul()
            lvl = len(m_head.group(1))
            sizes = {1: "20px", 2: "16px", 3: "14px"}
            border = "border-bottom:2px solid #1f77b4;padding-bottom:6px;" if lvl == 1 else ""
            out.append(
                f"<h{lvl} style='color:#111827;font-size:{sizes[lvl]};margin:18px 0 8px;{border}'>"
                f"{_format_inline(m_head.group(2))}</h{lvl}>"
            )
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            close_ul()
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(_format_inline(lines[i].strip().lstrip(">").strip()))
                i += 1
            out.append(
                "<div style='background:#f8fafc;border-left:4px solid #1f77b4;padding:10px 14px;"
                "margin:10px 0;font-size:13px;color:#374151;'>" + "<br/>".join(q_lines) + "</div>"
            )
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_ul()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # skip header + separator
            body_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cols = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                body_rows.append(cols)
                i += 1

            tbl = [
                "<table style='border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0 16px;'>",
                "<thead><tr style='background:#1e3a5f;color:#ffffff;'>",
            ]
            for h in headers:
                tbl.append(f"<th style='padding:7px 8px;border:1px solid #d1d5db;text-align:center;'>{_format_inline(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for idx, r in enumerate(body_rows):
                bg = "#ffffff" if idx % 2 == 0 else "#f9fafb"
                tbl.append(f"<tr style='background:{bg};'>")
                for c_idx, cell in enumerate(r):
                    align = "left" if c_idx == 0 else "center"
                    tbl.append(f"<td style='padding:6px 8px;border:1px solid #e5e7eb;text-align:{align};'>{_format_inline(cell)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        # Bullet list
        if stripped.startswith("- ") or stripped.startswith("* "):
            if not in_ul:
                out.append("<ul style='margin:6px 0 12px;padding-left:20px;line-height:1.6;'>")
                in_ul = True
            out.append(f"<li style='margin:3px 0;'>{_format_inline(stripped[2:].strip())}</li>")
            i += 1
            continue

        # Plain paragraph
        close_ul()
        out.append(f"<p style='margin:8px 0;line-height:1.6;'>{_format_inline(stripped)}</p>")
        i += 1

    close_ul()
    return "\n".join(out)


def build_email_message(
    sender: str,
    recipient: str,
    subject: str,
    report_path: Path,
    chart_path: Optional[Path] = None,
    repo_url: str = "https://github.com/harod02/DA-lab",
) -> tuple[MIMEMultipart, str]:
    """Build multipart MIME email with plain-text fallback, styled HTML body, inline chart, and MD attachment."""
    md_text = report_path.read_text(encoding="utf-8")
    body_html = markdown_to_html(md_text)

    chart_block = ""
    has_chart = chart_path is not None and chart_path.exists()
    if has_chart:
        chart_block = (
            "<h2 style='color:#111827;font-size:16px;margin:20px 0 8px;'>시각화 차트 (가상 투자 성과 추이)</h2>"
            "<div style='text-align:center;margin:10px 0;'>"
            "<img src='cid:sim_chart' alt='DA-lab Simulation Chart' style='max-width:100%;height:auto;border:1px solid #e5e7eb;border-radius:6px;'/>"
            "</div>"
        )

    full_html = f"""<!DOCTYPE html>
<html lang="ko">
<head><meta charset="utf-8"/></head>
<body style="font-family:-apple-system,BlinkMacSystemFont,'Noto Sans KR','Malgun Gothic',sans-serif;color:#1f2937;background:#f3f4f6;margin:0;padding:16px;">
  <div style="max-width:860px;margin:0 auto;background:#ffffff;border-radius:8px;padding:24px 28px;border:1px solid #e5e7eb;">
    {body_html}
    {chart_block}
    <hr style="border:none;border-top:1px solid #e5e7eb;margin:24px 0 12px;"/>
    <p style="font-size:12px;color:#6b7280;margin:0;">
      본 메일은 <strong>DA-lab GitHub Actions</strong> 자동 분석 파이프라인에서 발송되었습니다.<br/>
      원본 저장소 및 전체 데이터 확인: <a href="{repo_url}" style="color:#1d4ed8;">{repo_url}</a>
    </p>
  </div>
</body>
</html>"""

    msg = MIMEMultipart("mixed")
    msg["From"] = f"DA-lab 연금 리서치 <{sender}>"
    msg["To"] = recipient
    msg["Subject"] = subject

    related = MIMEMultipart("related")
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(md_text, "plain", "utf-8"))
    alt.attach(MIMEText(full_html, "html", "utf-8"))
    related.attach(alt)

    if has_chart and chart_path is not None:
        img = MIMEImage(chart_path.read_bytes(), name=chart_path.name)
        img.add_header("Content-ID", "<sim_chart>")
        img.add_header("Content-Disposition", "inline", filename=chart_path.name)
        related.attach(img)

    msg.attach(related)

    # Attach raw markdown report
    md_attach = MIMEApplication(md_text.encode("utf-8"), Name=report_path.name)
    md_attach["Content-Disposition"] = f'attachment; filename="{report_path.name}"'
    msg.attach(md_attach)

    return msg, full_html


def send_gmail_report(
    report_path: Path,
    subject: str,
    chart_path: Optional[Path] = None,
    dry_run: bool = False,
    out_html: Optional[Path] = None,
) -> bool:
    """Send report via Gmail SMTP SSL (smtp.gmail.com:465). Returns True if sent (or dry-run ok)."""
    if not report_path.exists():
        print(f"[send_email] Report file not found: {report_path}. Skipping.")
        return False

    sender = os.environ.get("GMAIL_ADDRESS", "").strip()
    app_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("RECIPIENT_EMAIL", "").strip() or sender

    if dry_run:
        _, rendered_html = build_email_message(
            sender=sender or "preview@gmail.com",
            recipient=recipient or "preview@gmail.com",
            subject=subject,
            report_path=report_path,
            chart_path=chart_path,
        )
        if out_html:
            out_html.parent.mkdir(parents=True, exist_ok=True)
            out_html.write_text(rendered_html, encoding="utf-8")
            print(f"[send_email] Dry-run HTML written to: {out_html} ({len(rendered_html):,} chars)")
        else:
            print(f"[send_email] Dry-run HTML rendered successfully ({len(rendered_html):,} chars)")
        return True

    if not sender or not app_password:
        print(
            "[send_email] GMAIL_ADDRESS or GMAIL_APP_PASSWORD secret is not configured. "
            "Skipping email delivery (register secrets in GitHub Settings -> Secrets -> Actions)."
        )
        return False

    msg, _ = build_email_message(
        sender=sender,
        recipient=recipient,
        subject=subject,
        report_path=report_path,
        chart_path=chart_path,
    )

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context, timeout=30) as server:
        server.login(sender, app_password)
        server.send_message(msg)

    print(f"[send_email] Successfully sent report '{report_path.name}' to {recipient}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Send DA-lab Markdown analysis report via Gmail SMTP")
    parser.add_argument("--report", required=True, help="Path to Markdown report file")
    parser.add_argument("--subject", required=True, help="Email subject line")
    parser.add_argument("--chart", default=None, help="Optional chart PNG path to embed inline")
    parser.add_argument("--dry-run", action="store_true", help="Render HTML without connecting to SMTP")
    parser.add_argument("--out-html", default=None, help="Optional path to save dry-run HTML preview")
    args = parser.parse_args()

    send_gmail_report(
        report_path=Path(args.report),
        subject=args.subject,
        chart_path=Path(args.chart) if args.chart else None,
        dry_run=args.dry_run,
        out_html=Path(args.out_html) if args.out_html else None,
    )


if __name__ == "__main__":
    main()
