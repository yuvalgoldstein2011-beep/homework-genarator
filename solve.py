import json
import os
import re
from bidi.algorithm import get_display
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

INPUT_IMAGE = os.environ.get("INPUT_IMAGE", "homework.jpg")
FONT_PATH = os.environ.get("FONT_PATH", "PlaypenSansHebrew-Regular.ttf")
OUTPUT_IMAGE = "solved.png"

PROMPT = """
אתה מורה פרטי למתמטיקה בעברית. נתח את התמונה ופתור את כל השאלות שמופיעות בה בצורה מדויקת וברורה.

החזר אך ורק JSON תקני במבנה הבא (בלי טקסט נוסף לפני או אחרי):
{
  "questions": [
    {
      "title": "שאלה 1",
      "type": "algebra",
      "steps": [
        {"math": "2(x + 3) = 14", "note": "נפתח סוגריים"},
        {"math": "2x + 6 = 14", "note": "נעביר אגפים"},
        {"math": "2x = 8", "note": "נחלק ב-2"},
        {"math": "x = 4", "note": "תשובה סופית"}
      ]
    },
    {
      "title": "שאלה 2",
      "type": "geometry",
      "given": "נתון במשולש ABC כי AB = AC",
      "goal": "צריך להוכיח: זווית B שווה לזווית C",
      "table": [
        {"claim": "AB = AC", "reason": "נתון"},
        {"claim": "∢B = ∢C", "reason": "במשולש שווה שוקיים זוויות הבסיס שוות"}
      ]
    }
  ]
}

חוקים חשובים:
1. אם השאלה באלגברה (משוואות, ביטויים, אי-שוויונות, פירוק לגורמים או בעיות מילוליות):
   - הגדר "type": "algebra".
   - אל תשתמש בטבלה. פרק את הפתרון לשלבים קצרים וברורים בתוך "steps", שלב אחד מתחת לשני.
   - בשדה "math" כתוב רק את השלב המתמטי (משוואה/ביטוי), ובשדה "note" הסבר קצר בעברית לפעולה (או השאר "note" ריק אם לא נדרש).
   - בשלב האחרון כתוב את התשובה הסופית.
2. אם השאלה בגאומטריה:
   - הגדר "type": "geometry".
   - מלא "given" (נתון), "goal" (צריך למצוא / להוכיח), ו-"table" עם שורות של "claim" (טענה) ו-"reason" (נימוק).
3. אל תשתמש ב-LaTeX (בלי $, בלי \\frac). השתמש בסימנים רגילים וברורים כמו /, *, ^, √, =, ≤, ≥, ≠, ∢.
4. אם יש כמה שאלות בדף (כולל שילוב של אלגברה וגאומטריה), החזר אובייקט נפרד לכל שאלה ברשימת "questions".
"""


def has_hebrew(text: str) -> bool:
    return any("\u0590" <= ch <= "\u05FF" for ch in text)


def format_bidi(text: str) -> str:
    if not text:
        return ""
    return get_display(text) if has_hebrew(text) else text


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    if not text:
        return []
    lines = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            test = f"{current} {word}"
            if draw.textlength(format_bidi(test), font=font) <= max_width:
                current = test
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def load_font(size: int) -> ImageFont.FreeTypeFont:
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


def solve_with_gemini(image_path: str) -> dict:
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
    img = Image.open(image_path)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[PROMPT, img],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    raw = response.text.strip()
    raw
