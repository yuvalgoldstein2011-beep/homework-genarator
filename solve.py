from bidi.algorithm import get_display
from google import genai
from google.genai import types
import json
import os
from PIL import Image, ImageDraw, ImageFont
import random


def solve_worksheet(image_path: str) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    img = Image.open(image_path)

    prompt = """
    אתה עוזר שיעורי בית במתמטיקה (אלגברה וגאומטריה) בעברית.
    נתח את התמונה של דף השיעורים:
    1. חלץ כל שאלה ופתור אותה במדויק בעברית.
    2. אם השאלה באלגברה: כתוב פתרון מתמטי תמציתי וברור (שלבים/תוצאה בלבד, ללא מלל או אותיות מיותרות). החזר את הפתרון בשדה "answer" כרשימת שורות קצרות.
    3. אם השאלה בגאומטריה: בנה הוכחה מסודרת במבנה של טבלה בעברית עם שתי עמודות: "טענה" ו-"נימוק" (כל שורת הוכחה מכילה טענה מתמטית ואת משפט הגאומטריה / הנימוק המלא בעברית).
    4. זהה את צבע הכתיבה הדומיננטי ("blue", "black", או "pencil").
    5. הערך קופסאות תוחמות מנורמלות [ymin, xmin, ymax, xmax] (מספרים שלמים בין 0 ל-1000) עבור המקום הפנוי שבו יש לכתוב כל תשובה.

    החזר JSON תקני בלבד במבנה הבא:
    {
      "ink_color": "blue",
      "answers": [
        {
          "question_number": "1",
          "type": "algebra",
          "answer": ["..."],
          "proof_rows": [],
          "box": [ymin, xmin, ymax, xmax]
        },
        {
          "question_number": "2",
          "type": "geometry",
          "answer": [],
          "proof_rows": [
            {"claim": "...", "reason": "..."}
          ],
          "box": [ymin, xmin, ymax, xmax]
        }
      ]
    }
    """

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=[img, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        ),
    )
    return json.loads(response.text)


def load_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
    if os.path.exists(font_path):
        return ImageFont.truetype(font_path, font_size)
    return ImageFont.load_default()


def format_rtl_line(line: str) -> str:
    return get_display(line)


def wrap_rtl_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    words = str(text).split()
    if not words:
        return []

    lines, current_line = [], ""
    for word in words:
        candidate = f"{current_line} {word}".strip()
        bbox = draw.textbbox((0, 0), format_rtl_line(candidate), font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current_line = candidate
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    return lines


def draw_rtl_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    x_left: int,
    x_right: int,
    y_start: int,
    font: ImageFont.FreeTypeFont,
    fill_color: tuple[int, int, int, int],
    line_height: int,
    rng: random.Random,
) -> int:
    cursor_y = y_start
    for line in lines:
        visual_line = format_rtl_line(line)
        bbox = draw.textbbox((0, 0), visual_line, font=font)
        line_w = bbox[2] - bbox[0]

        aligned_x = max(x_left, x_right - line_w)
        jitter_x = rng.randint(-2, 2)
        jitter_y = rng.randint(-2, 2)

        draw.text(
            (aligned_x + jitter_x, cursor_y + jitter_y),
            visual_line,
            font=font,
            fill=fill_color,
        )
        cursor_y += line_height
    return cursor_y


def render_answers_on_image(
    image_path: str,
    data: dict,
    font_path: str,
    output_path: str,
) -> None:
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    ink_map = {
        "blue": (25, 55, 140, 225),
        "black": (30, 30, 35, 225),
        "pencil": (95, 95, 100, 190),
    }
    ink_key = str(data.get("ink_color", "blue")).lower()
    fill_color = ink_map.get(ink_key, ink_map["blue"])
    line_color = (fill_color[0], fill_color[1], fill_color[2], 120)

    width, height = img.size
    font_size = max(18, int(height * 0.022))
    font = load_font(font_path, font_size)
    line_height = int(font_size * 1.35)
    rng = random.Random(42)

    for item in data.get("answers", []):
        box = item.get("box", [100, 100, 200, 900])
        if not isinstance(box, list) or len(box) != 4:
            continue

        ymin, xmin, ymax, xmax = box
        x0 = max(0, min(width - 1, int((xmin / 1000) * width)))
        y0 = max(0, min(height - 1, int((ymin / 1000) * height)))
        x1 = max(x0 + 120, min(width, int((xmax / 1000) * width)))

        q_type = str(item.get("type", "algebra")).lower()
        proof_rows = item.get("proof_rows") or []

        if q_type == "geometry" and isinstance(proof_rows, list) and proof_rows:
            # In RTL, right column is טענה (Claim) and left column is נימוק (Reason)
            col_gap = max(16, int(font_size * 0.8))
            half_w = max(60, ((x1 - x0) - col_gap) // 2)

            claim_left = x0 + half_w + col_gap
            claim_right = x1
            reason_left = x0
            reason_right = x0 + half_w

            # Column headers
            header_y = draw_rtl_lines(
                draw,
                ["טענה"],
                claim_left,
                claim_right,
                y0,
                font,
                fill_color,
                line_height,
                rng,
            )
            draw_rtl_lines(
                draw,
                ["נימוק"],
                reason_left,
                reason_right,
                y0,
                font,
                fill_color,
                line_height,
                rng,
            )

            divider_x = x0 + half_w + (col_gap // 2)
            current_y = header_y + 4
            draw.line(
                [(x0, current_y), (x1, current_y)], fill=line_color, width=2
            )
            current_y += 6

            for idx, row in enumerate(proof_rows, start=1):
                claim_text = f"{idx}. {row.get('claim', '')}".strip()
                reason_text = str(row.get("reason", "")).strip()

                claim_lines = wrap_rtl_text(draw, claim_text, font, half_w)
                reason_lines = wrap_rtl_text(draw, reason_text, font, half_w)

                next_claim_y = draw_rtl_lines(
                    draw,
                    claim_lines,
                    claim_left,
                    claim_right,
                    current_y,
                    font,
                    fill_color,
                    line_height,
                    rng,
                )
                next_reason_y = draw_rtl_lines(
                    draw,
                    reason_lines,
                    reason_left,
                    reason_right,
                    current_y,
                    font,
                    fill_color,
                    line_height,
                    rng,
                )
                current_y = max(next_claim_y, next_reason_y) + 6

            draw.line(
                [(divider_x, y0), (divider_x, max(current_y, y0 + line_height))],
                fill=line_color,
                width=2,
            )
        else:
            raw_answer = item.get("answer", [])
            if isinstance(raw_answer, list):
                lines = []
                for entry in raw_answer:
                    lines.extend(wrap_rtl_text(draw, str(entry), font, x1 - x0))
            else:
                lines = wrap_rtl_text(draw, str(raw_answer), font, x1 - x0)

            draw_rtl_lines(
                draw,
                lines,
                x0,
                x1,
                y0,
                font,
                fill_color,
                line_height,
                rng,
            )

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    combined.save(output_path)


def main() -> None:
    input_image = os.environ.get("INPUT_IMAGE", "homework.jpg")
    font_path = os.environ.get("FONT_PATH", "DavidLibre-Regular.ttf")
    output_image = os.environ.get("OUTPUT_IMAGE", "solved.png")

    if not os.path.exists(input_image):
        raise FileNotFoundError(f"Input image not found: {input_image}")

    result = solve_worksheet(input_image)
    render_answers_on_image(input_image, result, font_path, output_image)
    print(f"Generated {output_image} with {len(result.get('answers', []))} answers.")


if __name__ == "__main__":
    main()
