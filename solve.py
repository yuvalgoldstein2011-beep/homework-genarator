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
    2. אם השאלה באלגברה: כתוב פתרון מתמטי תמציתי וברור (שלבים/תוצאה בלבד, ללא מלל או אותיות מיותרות).
    3. אם השאלה בגאומטריה: כתוב את הפתרון ואת כל משפטי הגאומטריה / נימוקי ההוכחה המלאים בעברית תקנית (למשל: זוויות קודקודיות שוות, זוויות מתחלפות/מתאימות בין ישרים מקבילים שוות, משפט פיתגורס וכו').
    4. זהה את צבע הכתיבה הדומיננטי ("blue", "black", או "pencil").
    5. הערך קופסאות תוחמות מנורמלות [ymin, xmin, ymax, xmax] (מספרים שלמים בין 0 ל-1000) עבור המקום הפנוי שבו יש לכתוב כל תשובה.

    החזר JSON תקני בלבד במבנה הבא:
    {
      "ink_color": "blue",
      "answers": [
        {
          "question_number": "1",
          "answer": "...",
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
    # Converts logical Hebrew/mixed text to visual display order for Pillow
    return get_display(line)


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

    width, height = img.size
    font_size = max(18, int(height * 0.022))
    font = load_font(font_path, font_size)

    rng = random.Random(42)

    for item in data.get("answers", []):
        box = item.get("box", [100, 100, 200, 900])
        if not isinstance(box, list) or len(box) != 4:
            continue

        ymin, xmin, ymax, xmax = box
        x0 = max(0, min(width - 1, int((xmin / 1000) * width)))
        y0 = max(0, min(height - 1, int((ymin / 1000) * height)))
        x1 = max(x0 + 80, min(width, int((xmax / 1000) * width)))
        max_line_width = max(80, x1 - x0)

        words = str(item.get("answer", "")).split()
        lines, current_line = [], ""
        for word in words:
            candidate = f"{current_line} {word}".strip()
            visual_candidate = format_rtl_line(candidate)
            bbox = draw.textbbox((0, 0), visual_candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_line_width:
                current_line = candidate
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)

        cursor_y = y0
        line_height = int(font_size * 1.35)
        for line in lines:
            visual_line = format_rtl_line(line)
            bbox = draw.textbbox((0, 0), visual_line, font=font)
            line_w = bbox[2] - bbox[0]

            # Align Hebrew lines toward the right edge of the answer box
            aligned_x = max(x0, x1 - line_w)
            jitter_x = rng.randint(-2, 2)
            jitter_y = rng.randint(-2, 2)

            draw.text(
                (aligned_x + jitter_x, cursor_y + jitter_y),
                visual_line,
                font=font,
                fill=fill_color,
            )
            cursor_y += line_height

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
