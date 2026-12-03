import json
import os
import random
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont


def solve_worksheet(image_path: str) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    img = Image.open(image_path)

    prompt = """
    Analyze this image of a homework sheet.
    1. Extract each question and solve it clearly and concisely so it fits on a worksheet.
    2. Detect the dominant existing ink or pencil color ("blue", "black", or "pencil").
    3. Estimate normalized bounding boxes [ymin, xmin, ymax, xmax] (integers from 0 to 1000)
       for the empty space where each answer should be written.

    Return ONLY valid JSON matching this structure:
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
            bbox = draw.textbbox((0, 0), candidate, font=font)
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
            jitter_x = rng.randint(-2, 2)
            jitter_y = rng.randint(-2, 2)
            draw.text(
                (x0 + jitter_x, cursor_y + jitter_y),
                line,
                font=font,
                fill=fill_color,
            )
            cursor_y += line_height

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    combined.save(output_path)


def main() -> None:
    input_image = os.environ.get("INPUT_IMAGE", "homework.jpg")
    font_path = os.environ.get("FONT_PATH", "PatrickHand-Regular.ttf")
    output_image = os.environ.get("OUTPUT_IMAGE", "solved.png")

    if not os.path.exists(input_image):
        raise FileNotFoundError(f"Input image not found: {input_image}")

    result = solve_worksheet(input_image)
    render_answers_on_image(input_image, result, font_path, output_image)
    print(f"Generated {output_image} with {len(result.get('answers', []))} answers.")


if __name__ == "__main__":
    main()
