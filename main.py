"""CLI утилита для сжатия изображений с помощью квадродерева."""

import argparse
import sys
from PIL import Image
from image_compressor import build_from_image, render_compressed, render_with_grid


def main():
    parser = argparse.ArgumentParser(description="Сжатие изображений с помощью квадродерева.")
    parser.add_argument("--input", required=True, help="Путь к исходному изображению")
    parser.add_argument("--output", default="compressed.jpg", help="Путь для сжатого изображения (без сетки)")
    parser.add_argument("--output-grid", default="compressed_grid.jpg", help="Путь для изображения с сеткой")
    parser.add_argument("--compression", type=float, default=100.0,
                        help="Порог сжатия (дисперсия). Для WEBP попробуйте 500-2000.")
    parser.add_argument("--max-depth", type=int, default=8,
                        help="Максимальная глубина дерева (по умолчанию 8). Меньше = сильнее сжатие.")

    args = parser.parse_args()

    try:
        img = Image.open(args.input)
        img_size = img.size
    except Exception as e:
        print(f"Ошибка загрузки: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Построение дерева (порог={args.compression}, макс. глубина={args.max_depth})...")
    root = build_from_image(img, threshold=args.compression, max_depth=args.max_depth)

    print("Сохранение результата без сетки...")
    img_compressed = render_compressed(root, original_size=img_size)
    img_compressed.save(args.output, quality=95)
    print(f"Сохранено: {args.output}")

    print("Сохранение результата с сеткой...")
    img_grid = render_with_grid(img_size, root)
    img_grid.save(args.output_grid, quality=95)
    print(f"Сохранено: {args.output_grid}")

if __name__ == "__main__":
    main()