"""Модуль сжатия изображений с использованием квадродерева и потоков."""

import numpy as np
from PIL import Image, ImageDraw
import concurrent.futures
from quadtree import QuadTree

MAX_PARALLEL_DEPTH = 3

def _channel_variance(img: np.ndarray) -> float:
    """Вычисляет максимальную дисперсию по каналам R, G, B.
    
    :param img: массив (h, w, 3)
    :return: максимальная дисперсия среди каналов
    """
    if img.ndim == 3 and img.shape[2] >= 3:
        # Дисперсия по каждому каналу отдельно
        variances = [np.var(img[:, :, c]) for c in range(3)]
        return max(variances)
    else:
        return float(np.var(img))

def _build_quadtree_recursive(img: np.ndarray, level: int = 0, 
                              threshold: float = 0.0, max_depth: int = 10) -> QuadTree:
    """Рекурсивное построение квадродерева."""
    node = QuadTree()
    node.level = level
    node.mean = tuple(np.mean(img, axis=(0, 1)).astype(int))
    node.resolution = (img.shape[0], img.shape[1])
    node.final = True

    # Проверка на остановку:
    # 1. Достигли максимальной глубины (чтобы не уйти в отдельные пиксели)
    # 2. Блок слишком маленький
    if level >= max_depth or img.shape[0] <= 1 or img.shape[1] <= 1:
        return node

    # 3. Блок уже достаточно однородный
    if threshold > 0:
        if _channel_variance(img) <= threshold:
            return node
    else:
        first = img[0][0]
        if np.all(img == first):
            return node

    # Делим на 4 части
    split_img = QuadTree._split4(img)
    node.final = False

    # Параллелим только на самых верхних уровнях
    if level < MAX_PARALLEL_DEPTH:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(_build_quadtree_recursive, split_img[0], level + 1, threshold, max_depth),
                executor.submit(_build_quadtree_recursive, split_img[1], level + 1, threshold, max_depth),
                executor.submit(_build_quadtree_recursive, split_img[2], level + 1, threshold, max_depth),
                executor.submit(_build_quadtree_recursive, split_img[3], level + 1, threshold, max_depth),
            ]
            node.north_west, node.north_east, node.south_west, node.south_east = \
                [f.result() for f in futures]
    else:
        # На глубоких уровнях рекурсия идет последовательно (это быстрее из-за GIL)
        node.north_west = _build_quadtree_recursive(split_img[0], level + 1, threshold, max_depth)
        node.north_east = _build_quadtree_recursive(split_img[1], level + 1, threshold, max_depth)
        node.south_west = _build_quadtree_recursive(split_img[2], level + 1, threshold, max_depth)
        node.south_east = _build_quadtree_recursive(split_img[3], level + 1, threshold, max_depth)

    return node


def build_from_image(img: Image.Image, threshold: float = 0.0, max_depth: int = 8) -> QuadTree:
    """Строит квадродерево по изображению (с выравниванием размеров)."""
    img_array = np.array(img.convert('RGB'))
    h, w = img_array.shape[:2]
    
    # Дополняем до чётных размеров (или до степени двойки, если нужно)
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        img_array = np.pad(
            img_array,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode='edge'  # дублируем крайние пиксели
        )
    
    return _build_quadtree_recursive(img_array, level=0, threshold=threshold, max_depth=max_depth)


def render_compressed(root: QuadTree, original_size: tuple = None) -> Image.Image:
    """Отрисовывает сжатое изображение (с обрезкой до исходного размера)."""
    compressed = root.get_image(level=999)
    if original_size is not None:
        w, h = original_size
        compressed = compressed[:h, :w]
    return Image.fromarray(compressed.astype(np.uint8))


def render_with_grid(img_size: tuple, root: QuadTree) -> Image.Image:
    """Отрисовывает сжатое изображение с границами дерева (сеткой)."""
    compressed = root.get_image(level=999)
    new_img = Image.fromarray(compressed.astype(np.uint8))
    draw = ImageDraw.Draw(new_img)

    def draw_grid(node: QuadTree, offset_x: int, offset_y: int):
        if not node.final:
            h, w = node.resolution
            mid_x = offset_x + w // 2
            mid_y = offset_y + h // 2
            
            # Рисуем линии разбиения (черные, толщина 1)
            draw.line([(mid_x, offset_y), (mid_x, offset_y + h)], fill=(0, 0, 0), width=1)
            draw.line([(offset_x, mid_y), (offset_x + w, mid_y)], fill=(0, 0, 0), width=1)
            
            half_h, half_w = h // 2, w // 2
            if node.north_west: draw_grid(node.north_west, offset_x, offset_y)
            if node.north_east: draw_grid(node.north_east, offset_x + half_w, offset_y)
            if node.south_west: draw_grid(node.south_west, offset_x, offset_y + half_h)
            if node.south_east: draw_grid(node.south_east, offset_x + half_w, offset_y + half_h)

    draw_grid(root, 0, 0)
    return new_img