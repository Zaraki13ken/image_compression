"""Модуль квадродерева для сжатия изображений."""

from typing import List, Tuple, Optional, Any
from operator import add
from functools import reduce
import numpy as np

class Rect:
    """Прямоугольная область (для query_range)."""
    def __init__(self, x: int, y: int, w: int, h: int):
        self.x, self.y, self.w, self.h = x, y, w, h

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def intersects(self, other: 'Rect') -> bool:
        return not (other.x > self.x + self.w or
                    other.x + other.w < self.x or
                    other.y > self.y + self.h or
                    other.y + other.h < self.y)


class QuadTree:
    """Узел квадродерева для сжатия изображения."""
    
    def __init__(self):
        self.level = 0
        self.mean = (0, 0, 0)        # Средний цвет блока
        self.resolution = (0, 0)     # Размер блока (h, w)
        self.final = True            # Является ли листом
        self.north_west = None
        self.north_east = None
        self.south_west = None
        self.south_east = None

    @staticmethod
    def _split4(image: np.ndarray) -> List[np.ndarray]:
        """Делит изображение (2D или 3D массив) на 4 части (NW, NE, SW, SE)."""
        half = np.array_split(image, 2)
        res = map(lambda x: np.array_split(x, 2, axis=1), half)
        return list(reduce(add, res))

    @staticmethod
    def _concatenate4(nw, ne, sw, se) -> np.ndarray:
        """Склеивает 4 части в одно изображение."""
        top = np.concatenate((nw, ne), axis=1)
        bottom = np.concatenate((sw, se), axis=1)
        return np.concatenate((top, bottom), axis=0)

    def insert(self, img: np.ndarray, level: int = 0, threshold: float = 0.0) -> 'QuadTree':
        """Вставляет блок изображения в дерево."""
        self.level = level
        self.mean = tuple(np.mean(img, axis=(0, 1)).astype(int))
        self.resolution = (img.shape[0], img.shape[1])
        self.final = True

        # Проверка на остановку:
        # 1. Блок слишком маленький (нельзя делить дальше)
        # 2. Или дисперсия цвета меньше порога (однородный блок)
        if img.shape[0] <= 1 or img.shape[1] <= 1:
            return self
        
        if threshold > 0:
            # Порог по дисперсии (для сжатия реальных фото)
            if max(np.var(img[:, :, c]) for c in range(3)) <= threshold:
                return self
        else:
            # Строгая проверка как в статье (все пиксели равны)
            first = img[0][0]
            if np.all(img == first):
                return self

        # Иначе — делим на 4 части и рекурсивно строим поддеревья
        split_img = self._split4(img)
        self.final = False
        self.north_west = QuadTree().insert(split_img[0], level + 1, threshold)
        self.north_east = QuadTree().insert(split_img[1], level + 1, threshold)
        self.south_west = QuadTree().insert(split_img[2], level + 1, threshold)
        self.south_east = QuadTree().insert(split_img[3], level + 1, threshold)

        return self

    def delete(self, x: int, y: int, offset_x: int = 0, offset_y: int = 0) -> bool:
        """Удаляет область (делает узел листом), используя глобальные координаты."""
        h, w = self.resolution
        if not (offset_x <= x < offset_x + w and offset_y <= y < offset_y + h):
            return False

        if self.final:
            return False

        # Определяем, в какой квадрант попадает точка
        half_h, half_w = h // 2, w // 2
        
        # Локальные координаты внутри блока
        local_x = x - offset_x
        local_y = y - offset_y

        if local_x < half_w and local_y < half_h:
            result = self.north_west.delete(x, y, offset_x, offset_y)
        elif local_x >= half_w and local_y < half_h:
            result = self.north_east.delete(x, y, offset_x + half_w, offset_y)
        elif local_x < half_w and local_y >= half_h:
            result = self.south_west.delete(x, y, offset_x, offset_y + half_h)
        else:
            result = self.south_east.delete(x, y, offset_x + half_w, offset_y + half_h)

        if result:
            self._try_merge()
        return result

    def _try_merge(self) -> None:
        """Пытается схлопнуть узел, если все дети — листья с одинаковым цветом."""
        if self.final:
            return
        children = [self.north_west, self.north_east, self.south_west, self.south_east]
        if all(c is not None and c.final for c in children):
            # Проверяем, что цвета всех детей совпадают (с допуском)
            colors = [c.mean for c in children]
            if all(self._color_close(c, colors[0]) for c in colors[1:]):
                self.final = True
                self.north_west = self.north_east = None
                self.south_west = self.south_east = None

    @staticmethod
    def _color_close(c1, c2, tolerance: int = 10) -> bool:
        """Проверяет, близки ли два цвета (с допуском)."""
        return all(abs(a - b) <= tolerance for a, b in zip(c1, c2))

    def query_range(self, area: Rect, offset_x: int = 0, offset_y: int = 0,
                    found: Optional[List[Tuple[int, int, Tuple[int, int, int]]]] = None
                    ) -> List[Tuple[int, int, Tuple[int, int, int]]]:
        """Возвращает все листья дерева, попавшие в заданную область."""
        if found is None:
            found = []

        h, w = self.resolution
        my_rect = Rect(offset_x, offset_y, w, h)
        if not my_rect.intersects(area):
            return found

        if self.final:
            # Если лист — проверяем его центр
            cx, cy = offset_x + w // 2, offset_y + h // 2
            if area.contains(cx, cy):
                found.append((cx, cy, self.mean))
            return found

        # Рекурсивный обход
        half_h, half_w = h // 2, w // 2
        if self.north_west:
            self.north_west.query_range(area, offset_x, offset_y, found)
        if self.north_east:
            self.north_east.query_range(area, offset_x + half_w, offset_y, found)
        if self.south_west:
            self.south_west.query_range(area, offset_x, offset_y + half_h, found)
        if self.south_east:
            self.south_east.query_range(area, offset_x + half_w, offset_y + half_h, found)

        return found

    def get_image(self, level: int) -> np.ndarray:
        """Возвращает изображение, восстановленное до указанного уровня."""
        if self.final or self.level == level:
            # Заливаем блок сплошным средним цветом
            return np.tile(self.mean, (self.resolution[0], self.resolution[1], 1))
        
        return self._concatenate4(
            self.north_west.get_image(level),
            self.north_east.get_image(level),
            self.south_west.get_image(level),
            self.south_east.get_image(level)
        )