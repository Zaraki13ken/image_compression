"""Тесты для модуля quadtree."""

import unittest
import numpy as np
from quadtree import QuadTree, Rect


class TestQuadTree(unittest.TestCase):
    """Тест-кейс для QuadTree."""

    def _make_image(self, h: int, w: int, color=(128, 128, 128)) -> np.ndarray:
        """Создаёт однотонное изображение заданного размера."""
        return np.full((h, w, 3), color, dtype=np.uint8)

    def test_insert_uniform_image(self):
        """Однотонное изображение должно дать корень-лист."""
        img = self._make_image(8, 8)
        tree = QuadTree().insert(img, threshold=100.0)
        self.assertTrue(tree.final)
        self.assertEqual(tree.resolution, (8, 8))
        self.assertEqual(tree.mean, (128, 128, 128))

    def test_insert_gradient_image(self):
        """Градиент должен вызвать деление."""
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        img[:, :4] = 0
        img[:, 4:] = 255
        tree = QuadTree().insert(img, threshold=100.0)
        self.assertFalse(tree.final)
        self.assertIsNotNone(tree.north_west)
        self.assertIsNotNone(tree.north_east)

    def test_delete_leaf(self):
        """Удаление листа не должно менять структуру."""
        img = self._make_image(8, 8)
        tree = QuadTree().insert(img, threshold=100.0)
        result = tree.delete(4, 4)
        self.assertFalse(result)  # уже лист
        self.assertTrue(tree.final)

    def test_delete_internal(self):
        """Удаление в разделённом дереве: точка в листе — удалять нечего."""
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        img[:, :4] = 0
        img[:, 4:] = 255
        tree = QuadTree().insert(img, threshold=100.0)
        self.assertFalse(tree.final)
        # Точка (2, 2) попадает в NW, который уже лист
        result = tree.delete(2, 2)
        self.assertFalse(result)  # нечего удалять
        # А вот если бы NW был разделён, удаление сработало бы

    def test_query_range(self):
        """Поиск в диапазоне должен возвращать листья внутри области."""
        img = self._make_image(8, 8, color=(50, 100, 150))
        tree = QuadTree().insert(img, threshold=100.0)
        area = Rect(0, 0, 8, 8)
        found = tree.query_range(area)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][2], (50, 100, 150))

    def test_query_range_partial(self):
        """Поиск в части области (центр листа внутри)."""
        img = self._make_image(8, 8, color=(50, 100, 150))
        tree = QuadTree().insert(img, threshold=100.0)
        # Область 0..5 содержит центр (4, 4)
        area = Rect(0, 0, 5, 5)
        found = tree.query_range(area)
        self.assertEqual(len(found), 1)

    def test_query_range_empty(self):
        """Поиск вне изображения должен вернуть пустой список."""
        img = self._make_image(8, 8)
        tree = QuadTree().insert(img, threshold=100.0)
        area = Rect(100, 100, 10, 10)
        found = tree.query_range(area)
        self.assertEqual(len(found), 0)

    def test_get_image(self):
        """Восстановление изображения должно вернуть массив правильного размера."""
        img = self._make_image(8, 8, color=(10, 20, 30))
        tree = QuadTree().insert(img, threshold=100.0)
        reconstructed = tree.get_image(level=999)
        self.assertEqual(reconstructed.shape, (8, 8, 3))
        # Цвет должен совпадать
        self.assertTrue(np.all(reconstructed[:, :, 0] == 10))

    def test_odd_size_image(self):
        """Изображение с нечётными размерами должно корректно обрабатываться."""
        img = np.random.randint(0, 255, (7, 9, 3), dtype=np.uint8)
        tree = QuadTree().insert(img, threshold=500.0)
        reconstructed = tree.get_image(level=999)
        # Размер должен совпадать с исходным (без padding)
        self.assertEqual(reconstructed.shape[:2], (7, 9))


if __name__ == "__main__":
    unittest.main()