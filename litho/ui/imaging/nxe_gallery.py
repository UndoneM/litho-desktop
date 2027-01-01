"""3400B 参考照明选择。缩略图独立采样，不改变仿真点数。"""
from functools import lru_cache

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QVBoxLayout)

import litho.ui.imaging.pupil_view as pupil_view
import litho.imaging.source as source


DISCLAIMER = "参考公开图形近似，非实机标定。"


@lru_cache(maxsize=22)
def _thumbnail(mode):
    points = pupil_view.directions(source.samples(dict(source=mode, source_count=1024)))
    image = pupil_view.pupil(points, points[:, 2].max())
    return image.scaled(192, 192, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class _Tiles(QListWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.currentItem() is not None:
            self.scrollToItem(self.currentItem())


class Gallery(QDialog):
    def __init__(self, parent, current):
        super().__init__(parent)
        self.setWindowTitle("3400B · 参考照明图谱")
        # 主菜单可能由窄侧栏触发，按所在屏幕限制初始尺寸。
        screen = parent.screen() if parent is not None else self.screen()
        available = screen.availableGeometry().size()
        self.resize(min(900, available.width() - 32), min(680, available.height() - 64))
        layout = QVBoxLayout(self)
        heading = QLabel("3400B   /   参考照明")
        heading.setStyleSheet("font-size:18px; font-weight:600; color:#007e77")
        layout.addWidget(heading)
        hint = QLabel(DISCLAIMER + "缩略图按 1024 个目标点绘制，点击后按编辑器点数预览。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.tiles = tiles = _Tiles()
        tiles.setViewMode(QListWidget.IconMode)
        tiles.setMovement(QListWidget.Static)
        tiles.setResizeMode(QListWidget.Adjust)
        tiles.setIconSize(QSize(96, 96))
        tiles.setSpacing(4)
        tiles.setUniformItemSizes(True)
        tiles.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tiles.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        tiles.setStyleSheet("""
            QListWidget {background:#edf2f6; border:0}
            QListWidget::item {background:white; border:1px solid #c3d2de; border-radius:6px}
            QListWidget::item:hover {border-color:#28a397; background:#e3f6f3}
            QListWidget::item:selected {border:2px solid #007e77; color:#005b57; background:#cff2eb}
        """)
        layout.addWidget(tiles, 1)
        metrics = tiles.fontMetrics()
        width = max(116, max(map(metrics.horizontalAdvance, source.NXE_MODES.values())) + 12)
        # 宽屏默认六列，较小窗口由图标视图自动折行。
        width = max(width, (self.width() - 48) // 6 - tiles.spacing())
        for key, title in sorted(source.NXE_MODES.items()):
            icon = QIcon(QPixmap.fromImage(_thumbnail(key)))
            item = QListWidgetItem(icon, title, tiles)
            item.setData(Qt.UserRole, key)
            item.setToolTip(title)
            item.setSizeHint(QSize(width, 108 + metrics.height()))
            if key == current:
                tiles.setCurrentItem(item)
        if tiles.currentRow() < 0:
            tiles.setCurrentRow(0)
        tiles.itemClicked.connect(self.accept)
        tiles.itemActivated.connect(self.accept)
        buttons = QDialogButtonBox()
        buttons.addButton("选择", QDialogButtonBox.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_mode(self):
        return self.tiles.currentItem().data(Qt.UserRole)
