#!/usr/bin/env python3
"""
cornn_labeler.py

A simple PySide6 GUI tool for manually labeling a dataset organized as:
    cornn/1/, cornn/2/, ... cornn/N/
Each subfolder contains 1-20 images of the same plant. This tool creates/updates
labels.csv in the working directory with two columns: folder,pred

Features (matching your requirements):
  - Scans `cornn` directory and loads numeric subfolders sorted ascendingly
  - On startup opens the smallest-numbered folder that still needs labeling
    (if none, opens the smallest folder)
  - Top: shows current folder id and navigation buttons (prev, next, jump-to)
  - Left: large view of the currently selected image for the folder and
    buttons to go previous/next image in that folder
  - Right: a vertical strip of thumbnails (up to 10 thumbnails) for that folder
  - Bottom: three label buttons (layer-0, layer-1, layer-2). Clicking a label
    saves it for the folder into labels.csv and automatically advances to next folder

Dependencies:
  pip install PySide6

Run:
  python cornn_labeler.py

"""
import sys
import os
import csv
from pathlib import Path
from typing import List, Dict, Optional

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QSizePolicy,
)
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtCore import Qt, QSize


WORKDIR = Path(os.getcwd())
DATADIR = WORKDIR / "cornn"
CSV_PATH = WORKDIR / "labels.csv"
THUMB_MAX = 10
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def numeric_sort_key(name: str) -> int:
    try:
        return int(name)
    except Exception:
        return float('inf')


def scan_folders(datadir: Path) -> List[Path]:
    if not datadir.exists():
        return []
    folders = [p for p in datadir.iterdir() if p.is_dir() and p.name.isdigit()]
    folders.sort(key=lambda p: numeric_sort_key(p.name))
    return folders


def list_images(folder: Path) -> List[Path]:
    imgs = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    imgs.sort()
    return imgs


class LabelStore:
    """Simple CSV-backed label store with whole-file rewrites on update.
    Columns: folder,pred
    """

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.data: Dict[str, str] = {}
        self._load()

    def _load(self):
        if not self.csv_path.exists():
            self.data = {}
            return
        try:
            with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) >= 2:
                        folder, pred = row[0].strip(), row[1].strip()
                        self.data[folder] = pred
        except Exception as e:
            print(f"Failed to read CSV {self.csv_path}: {e}")
            self.data = {}

    def set_label(self, folder: str, pred: str):
        self.data[folder] = pred
        self._flush()

    def get_label(self, folder: str) -> Optional[str]:
        return self.data.get(folder)

    def _flush(self):
        # write all rows sorted by numeric folder id ascending
        items = sorted(self.data.items(), key=lambda kv: numeric_sort_key(kv[0]))
        try:
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['folder', 'pred'])
                for k, v in items:
                    writer.writerow([k, v])
        except Exception as e:
            print(f"Failed to write CSV {self.csv_path}: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('cornn 标签器')
        self.resize(1100, 700)

        # data
        self.folders: List[Path] = scan_folders(DATADIR)
        self.labels = LabelStore(CSV_PATH)
        self.folder_index = 0
        self.images_in_folder: List[Path] = []
        self.image_index = 0

        # UI elements
        self.top_label = QLabel('')
        self.prev_folder_btn = QPushButton('上一植株')
        self.next_folder_btn = QPushButton('下一植株')
        self.jump_input = QLineEdit()
        self.jump_input.setPlaceholderText('跳转到序号，例如: 123')
        self.jump_btn = QPushButton('跳转')

        self.image_label = QLabel('')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.prev_image_btn = QPushButton('上一张')
        self.next_image_btn = QPushButton('下一张')

        self.thumb_list = QListWidget()
        self.thumb_list.setFixedWidth(160)
        self.thumb_list.setIconSize(QSize(120, 80))

        self.label_btns = {
            'layer-0': QPushButton('layer-0'),
            'layer-1': QPushButton('layer-1'),
            'layer-2': QPushButton('layer-2'),
        }

        # layout
        central = QWidget()
        self.setCentralWidget(central)
        main_v = QVBoxLayout(central)

        # top row: folder nav
        top_h = QHBoxLayout()
        top_h.addWidget(self.prev_folder_btn)
        top_h.addWidget(self.next_folder_btn)
        top_h.addWidget(self.top_label, 1)
        top_h.addWidget(self.jump_input)
        top_h.addWidget(self.jump_btn)
        main_v.addLayout(top_h)

        # middle: image area + thumbnails
        mid_h = QHBoxLayout()
        left_v = QVBoxLayout()
        left_v.addWidget(self.image_label, 1)
        img_nav_h = QHBoxLayout()
        img_nav_h.addWidget(self.prev_image_btn)
        img_nav_h.addWidget(self.next_image_btn)
        left_v.addLayout(img_nav_h)
        mid_h.addLayout(left_v, 1)

        mid_h.addWidget(self.thumb_list)
        main_v.addLayout(mid_h, 1)

        # bottom: label buttons
        bottom_h = QHBoxLayout()
        bottom_h.addStretch(1)
        for btn in self.label_btns.values():
            btn.setFixedWidth(120)
            bottom_h.addWidget(btn)
        bottom_h.addStretch(1)
        main_v.addLayout(bottom_h)

        # connections
        self.prev_folder_btn.clicked.connect(self.on_prev_folder)
        self.next_folder_btn.clicked.connect(self.on_next_folder)
        self.jump_btn.clicked.connect(self.on_jump)
        self.prev_image_btn.clicked.connect(self.on_prev_image)
        self.next_image_btn.clicked.connect(self.on_next_image)
        self.thumb_list.itemClicked.connect(self.on_thumbnail_clicked)
        for name, btn in self.label_btns.items():
            btn.clicked.connect(lambda checked, n=name: self.on_label(n))

        # initialize selection
        if not self.folders:
            QMessageBox.critical(self, '错误', f'未找到 cornn 文件夹或其中没有数字命名的子文件夹: {DATADIR}')
            self.top_label.setText('没有数据')
        else:
            self.folder_index = self._find_first_unlabeled_index()
            self.load_folder(self.folder_index)

    def _find_first_unlabeled_index(self) -> int:
        # find the smallest folder (by numeric order) that is not labeled yet
        for i, f in enumerate(self.folders):
            if self.labels.get_label(f.name) is None:
                return i
        return 0

    def load_folder(self, index: int):
        if index < 0 or index >= len(self.folders):
            return
        self.folder_index = index
        folder = self.folders[self.folder_index]
        self.top_label.setText(f'植株序号: {folder.name}')
        self.images_in_folder = list_images(folder)
        if not self.images_in_folder:
            self.image_label.setText('该文件夹中没有图片')
            self.image_index = 0
            self.thumb_list.clear()
            return
        self.image_index = 0
        self._refresh_image()
        self._refresh_thumbs()

    def _refresh_image(self):
        if not self.images_in_folder:
            self.image_label.setText('无图片')
            return
        path = self.images_in_folder[self.image_index]
        pix = QPixmap(str(path))
        if pix.isNull():
            self.image_label.setText(f'无法加载图片: {path.name}')
            return
        # scale pixmap to image_label size while keeping aspect ratio
        w = self.image_label.width() if self.image_label.width() > 0 else 800
        h = self.image_label.height() if self.image_label.height() > 0 else 600
        scaled = pix.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)

    def _refresh_thumbs(self):
        self.thumb_list.clear()
        to_show = self.images_in_folder[:THUMB_MAX]
        for idx, p in enumerate(to_show):
            pix = QPixmap(str(p))
            if not pix.isNull():
                icon = QIcon(pix.scaled(120, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                icon = QIcon()
            it = QListWidgetItem(icon, p.name)
            it.setData(Qt.UserRole, idx)
            self.thumb_list.addItem(it)

    def on_prev_folder(self):
        if not self.folders:
            return
        self.folder_index = max(0, self.folder_index - 1)
        self.load_folder(self.folder_index)

    def on_next_folder(self):
        if not self.folders:
            return
        self.folder_index = min(len(self.folders) - 1, self.folder_index + 1)
        self.load_folder(self.folder_index)

    def on_jump(self):
        text = self.jump_input.text().strip()
        if not text:
            return
        # find folder with exactly that name
        target_idx = None
        for i, f in enumerate(self.folders):
            if f.name == text:
                target_idx = i
                break
        if target_idx is None:
            QMessageBox.warning(self, '跳转失败', f'未找到序号为 {text} 的子文件夹')
            return
        self.load_folder(target_idx)

    def on_prev_image(self):
        if not self.images_in_folder:
            return
        self.image_index = max(0, self.image_index - 1)
        self._refresh_image()

    def on_next_image(self):
        if not self.images_in_folder:
            return
        self.image_index = min(len(self.images_in_folder) - 1, self.image_index + 1)
        self._refresh_image()

    def on_thumbnail_clicked(self, item: QListWidgetItem):
        idx = item.data(Qt.UserRole)
        if idx is None:
            return
        self.image_index = int(idx)
        self._refresh_image()

    def on_label(self, label_name: str):
        if not self.folders:
            return
        cur_folder = self.folders[self.folder_index]
        # save label
        self.labels.set_label(cur_folder.name, label_name)
        # advance to next folder (if possible)
        if self.folder_index < len(self.folders) - 1:
            self.folder_index += 1
            self.load_folder(self.folder_index)
        else:
            QMessageBox.information(self, '完成', '已经是最后一张植株，标签已保存。')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    mw = MainWindow()
    mw.show()
    sys.exit(app.exec())
