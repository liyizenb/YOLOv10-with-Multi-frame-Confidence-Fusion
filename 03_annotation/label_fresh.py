import sys
import os
import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QHBoxLayout,
    QVBoxLayout, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QStatusBar, QMainWindow
)
from PyQt5.QtGui import QPixmap, QIcon
from PyQt5.QtCore import Qt, QSize

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import warnings
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ── 中文字体设置 ──────────────────────────────────────────────
def setup_chinese_font():
    """设置 matplotlib 中文字体，三级回退方案"""
    chinese_font_names = [
        'SimHei', 'Microsoft YaHei', 'KaiTi', 'SimSun', 'FangSong',
        'STHeiti', 'PingFang SC', 'Heiti SC',
        'WenQuanYi Micro Hei', 'Noto Sans CJK SC',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in chinese_font_names:
        if name in available:
            plt.rcParams["font.family"] = name
            print(f"[字体] 使用: {name}")
            return True
    try:
        fm._load_fontmanager(try_read_cache=False)
        available = {f.name for f in fm.fontManager.ttflist}
        for name in chinese_font_names:
            if name in available:
                plt.rcParams["font.family"] = name
                print(f"[字体] 重扫后使用: {name}")
                return True
    except Exception as e:
        print(f"[字体] 重扫失败: {e}")
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc",
                 "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simkai.ttf"]:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                prop = fm.FontProperties(fname=path)
                plt.rcParams["font.family"] = prop.get_name()
                print(f"[字体] 直接加载: {path}")
                return True
            except Exception as e:
                print(f"[字体] 加载失败 {path}: {e}")
    warnings.warn("未找到中文字体，图表中文可能乱码")
    return False

setup_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

SPECIAL     = "?"
LABELS      = ["layer-0", "layer-1", "layer-2"]
DATASETS    = ["type1", "type2", "type3"]
DATA_DIR    = "data"
MACHINE_DIR = "machine_recognized"
RETURN_DIR  = "return"


def build_csv_for_dataset(dataset_name, data_dir=DATA_DIR):
    dataset_path = os.path.join(data_dir, dataset_name)
    rows = []
    image_folders = []

    if not os.path.isdir(dataset_path):
        print(f"[警告] 数据集目录不存在: {dataset_path}")
        return pd.DataFrame(), []

    for folder_name in sorted(os.listdir(dataset_path), key=lambda x: int(x) if x.isdigit() else 0):
        folder_path = os.path.join(dataset_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
        imgs = [f for f in os.listdir(folder_path)
                 if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if imgs:
            rows.append({
                "folder":    int(folder_name),
                "pred":      SPECIAL,
                "img_count": len(imgs)
            })
            image_folders.append(folder_name)

    df = pd.DataFrame(rows)
    return df, image_folders


class Viewer(QMainWindow):
    def __init__(self, dataset_name, df, image_folders, output_csv,
                 global_total, global_completed_before, dataset_index):
        super().__init__()

        self.dataset_name = dataset_name
        self.df           = df
        self.image_folders = image_folders
        self.output_csv   = output_csv
        self.data_dir     = DATA_DIR

        self.global_total  = global_total
        self.global_done   = global_completed_before
        self.dataset_index = dataset_index
        self.dataset_total = len(df)

        self.todo_folders  = [str(r["folder"]) for _, r in df.iterrows()]
        self.current_index = self._find_first_unfinished(df)
        self.current_folder = None

        self.init_ui()
        self.jump_to_next_unfinished()

    def _find_first_unfinished(self, df):
        """找到第一个未标注的样本位置索引，如果全部标注完则返回 len(df)"""
        for idx, (_, row) in enumerate(df.iterrows()):
            if row["pred"] == SPECIAL:
                return idx
        return len(df)

    def jump_to_next_unfinished(self):
        if self.current_index >= len(self.todo_folders):
            self.finish_and_plot()
            return
        folder = self.todo_folders[self.current_index]
        self.load_folder(folder)

    def init_ui(self):
        self.setWindowTitle(f"气生根标注工具（从头标注）- {self.dataset_name}")
        self.resize(1100, 750)

        central = QWidget()
        self.setCentralWidget(central)

        self.label_progress = QLabel("")
        self.label_progress.setStyleSheet(
            "font-size: 15px; padding: 8px; font-weight: bold; "
            "background-color: #F0F0F0; border-radius: 4px;"
        )

        self.big_image = QLabel()
        self.big_image.setFixedSize(600, 600)
        self.big_image.setAlignment(Qt.AlignCenter)
        self.big_image.setStyleSheet("border: 1px solid #ccc;")

        self.thumb_list = QListWidget()
        self.thumb_list.setFixedWidth(160)
        self.thumb_list.setIconSize(QSize(100, 100))
        self.thumb_list.itemClicked.connect(self.change_big_image)

        self.label_info = QLabel("请在右侧选择标签")
        self.label_info.setStyleSheet("font-size: 14px; padding: 6px;")

        self.progress = QProgressBar()
        self.progress.setRange(0, len(self.todo_folders))
        self.progress.setValue(0)

        self.btn_l0 = QPushButton("layer-0")
        self.btn_l1 = QPushButton("layer-1")
        self.btn_l2 = QPushButton("layer-2")
        self.btn_l0.setMinimumHeight(50)
        self.btn_l1.setMinimumHeight(50)
        self.btn_l2.setMinimumHeight(50)

        self.btn_l0.clicked.connect(lambda: self.write_label("layer-0"))
        self.btn_l1.clicked.connect(lambda: self.write_label("layer-1"))
        self.btn_l2.clicked.connect(lambda: self.write_label("layer-2"))

        hbox = QHBoxLayout()
        hbox.addWidget(self.big_image)
        hbox.addWidget(self.thumb_list)

        button_box = QHBoxLayout()
        button_box.addWidget(self.btn_l0)
        button_box.addWidget(self.btn_l1)
        button_box.addWidget(self.btn_l2)

        vbox = QVBoxLayout(central)
        vbox.addWidget(self.label_progress)
        vbox.addLayout(hbox)
        vbox.addWidget(self.label_info)
        vbox.addWidget(self.progress)
        vbox.addLayout(button_box)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.update_status()

    def update_status(self):
        total = len(self.todo_folders)
        done  = self.current_index
        self.status_bar.showMessage(f"进度: {done}/{total} 已完成")
        self.progress.setValue(done)

        type_short = self.dataset_name
        self.label_progress.setText(
            f"总进度: {self.global_done}/{self.global_total}    "
            f"|    当前: {type_short}    "
            f"|    {type_short} 进度: {done}/{self.dataset_total}"
        )

    def load_folder(self, folder):
        self.current_folder = folder
        folder_path = os.path.join(self.data_dir, self.dataset_name, folder)
        self.thumb_list.clear()

        images = []
        if os.path.isdir(folder_path):
            for x in sorted(os.listdir(folder_path)):
                if x.lower().endswith((".jpg", ".png", ".jpeg")):
                    images.append(os.path.join(folder_path, x))

        for img in images:
            item = QListWidgetItem()
            pix  = QPixmap(img).scaled(100, 100, Qt.KeepAspectRatio)
            item.setIcon(QIcon(pix))
            item.setData(Qt.UserRole, img)
            self.thumb_list.addItem(item)

        if images:
            self.show_big_image(images[0])

        self.label_info.setText(f"当前文件夹: {folder}  （共 {len(images)} 张图片）")

    def show_big_image(self, img_path):
        pix = QPixmap(img_path).scaled(600, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.big_image.setPixmap(pix)

    def change_big_image(self, item):
        self.show_big_image(item.data(Qt.UserRole))

    def write_label(self, label):
        folder_int = int(self.current_folder)
        self.df.loc[self.df["folder"] == folder_int, "pred"] = label
        self.df.to_csv(self.output_csv, index=False)
        print(f"[写入] folder {folder_int} -> {label}  ({self.dataset_name})")

        self.current_index += 1
        self.global_done   += 1
        self.update_status()
        self.jump_to_next_unfinished()

    def finish_and_plot(self):
        print(f"=== {self.dataset_name} 标注完成 ===")
        self.df.to_csv(self.output_csv, index=False)
        print(f"结果已保存至: {self.output_csv}")
        self.show_final_dialog()

    def show_final_dialog(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("标注完成")
        msg.setText(f"{self.dataset_name} 的所有样本已标注完成！\n\n点击 OK 查看混淆矩阵。")
        msg.exec_()
        self.plot_fresh_vs_machine_confusion()
        self.close()

    def plot_fresh_vs_machine_confusion(self):
        """绘制 fresh 标注结果 vs 机器识别结果的混淆矩阵"""
        machine_csv = os.path.join(MACHINE_DIR, f"generalization_{self.dataset_name}_predictions.csv")

        if not os.path.exists(machine_csv):
            print(f"[跳过] 未找到机器识别文件: {machine_csv}，无法绘制混淆矩阵")
            return

        machine_df   = pd.read_csv(machine_csv)
        machine_dict = {int(r["folder"]): r["pred"] for _, r in machine_df.iterrows()}

        fresh_preds   = []
        machine_preds = []
        for _, row in self.df.iterrows():
            if row["pred"] == SPECIAL:
                continue
            folder_int   = int(row["folder"])
            machine_pred = machine_dict.get(folder_int, None)
            if machine_pred is not None:
                fresh_preds.append(row["pred"])
                machine_preds.append(machine_pred)

        if not fresh_preds:
            print("[跳过] 无足够数据绘制混淆矩阵")
            return

        cm   = confusion_matrix(fresh_preds, machine_preds, labels=LABELS)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
        fig, ax = plt.subplots(figsize=(7, 6))
        disp.plot(ax=ax, cmap="Blues", values_format="d")
        type_short = self.dataset_name
        ax.set_title(f"混淆矩阵：从头标注(fresh) vs 机器识别(machine) - {type_short}")
        ax.set_xlabel("机器识别 (machine)")
        ax.set_ylabel("从头标注 (fresh)")
        plt.tight_layout()
        save_path = os.path.join(RETURN_DIR, f"{self.dataset_name}_fresh_vs_machine_confusion.png")
        plt.savefig(save_path, dpi=150)
        print(f"fresh vs machine 混淆矩阵已保存: {save_path}")
        plt.show()


# ── 主流程 ────────────────────────────────────────────────────
def process_all_datasets():
    app = QApplication(sys.argv)

    # 统计全局总数
    global_total   = 0
    dataset_counts = {}
    for ds in DATASETS:
        dataset_path = os.path.join(DATA_DIR, ds)
        count = 0
        if os.path.isdir(dataset_path):
            for folder_name in os.listdir(dataset_path):
                folder_path = os.path.join(dataset_path, folder_name)
                if os.path.isdir(folder_path):
                    imgs = [f for f in os.listdir(folder_path)
                             if f.lower().endswith((".jpg", ".png", ".jpeg"))]
                    if imgs:
                        count += 1
        dataset_counts[ds] = count
        global_total += count
        print(f"[统计] {ds}: {count} 个文件夹")

    completed_before = 0
    for idx, ds in enumerate(DATASETS):
        csv_path = os.path.join(RETURN_DIR, f"{ds}_fresh_labels.csv")

        if os.path.exists(csv_path):
            msg = QMessageBox()
            msg.setWindowTitle("检测到已有标注文件")
            msg.setText(f"检测到 {csv_path} 已存在。\n\n是否继续上次未完成的标注？\n（选择'否'将重新开始）")
            msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            ret = msg.exec_()
            if ret == QMessageBox.Yes:
                df = pd.read_csv(csv_path)
                dataset_path = os.path.join(DATA_DIR, ds)
                image_folders = [f for f in sorted(os.listdir(dataset_path),
                                                  key=lambda x: int(x) if x.isdigit() else 0)
                                 if os.path.isdir(os.path.join(dataset_path, f))]
                print(f"[继续] 加载已有标注: {csv_path}")
                done_count = len(df[df["pred"] != SPECIAL])
                completed_before = sum(dataset_counts[d] for d in DATASETS[:idx]) + done_count
            else:
                df, image_folders = build_csv_for_dataset(ds)
                df.to_csv(csv_path, index=False)
                print(f"[新建] 初始标注文件: {csv_path}")
                completed_before = sum(dataset_counts[d] for d in DATASETS[:idx])
        else:
            df, image_folders = build_csv_for_dataset(ds)
            if df.empty:
                print(f"[跳过] {ds} 无数据")
                completed_before += dataset_counts[ds]
                continue
            df.to_csv(csv_path, index=False)
            print(f"[新建] 初始标注文件: {csv_path}")
            completed_before = sum(dataset_counts[d] for d in DATASETS[:idx])

        viewer = Viewer(ds, df, image_folders, csv_path,
                       global_total, completed_before, idx)
        viewer.show()
        app.exec_()
        completed_before += dataset_counts[ds]

    print("\n=== 所有数据集标注完成 ===")


if __name__ == "__main__":
    os.makedirs(RETURN_DIR, exist_ok=True)
    process_all_datasets()

