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

# ── 配置区域 ─────────────────────────────────────────────────
# 在这里修改你的数据集名称
DATASET_NAME = "DJI_0029_clip"  # 修改为你要处理的数据集名称

# 常量
SPECIAL    = "?"       # pred 未标注占位符（无机器结果时使用）
CONFIRMED  = "confirmed"   # df 中标记"已人工确认"的列名
LABELS     = ["layer-0", "layer-1", "layer-2"]
DATA_DIR   = "data"
MACHINE_DIR = "machine_recognized"
RETURN_DIR = "return"

# ── 数据构建 ──────────────────────────────────────────────────
def build_csv_for_dataset_with_machine(dataset_name, data_dir=DATA_DIR, machine_dir=MACHINE_DIR):
    """
    构建初始 DataFrame，包含三列：
      folder  : 文件夹编号 (int)
      pred    : 机器识别结果（无则 SPECIAL）
      confirmed: False  ← 所有行初始均未确认
    同时返回 image_folders 列表和 machine_pred_dict 字典。
    """
    dataset_path = os.path.join(data_dir, dataset_name)
    machine_csv  = os.path.join(machine_dir, f"{dataset_name}.csv")

    machine_df = None
    if os.path.exists(machine_csv):
        machine_df = pd.read_csv(machine_csv)
        print(f"[参考] 已加载机器识别结果: {machine_csv}")
    else:
        print(f"[警告] 未找到机器识别结果: {machine_csv}，将使用空预测")

    if not os.path.isdir(dataset_path):
        print(f"[警告] 数据集目录不存在: {dataset_path}")
        return pd.DataFrame(), [], {}

    rows = []
    image_folders = []
    for folder_name in sorted(os.listdir(dataset_path),
                              key=lambda x: int(x) if x.isdigit() else 0):
        folder_path = os.path.join(dataset_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
        imgs = [f for f in os.listdir(folder_path)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not imgs:
            continue

        folder_int = int(folder_name)
        pred_val = SPECIAL
        if machine_df is not None:
            match = machine_df[machine_df["folder"] == folder_int]
            if not match.empty:
                pred_val = match.iloc[0]["pred"]

        rows.append({
            "folder":    folder_int,
            "pred":      pred_val,
            "confirmed": False,          # ← 新增：人工确认标记
            "img_count": len(imgs)
        })
        image_folders.append(folder_name)

    df = pd.DataFrame(rows)

    machine_pred_dict = {}
    if machine_df is not None:
        for _, row in machine_df.iterrows():
            machine_pred_dict[int(row["folder"])] = row["pred"]

    return df, image_folders, machine_pred_dict


# ── Viewer ────────────────────────────────────────────────────
class Viewer(QMainWindow):
    def __init__(self, dataset_name, df, image_folders, machine_pred_dict, output_csv):
        super().__init__()

        self.dataset_name      = dataset_name
        self.df                = df
        self.image_folders     = image_folders
        self.machine_pred_dict = machine_pred_dict
        self.output_csv        = output_csv
        self.data_dir          = DATA_DIR

        self.total_folders  = len(df)
        self.current_index = self._find_first_unconfirmed(df)
        self.current_folder = None

        self.init_ui()
        self.jump_to_next()

    # ── 断点定位 ──────────────────────────────────────────────
    def _find_first_unconfirmed(self, df):
        """返回第一个尚未人工确认的行的位置索引；全部确认则返回 len(df)"""
        for pos, (_, row) in enumerate(df.iterrows()):
            if not bool(row.get("confirmed", False)):
                return pos
        return len(df)

    # ── 跳转 ──────────────────────────────────────────────────
    def jump_to_next(self):
        if self.current_index >= len(self.image_folders):
            self.finish_and_plot()
            return
        self.load_folder(self.image_folders[self.current_index])

    # ── UI ────────────────────────────────────────────────────
    def init_ui(self):
        self.setWindowTitle(f"气生根纠错标注工具（参考机器识别） - {self.dataset_name}")
        self.resize(1200, 780)

        central = QWidget()
        self.setCentralWidget(central)

        self.label_progress = QLabel("")
        self.label_progress.setStyleSheet(
            "font-size: 15px; padding: 8px; font-weight: bold; "
            "background-color: #F0F0F0; border-radius: 4px;"
        )

        self.big_image = QLabel()
        self.big_image.setFixedSize(650, 600)
        self.big_image.setAlignment(Qt.AlignCenter)
        self.big_image.setStyleSheet("border: 2px solid #ccc;")

        self.thumb_list = QListWidget()
        self.thumb_list.setFixedWidth(180)
        self.thumb_list.setIconSize(QSize(100, 100))
        self.thumb_list.itemClicked.connect(self.change_big_image)

        self.label_info = QLabel("加载中...")
        self.label_info.setStyleSheet("font-size: 14px; padding: 6px; font-weight: bold;")

        self.label_machine = QLabel("机器识别结果: （加载中...）")
        self.label_machine.setStyleSheet(
            "font-size: 14px; color: #1565C0; padding: 6px; "
            "background-color: #E3F2FD; border-radius: 4px;"
        )

        self.progress = QProgressBar()
        self.progress.setRange(0, self.total_folders)
        self.progress.setValue(self.current_index)

        self.btn_l0 = QPushButton("layer-0")
        self.btn_l1 = QPushButton("layer-1")
        self.btn_l2 = QPushButton("layer-2")
        for btn in (self.btn_l0, self.btn_l1, self.btn_l2):
            btn.setMinimumHeight(55)
        self.btn_l0.setStyleSheet("background-color: #4CAF50; color: white; font-size: 14px;")
        self.btn_l1.setStyleSheet("background-color: #2196F3; color: white; font-size: 14px;")
        self.btn_l2.setStyleSheet("background-color: #FF9800; color: white; font-size: 14px;")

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
        vbox.addWidget(self.label_machine)
        vbox.addWidget(self.progress)
        vbox.addLayout(button_box)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.update_status()

    def update_status(self):
        done  = self.current_index
        total = self.total_folders
        self.status_bar.showMessage(f"进度: {done}/{total} 已确认")
        self.progress.setValue(done)

        type_short = self.dataset_name
        self.label_progress.setText(
            f"当前数据集: {type_short}    |    进度: {done}/{total}"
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

        folder_int    = int(folder)
        machine_label = self.machine_pred_dict.get(folder_int, "无")
        self.label_info.setText(f"当前文件夹: {folder}  （共 {len(images)} 张图片）")
        self.label_machine.setText(f"机器识别结果: {machine_label}    （请确认或修改为正确标签）")

    def show_big_image(self, img_path):
        pix = QPixmap(img_path).scaled(650, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.big_image.setPixmap(pix)

    def change_big_image(self, item):
        self.show_big_image(item.data(Qt.UserRole))

    # ── 写入标签 ──────────────────────────────────────────────
    def write_label(self, label):
        folder_int = int(self.current_folder)
        mask = self.df["folder"] == folder_int
        self.df.loc[mask, "pred"]      = label
        self.df.loc[mask, "confirmed"] = True   # ← 标记已人工确认
        self.df.to_csv(self.output_csv, index=False)
        print(f"[写入] folder {folder_int} -> {label}  ({self.dataset_name})")

        self.current_index += 1
        self.update_status()
        self.jump_to_next()

    # ── 结束 & 绘图 ───────────────────────────────────────────
    def finish_and_plot(self):
        print(f"=== {self.dataset_name} 纠错标注完成 ===")
        self.df.to_csv(self.output_csv, index=False)
        print(f"结果已保存至: {self.output_csv}")
        self.show_final_dialog()

    def show_final_dialog(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("标注完成")
        msg.setText(f"{self.dataset_name} 的所有样本已确认/修改完成！\n\n点击 OK 查看混淆矩阵。")
        msg.exec_()
        self.plot_confusion_matrix()
        self.close()

    def plot_confusion_matrix(self):
        """绘制机器识别结果与人工标注结果的混淆矩阵"""
        machine_preds, manual_preds = [], []
        for _, row in self.df.iterrows():
            if not bool(row.get("confirmed", False)):
                continue
            folder_int   = int(row["folder"])
            machine_pred = self.machine_pred_dict.get(folder_int, "unknown")
            if machine_pred != "unknown":
                machine_preds.append(machine_pred)
                manual_preds.append(row["pred"])

        if not machine_preds:
            print("[跳过] 无足够数据绘制混淆矩阵")
            return

        cm   = confusion_matrix(machine_preds, manual_preds, labels=LABELS)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
        fig, ax = plt.subplots(figsize=(7, 6))
        disp.plot(ax=ax, cmap="Blues", values_format="d")
        ax.set_title(f"Confusion Matrix: Machine vs Human Annotation - {self.dataset_name}")
        plt.tight_layout()
        save_path = os.path.join(RETURN_DIR, f"{self.dataset_name}_confusion_matrix.png")
        plt.savefig(save_path, dpi=150)
        print(f"混淆矩阵已保存: {save_path}")
        plt.show()


# ── 主流程 ────────────────────────────────────────────────────
def process_single_dataset():
    """处理单个数据集"""
    app = QApplication(sys.argv)

    dataset_name = DATASET_NAME
    csv_path = os.path.join(RETURN_DIR, f"{dataset_name}_corrected_labels.csv")

    # 检查是否存在已有的标注文件（断点续标）
    if os.path.exists(csv_path):
        msg = QMessageBox()
        msg.setWindowTitle("检测到已有标注文件")
        msg.setText(f"检测到 {csv_path} 已存在。\n\n是否继续上次未完成的标注？\n（选择'否'将重新开始）")
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        ret = msg.exec_()
        if ret == QMessageBox.Yes:
            df = pd.read_csv(csv_path)
            # 兼容旧版无 confirmed 列的 CSV
            if "confirmed" not in df.columns:
                df["confirmed"] = False
            dataset_path = os.path.join(DATA_DIR, dataset_name)
            image_folders = [
                f for f in sorted(os.listdir(dataset_path),
                                  key=lambda x: int(x) if x.isdigit() else 0)
                if os.path.isdir(os.path.join(dataset_path, f))
            ]
            machine_csv = os.path.join(MACHINE_DIR, f"{dataset_name}.csv")
            machine_pred_dict = {}
            if os.path.exists(machine_csv):
                machine_df = pd.read_csv(machine_csv)
                for _, row in machine_df.iterrows():
                    machine_pred_dict[int(row["folder"])] = row["pred"]
            done_count = int(df["confirmed"].sum())
            print(f"[继续] 已确认 {done_count} 条，从第 {done_count+1} 条开始")
        else:
            df, image_folders, machine_pred_dict = build_csv_for_dataset_with_machine(dataset_name)
            df.to_csv(csv_path, index=False)
            print(f"[新建] 初始标注文件: {csv_path}")
    else:
        df, image_folders, machine_pred_dict = build_csv_for_dataset_with_machine(dataset_name)
        if df.empty:
            print(f"[错误] {dataset_name} 无数据")
            return
        df.to_csv(csv_path, index=False)
        print(f"[新建] 初始标注文件: {csv_path}")

    viewer = Viewer(dataset_name, df, image_folders, machine_pred_dict, csv_path)
    viewer.show()
    app.exec_()

    print("\n=== 标注完成 ===")


if __name__ == "__main__":
    os.makedirs(RETURN_DIR, exist_ok=True)
    process_single_dataset()
