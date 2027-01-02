"""手动检查更新。主窗口关闭时调用 shutdown(parent)，返回 False 时稍后再试。"""
from PySide6 import QtCore as C, QtWidgets as Q

from litho.core import updater
from litho.core.version import VERSION


_STYLE = """
QDialog#updates { background:#edf2f6; }
QLabel { color:#173e56; }
QLabel#heading { font-size:18px; font-weight:700; }
QLabel#status { background:white; padding:12px; border-radius:6px; }
QLabel#notice { background:#fff3d9; color:#864c00; padding:9px; border-radius:5px; }
QPushButton { background:white; color:#173e56; border:1px solid #c3d2de;
              border-radius:5px; padding:7px 14px; }
QPushButton:hover { border-color:#28a397; }
QPushButton#primary { background:#007e77; color:white; font-weight:600; }
QPushButton:disabled { color:#8197a6; background:#e4ebf1; }
QProgressBar { background:white; border:0; border-radius:4px; height:8px; }
QProgressBar::chunk { background:#00887f; border-radius:4px; }
"""
_UNSIGNED = "安装包未签名。SHA-256 只能核对文件完整性，不能证明发布者身份。"
_INSTALL_NOTE = ("安装版默认沿用原安装目录。便携版（ZIP）需另行安装，"
                 "请勿选择解压目录。原便携版不会自动更新。")


class _Job(C.QThread):
    progress = C.Signal(int)

    def __init__(self, parent, operation, *args):
        super().__init__(parent)
        self.operation, self.args = operation, args
        self.result = self.error = None
        self._last = -1

    def run(self):
        try:
            if self.operation == "check":
                self.result = updater.check_latest(cancel=self.isInterruptionRequested)
            elif self.operation == "download":
                self.result = updater.download(*self.args, progress=self._report,
                                               cancel=self.isInterruptionRequested)
            else:
                self.result = updater.open_verified(*self.args, cancel=self.isInterruptionRequested)
        except updater.UpdateError as exc:
            self.error = str(exc)
        except OSError as exc:
            self.error = f"无法读写安装包，请检查磁盘空间和访问权限。\n{exc}"
        except Exception as exc:
            self.error = f"更新失败，请重试（{type(exc).__name__}）。"

    def _report(self, done, total):
        percent = done * 100 // total
        if percent != self._last:
            self._last = percent
            self.progress.emit(percent)


class UpdateDialog(Q.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.job = self.release = self.path = self.confirmation = None
        self.closing = self.cancelled = False
        self.setWindowTitle("计算光刻研究工具 · 检查更新")
        self.setObjectName("updates")
        self.setStyleSheet(_STYLE)
        self.setMinimumWidth(480)
        layout = Q.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        def label(text, name):
            item = Q.QLabel(text)
            item.setObjectName(name)
            item.setWordWrap(True)
            item.setTextFormat(C.Qt.PlainText)
            item.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
            layout.addWidget(item)
            return item

        label(f"检查更新    ·    当前版本 V{VERSION.lstrip('vV')}", "heading")
        label(f"仅检查 GitHub 官方仓库 {updater.REPO} 的最新正式版", "source")
        self.status = label("", "status")
        self.bar = Q.QProgressBar()
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.details = label("", "details")
        label(_INSTALL_NOTE + "\n" + _UNSIGNED + "\n启动向导前请保存工作。程序不会自动关闭文件或退出。",
              "notice")
        row = Q.QHBoxLayout()
        layout.addLayout(row)

        def button(text, action):
            btn = Q.QPushButton(text)
            btn.setAutoDefault(False)
            btn.clicked.connect(action)
            row.addWidget(btn)
            return btn

        self.retry = button("重新检查", self.check)
        row.addStretch()
        self.action = button("下载安装包", self._act)
        self.action.setObjectName("primary")
        self.stop = button("取消", self.cancel)
        button("关闭", self.reject)
        self.resize(540, self.sizeHint().height())

    def _controls(self):
        busy = self.job is not None
        available = self.release is not None and self.release.newer
        self.bar.setVisible(busy)
        self.stop.setVisible(busy)
        self.stop.setEnabled(not self.cancelled)
        self.retry.setEnabled(not busy and self.confirmation is None)
        self.action.setVisible(not busy and available)
        self.action.setEnabled(self.confirmation is None)
        self.action.setText("启动安装向导…" if self.path else "下载安装包")
        self._fit_height()

    def _fit_height(self):
        # 长路径和摘要在小窗口验证期间会换行。为文本留出实际所需高度，
        # 避免校验进度条出现时 Qt 把最后一行与 SHA-256 挤掉。
        width = self.width() - self.layout().contentsMargins().left() - self.layout().contentsMargins().right()
        self.details.setMinimumHeight(0 if self.details.isHidden() else
                                      max(0, self.details.heightForWidth(width)))
        self.layout().invalidate()
        self.setMinimumHeight(self.layout().totalHeightForWidth(self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "details"):
            self._fit_height()

    def check(self):
        if self.job or self.confirmation:
            return
        self.release = self.path = None
        self.details.clear()
        self.details.hide()
        self._start("check", "正在连接 GitHub，检查最新正式版…")

    def _start(self, operation, message, *args):
        self.cancelled = False
        self.status.setText(message)
        self.bar.setRange(0, 100 if operation == "download" else 0)
        self.bar.setValue(0)
        self.job = _Job(self, operation, *args)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._finished)
        self._controls()
        self.job.start()

    @C.Slot(int)
    def _progress(self, percent):
        if self.cancelled or self.sender() != self.job:
            return
        self.bar.setValue(percent)
        if percent == 100:
            self.status.setText("下载完成，正在核对大小和 SHA-256…")
        else:
            self.status.setText(f"正在下载 {self.release.tag}    ·    {percent}%")

    def cancel(self):
        if self.job:
            self.cancelled = True  # finished 可能已经排队，此时仍须阻止启动。
            self.job.requestInterruption()
            self.stop.setEnabled(False)
            self.status.setText("正在取消，等待当前读写结束…")

    def done(self, result):
        if self.confirmation:
            self.confirmation.reject()
        if self.job:
            self.closing = True
            self.cancel()
            return
        super().done(result)

    @C.Slot()
    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        if self.cancelled:
            if job.operation == "verify" and job.result is not None:
                job.result.close()
            self.status.setText("已取消。")
            if job.operation == "download" and job.result is not None:
                # 网络任务已完成，但用户在 finished 入队后才按取消。
                try:
                    job.result.unlink(missing_ok=True)
                    job.result.parent.rmdir()
                except OSError:
                    self.status.setText(f"已取消，未能清理临时目录。\n{job.result.parent}")
        elif job.error:
            self.status.setText(job.error)
            if job.operation == "verify":
                self.path = None
                self.details.clear()
                self.details.hide()
        elif job.operation == "check":
            self.release = job.result
            r = self.release
            if r.newer:
                self.status.setText(f"发现正式版 {r.tag}    ·    Windows x64    ·    {r.size / 2**20:.1f} MiB")
            else:
                self.status.setText(f"当前已是最新或更高版本。GitHub 最新正式版为 {r.tag}。")
        elif job.operation == "download":
            self.path = job.result
            self.status.setText(f"{self.release.tag} 安装包已通过大小和 SHA-256 校验。")
            self.details.setText(f"临时保存位置\n{self.path}\nSHA-256\n{self.release.sha256}")
            self.details.show()
        else:
            with job.result:
                self._launch()
        self._controls()
        if self.closing:
            self.closing = False
            self.reject()

    def _act(self):
        if self.job or self.confirmation or not self.release or not self.release.newer:
            return
        if not self.path:
            self._start("download", "正在连接 GitHub，准备下载…", self.release)
            return
        box = self.confirmation = Q.QMessageBox(self)
        box.setWindowTitle("确认启动安装向导")
        box.setIcon(Q.QMessageBox.Warning)
        box.setTextFormat(C.Qt.PlainText)
        box.setText(f"要启动 {self.release.tag} 安装向导吗？\n{_UNSIGNED}")
        box.setInformativeText(_INSTALL_NOTE + "\n请先保存文件并停止计算。启动后请自行退出本程序，再按向导操作。")
        box.addButton("启动安装向导", Q.QMessageBox.AcceptRole)
        cancel = box.addButton("取消", Q.QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.finished.connect(self._confirmed)
        self._controls()
        box.open()

    def _confirmed(self):
        box, self.confirmation = self.confirmation, None
        clicked = box.clickedButton()
        approved = clicked is not None and box.buttonRole(clicked) == Q.QMessageBox.AcceptRole
        box.deleteLater()
        if approved and self.isVisible() and not self.closing:
            self._start("verify", "启动前正在重新校验安装包…", self.path, self.release)
        else:
            self._controls()

    def _launch(self):
        try:
            ok, _ = C.QProcess.startDetached(str(self.path), ["/NOCLOSEAPPLICATIONS", "/NORESTART"],
                                             str(self.path.parent))
        except OSError:
            ok = False
        if ok:
            self.status.setText("安装向导已启动。请保存工作并自行退出本程序，再继续安装。")
            self.release = self.path = None
        else:
            self.status.setText("无法启动安装向导。请检查系统权限，或重新下载安装包。")


def show(parent):
    """从主窗口手动打开。重复点击只激活已有弹窗。"""
    dialog = parent.findChild(UpdateDialog)
    if dialog is None:
        dialog = UpdateDialog(parent)
    if not dialog.isVisible():
        dialog.check()
        dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def shutdown(parent):
    """请求取消并关闭。返回 False 时主窗口应忽略此次关闭，稍后重试。"""
    dialog = parent.findChild(UpdateDialog)
    if dialog is None:
        return True
    dialog.reject()
    return dialog.job is None
