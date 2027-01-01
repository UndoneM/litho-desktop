"""Time-linked views of the planned ETC mirror commands for a single scan field."""
from pathlib import Path
from time import monotonic

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import QSignalBlocker, Qt, QTimer

from litho.ui.scanning.mirror_curves import MirrorCurves
from litho.ui.scanning.mirror_scene import MirrorScene, display_gains
from litho.scanning.mirror_series import build_series, sample_at, save_csv


_AXES = ('Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz')


def _button(row, label, slot, tip):
    item = Q.QPushButton(label)
    item.setAutoDefault(False)
    item.setToolTip(tip)
    item.clicked.connect(slot)
    row.addWidget(item)
    return item


def _combo(row, choices, tip):
    box = Q.QComboBox()
    for label, value in choices:
        box.addItem(label, value)
    box.setToolTip(tip)
    row.addWidget(box)
    return box


def _gain_text(value):
    if value >= 1e8:
        return f'{value/1e8:.3g} 亿'
    if value >= 1e4:
        return f'{value/1e4:.3g} 万'
    return f'{value:.4g}'


class MirrorPlayback(Q.QWidget):
    """Owns one clock for the curve cursor, 3D poses and numerical readout."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('mirrorPlayback')
        self.setStyleSheet('''QWidget#mirrorPlayback QComboBox, QWidget#mirrorPlayback QPushButton {
            padding: 4px 5px; min-height: 17px}
            QPushButton#mirrorPlay {background:#007e88;color:white;font-weight:600;padding:5px 11px}
            QPushButton#mirrorPlay:disabled {background:#d7e5ef;color:#607d96}
            QLabel#mirrorStatus {color:#315875; background:#edf5fb; padding:3px 6px}
            QSplitter::handle {background:#c1d8e7}
            QSlider::groove:horizontal {height:5px;border-radius:2px;background:#c8deeb}
            QSlider::sub-page:horizontal {background:#00858e;border-radius:2px}
            QSlider::handle:horizontal {width:13px; margin:-4px 0;border-radius:6px;background:#007e88}''')
        self._result = None
        self.index = None
        self.ms = 0.
        self.gains = (1., 1.)
        self._three = False
        self._live = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self._tick)
        layout = Q.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        row = Q.QHBoxLayout()
        row.setSpacing(5)
        layout.addLayout(row)
        self.mirror = _combo(row, [('五镜同轴', 0)] + [
            (f'M{i} · 六轴' if i != 5 else 'M5 · 固定', i) for i in range(1, 7)],
            '五镜同轴逐行比较同一自由度。选一面镜查看三平移和三转角。方案⑤另有 16 路变形镜指令。')
        self.axis = _combo(row, [(f'{ax} / ' + ('nm' if j < 3 else 'µrad'), j)
                                 for j, ax in enumerate(_AXES)], '对比五面镜的同一自由度。每行纵轴独立取量程。')
        self.axis.setCurrentIndex(2)
        self.amplify = _combo(row, [('自动放大', 1.), ('放大减半', .5), ('放大加倍', 2.), ('原比例 1×', 0.)],
                              '仅影响三维显示。按本场全部镜体的最大平移与转角分别选倍率，同类各轴共享。\n'
                              '光轴方向掩模至晶圆间距为 1477.2 mm。原比例下通常看不出纳米级动作。')
        self.rays = Q.QCheckBox('光路')
        self.rays.setToolTip('金线是零位的参考光路，未按放大后的位姿重新追迹。虚线轮廓表示镜体零位。')
        self.rays.setChecked(True)
        row.addWidget(self.rays)
        self.home = _button(row, '复位', lambda: self.scene.reset_view(), '复位旋转、平移和缩放。双击空白处也可复位。')
        self.side = _button(row, '侧视', lambda: self.scene.reset_view(True), '沿 −X 看 YZ 平面的六次反射')
        row.addStretch()
        self.export = _button(row, '指令 CSV', self._export, '导出当前场、当前分量的全部通道和绝对时间，原始采样点不作显示放大。')
        self.splitter = Q.QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)
        self.scene = MirrorScene()
        self.curves = MirrorCurves()
        self.curves.setToolTip('拖动金色时间线查看当前值。双击某行切换到这面镜的六轴曲线。\n各行单独定标，比较幅值请看刻度和读数。')
        self.splitter.addWidget(self.scene)
        self.splitter.addWidget(self.curves)
        self.splitter.setSizes([390, 565])
        layout.addWidget(self.splitter, 1)
        self.info = Q.QLabel()
        self.info.setObjectName('mirrorStatus')
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.PlainText)
        self.info.setToolTip('曲线、指令文件和读数均为模型规划值。倍率只应用于镜体几何，平移与旋转分别标度。\n'
                             '三维布局参考 CN114217512B 表 3、4 及图 3。镜坯、装配与运动轴为示意。')
        layout.addWidget(self.info)
        controls = Q.QHBoxLayout()
        controls.setSpacing(5)
        layout.insertLayout(1, controls)
        self.play = _button(controls, '播放', self.toggle, '按选定速度播放当前场的匀速扫描段，拖动曲线或滑块可暂停定位。')
        self.play.setObjectName('mirrorPlay')
        self.prev = _button(controls, '上帧', lambda: self.step(-1), '上一采样点')
        self.next = _button(controls, '下帧', lambda: self.step(1), '下一采样点')
        self.speed = _combo(controls, [('1/200 ×', .005), ('1/100 ×', .01), ('1/50 ×', .02),
                                      ('1/10 ×', .1), ('实时 1×', 1.)], '播放速度相对实际扫描时间。例如 1/100 × 把 79 ms 扫描放慢到 7.9 s。')
        self.speed.setCurrentIndex(1)
        self.slider = Q.QSlider(Qt.Horizontal)
        self.slider.setAccessibleName('镜组回放时间')
        self.slider.setRange(0, 100000)
        self.slider.setMinimumWidth(78)
        controls.addWidget(self.slider, 1)
        self.clock = Q.QLabel()
        self.clock.setMinimumWidth(self.clock.fontMetrics().horizontalAdvance('00000.000 ms  ·  Y +00.00 mm'))
        self.clock.setAlignment(Qt.AlignCenter)
        self.clock.setToolTip('从整片扫描开始计算的绝对时间，以及当前场内的扫描位置 Y。场间转场不在本段内。')
        controls.addWidget(self.clock)
        self.loop = Q.QCheckBox('循环')
        self.loop.setToolTip('循环播放当前场的匀速段。切换场号可检查其他场。')
        controls.addWidget(self.loop)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self._slide)
        self.curves.seek.connect(self.seek)
        self.curves.choose.connect(self.choose)
        self.scene.choose.connect(self.choose)
        self.mirror.currentIndexChanged.connect(self._select)
        self.axis.currentIndexChanged.connect(self._select)
        self.amplify.currentIndexChanged.connect(self._scale)
        self.rays.toggled.connect(self._rays)
        self.speed.currentIndexChanged.connect(self._anchor)
        self._set_mode(False)

    def _rays(self, visible):
        self.scene.rays = visible
        self.scene.update()

    def _set_mode(self, three):
        self._three = three
        for w in (self.scene, self.amplify, self.rays, self.home, self.side):
            w.setVisible(three)

    def clear(self):
        self.pause()
        self._result = self.index = None
        self._live = False
        self.export.setEnabled(False)
        self.hide()

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)

    def load(self, result, index, component, three):
        same = self._result is result and self.index == index
        if not same:
            self.pause()
        self._set_mode(three)
        self._result = result
        self.export.setEnabled(True)
        self.index, self.component = index, component
        self.times, self.values = build_series(result, index, component)
        if not same:
            self.ms = self.times[0]
        self._live = bool(np.any(self.values != self.values[0]))
        self.play.setEnabled(self._live)
        self.play.setToolTip('按选定速度回放本场扫描段。' if self._live else '本分量在当前场内保持不变。')
        if not self._live:
            self.pause()
        with QSignalBlocker(self.mirror):
            dm = self.mirror.findData(-1)
            if result['scheme'] == '4' and dm == -1:
                self.mirror.addItem('DM · 16 路', -1)
            elif result['scheme'] != '4' and dm != -1:
                if self.mirror.currentData() == -1:
                    self.mirror.setCurrentIndex(0)
                self.mirror.removeItem(dm)
        self._select()
        self._scale()
        self.show()

    def choose(self, mirror):
        self.mirror.setCurrentIndex(self.mirror.findData(mirror))

    def _select(self):
        if self._result is None:
            return
        mirror = self.mirror.currentData()
        self.axis.setVisible(mirror == 0)
        self.curves.set_data(self.times, self.values, mirror, self.axis.currentData())
        self._show_time(self.ms)
        self._describe()

    def _scale(self):
        if self._result is not None:
            self.gains = display_gains(self.values, self.amplify.currentData())
            self._show_time(self.ms)
            self._describe()

    def _describe(self):
        parts = []
        if self._three:
            tr, rot = self.gains
            parts.append(f'三维示意   平移 ×{_gain_text(tr)}   转角 ×{_gain_text(rot)}')
        if self._result['etc'] is None:
            parts.append('未调镜。选④或⑤重新规划可看动态指令。')
        elif self.mirror.currentData() == 5:
            parts.append('M5 为固定参考，六轴均为零。')
        elif self.mirror.currentData() == -1:
            parts.append('DM 为单位指令，未映射为六镜刚体运动。')
        elif not self._live:
            parts.append('当前分量恒定。选④或⑤并查看动态增量可检查扫描中调镜。' if self._result['scheme']=='2'
                         else '当前分量恒定，时间轴仍可逐点查看。')
        else:
            parts.append('点击镜号看六轴，双击镜体放大。' if self._three else '双击镜号看六轴，拖动曲线定位。')
        parts.append('各行量程独立')
        self.info.setText('  ·  '.join(t.rstrip('。') for t in parts))

    def _show_time(self, ms):
        self.ms = float(np.clip(ms, self.times[0], self.times[-1]))
        with QSignalBlocker(self.slider):
            f = (self.ms-self.times[0])/(self.times[-1]-self.times[0]) if len(self.times) > 1 else 0.
            self.slider.setValue(round(f*self.slider.maximum()))
        self.curves.set_time(self.ms)
        if self._three:
            self.scene.set_sample(sample_at(self.times, self.values, self.ms), self.gains, self.mirror.currentData())
        y = np.interp(self.ms, self.times, self._result['trajectory'][self.index][:, 1])
        self.clock.setText(f'{self.ms:.3f} ms  ·  Y {y:+.2f} mm')
        self.prev.setEnabled(bool(self.ms > self.times[0]))
        self.next.setEnabled(bool(self.ms < self.times[-1]))

    def _slide(self, value):
        if self._result is not None:
            self.seek(self.times[0]+(self.times[-1]-self.times[0])*value/self.slider.maximum())

    def step(self, direction):
        if self._result is None:
            return
        ix = self.times.searchsorted(self.ms, side='right' if direction > 0 else 'left')
        if direction < 0:
            ix -= 1
        self.seek(self.times[int(np.clip(ix, 0, len(self.times)-1))])

    def seek(self, ms):
        # A mouse release may still arrive after the scan settings invalidate a result.
        if self._result is None:
            return
        self.pause()
        self._show_time(ms)

    def _anchor(self):
        self._start, self._from = monotonic(), self.ms

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self._live and self._result is not None:
            if self.ms >= self.times[-1]:
                self._show_time(self.times[0])
            self._anchor()
            self.play.setText('暂停')
            self.timer.start()

    def pause(self):
        self.timer.stop()
        self.play.setText('播放')

    def _tick(self):
        if self._result is None or not self.timer.isActive():
            return
        ms = self._from + (monotonic()-self._start)*1000*self.speed.currentData()
        if ms >= self.times[-1]:
            if self.loop.isChecked():
                ms = self.times[0] + (ms-self.times[0]) % (self.times[-1]-self.times[0])
            else:
                ms = self.times[-1]
                self.pause()
        self._show_time(ms)

    def _export(self):
        if self._result is None:
            return
        self.pause()
        filename = f'ETC_field{self.index+1:03d}_{self.component}.csv'
        name, _ = Q.QFileDialog.getSaveFileName(self, '导出本场全部镜组指令', filename, 'CSV (*.csv)')
        if name:
            try:
                save_csv(Path(name), self.times, self.values, self.component)
            except OSError as exc:
                Q.QMessageBox.warning(self, '指令导出失败', str(exc))
