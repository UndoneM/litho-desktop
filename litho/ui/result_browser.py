"""Desktop-only browsing of completed, immutable process windows.

The worker produces full-precision data only. Thumbnails never enter metrology,
the result cache, exports, photon statistics, or the optimization objective.
"""
from collections import OrderedDict
import threading
import traceback
import numpy as np
from PySide6 import QtCore as C
from scipy.special import expit
import litho.imaging.process as process
import litho.imaging.resist as resist
import litho.optimization.replay_resist as replay_resist


def large(record):
    c = record['c']
    return c['n'] >= 1024 or (c['pattern'] == 'custom' and c['n'] >= 512)


def _immutable(array):
    # Only mark arrays owned by the completed simulation, not the input settings.
    array.flags.writeable = False
    return array


def thumbnails(record, stop):
    result = record['result']
    images = result['images']
    nf, n, _ = images.shape
    width = process._preview_side(nf)
    if not width or n < width or n % width:
        return
    thumbs = np.empty((nf, width, width), np.float32)
    for i, img in enumerate(images):
        if stop():
            raise InterruptedError()
        process._store_preview(thumbs[i], img)
    record['_air_preview'] = thumbs


def preview(record, i, j):
    """Fast visual proxy. A nonlinear response of a block mean is approximate."""
    result = record['result']
    c = record['c']
    optical = record.get('_air_preview')
    field = result.get('latent_preview')
    air = None if optical is None else optical[i]
    if c['stochastic_on']:
        return air, None
    if field is None:
        if air is not None and c['n']==len(air):
            return air, resist.develop(c,air,result['dose'][j])['resist']
        return air, None
    if '_fixed_preview' in result:
        return air, result['_fixed_preview'][i]
    contrast = result.get('_contrast_preview')
    if contrast is None:
        levels = field[i]
    else:
        weight, high = contrast[i]
        levels = np.empty_like(contrast[i])
        np.divide(high, weight, out=levels[0], where=weight>0)
        levels[0][weight==0] = 0
        np.divide(field[i]-high, 1-weight, out=levels[1], where=weight<1)
        levels[1][weight==1] = 0
        np.maximum(levels, 0, out=levels)
    ratio = levels * (float(result['dose'][j])/c['threshold'])
    if not c['resist_on']:
        ratio = (ratio >= 1).astype(np.float32)
    else:
        with np.errstate(divide='ignore', over='ignore'):
            np.log(ratio, out=ratio)
            ratio *= c['contrast']
            expit(ratio, out=ratio)
    if contrast is not None:
        ratio = ratio[0]*weight+ratio[1]*(1-weight)
    return air, ratio


def full_frame(record, key, stop):
    """Develop the selected image. The window already measured deterministic data."""
    i, j = key
    c, result = record['c'], record['result']
    im = result['images'][i]
    dose = float(result['dose'][j])
    metrics = None if c['stochastic_on'] else process.cached_metrics(result, i, j)
    if stop():
        raise InterruptedError()
    dev = replay_resist.develop(c, im, dose, stop)
    if stop():
        raise InterruptedError()
    # In the sweep, dividing a threshold by the dose can straddle a floating
    # point boundary differently from developing at that dose. Remeasure
    # such a frame from its actual latent image instead of showing stale CD.
    if (metrics is not None and len(result['dose']) > 1 and
            not (c['dose_mode']=='auto' and j==len(result['dose'])//2)):
        threshold = dev['threshold']
        tol = max(1., threshold)*1e-12
        for start in range(0,len(im),128):
            if stop():
                raise InterruptedError()
            band = dev['latent'][start:start+128]
            if np.any((band >= threshold-tol) & (band <= threshold+tol)):
                metrics = None
                break
    if metrics is None:
        if c['pattern'] == 'custom' and '_distance_map' in record:
            c = dict(c, _target_distances=record['_distance_map'])
        metrics = process.metrics(c, record['goal'], dev)
    _immutable(dev['resist'])
    return (dev, *metrics)


def prepare(record, stop):
    """Called inside the exposure worker, before publishing a fresh record."""
    if not large(record):
        return
    result = record['result']
    for array in (record['mask'], record['goal'], result['images']):
        _immutable(array)
    if max(result['passed'].shape) > 1:
        thumbnails(record, stop)
    if record['c']['pattern'] == 'custom' and record['c']['stochastic_on']:
        if stop():
            raise InterruptedError()
        goal = record['goal']
        record['_distance_map'] = goal, resist._target_distances(goal)
    best = tuple(result['best'])
    record['_initial_frame'] = best, full_frame(record, best, stop)
    if stop():
        raise InterruptedError()


class _Job(C.QThread):
    def __init__(self, parent, record, key):
        super().__init__(parent)
        self.record, self.key = record, key
        self.stop = threading.Event()
        self.frame = self.error = None

    def run(self):
        try:
            self.frame = full_frame(self.record, self.key, self.stop.is_set)
        except InterruptedError:
            if not self.stop.is_set():
                self.error = '刷新显影结果被中断。'
        except Exception:
            self.error = traceback.format_exc()


class Browser(C.QObject):
    """One active replay, one replaceable request, and a byte-bounded LRU."""
    ready = C.Signal(object, object)
    failed = C.Signal(str)
    idle = C.Signal()
    limit = 576 << 20

    def __init__(self, parent):
        super().__init__(parent)
        self.record = self.job = self.target = None
        self.dragging = False
        self.cache = OrderedDict()
        self.token = None
        self.used = 0
        self.wait = C.QTimer(self, singleShot=True)
        self.wait.timeout.connect(self._launch)

    def bind(self, record):
        self.cancel()
        if record is self.record:
            return
        self.record = record
        self.token = record.setdefault('_browser_id', object()) if record is not None else None
        if record is None:
            self.cache.clear()
            self.used = 0
        if record is not None and '_initial_frame' in record:
            self._store(*record.pop('_initial_frame'))

    def _store(self, key, frame):
        key = (self.token, key)
        size = sum(a.nbytes for a in frame[0].values() if isinstance(a, np.ndarray))
        if key in self.cache:
            self.used -= self.cache.pop(key)[1]
        while self.cache and (self.used + size > self.limit or len(self.cache) >= 8):
            _, (_, old_size) = self.cache.popitem(last=False)
            self.used -= old_size
        if size <= self.limit:
            self.cache[key] = (frame, size)
            self.used += size

    def cancel(self):
        self.wait.stop()
        self.target = None
        self.dragging = False
        if self.job is not None:
            self.job.stop.set()

    def request(self, key, dragging=False):
        """Return an immediate hit, or schedule only the most recent full frame."""
        self.wait.stop()
        self.dragging = dragging
        job = self.job
        if job is not None and (job.key != key or job.record is not self.record):
            job.stop.set()
        token_key = (self.token, key)
        if token_key in self.cache and not dragging:
            self.target = None
            self.cache.move_to_end(token_key)
            return self.cache[token_key][0]
        self.target = key
        if not dragging:
            self.wait.start(32)

    def _launch(self):
        if self.job is not None or self.target is None or self.dragging:
            return
        self.job = _Job(self, self.record, self.target)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _finished(self):
        job, self.job = self.job, None
        key = job.key
        valid = (job.record is self.record and key == self.target
                 and not job.stop.is_set() and not self.dragging)
        job.record = None
        job.deleteLater()
        if valid:
            self.target = None
            self.wait.stop()
            if job.error:
                self.failed.emit(job.error)
            else:
                self._store(key, job.frame)
                self.ready.emit(key, job.frame)
        elif self.target is not None and not self.wait.isActive():
            self._launch()
        if self.job is None:
            self.idle.emit()
