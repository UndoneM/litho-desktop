import main
import litho.core.config as config
import time
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
q=main.app()
w=main.Window()
w.setAttribute(main.Qt.WA_DontShowOnScreen)
w.showMaximized()
# 启动后应保持就绪，直到用户主动点击。
deadline=time.monotonic()+1
while time.monotonic()<deadline:
    q.processEvents()
    assert w.worker is None and w.record is None and w.progress.value()==0
    time.sleep(.01)
assert w.status.text()=='就绪' and w.run.isEnabled() and w.once.isEnabled()
errors=[]
w.error=errors.append
with tempfile.TemporaryDirectory() as d:
    for kind in ('process','opt','single'):
        c=config.defaults()
        c['coeff'][5]=.45
        c['aberration_on']=True
        w.settings.load(config.validate(json.loads(main.dump(c))))
        w.nav.setCurrentIndex(int(kind=='opt'))
        {'process': w.run, 'opt': w.opt, 'single': w.once}[kind].click()
        start=time.time()
        while w.worker:
            q.processEvents()
            time.sleep(.01)
            assert time.time()-start<120
        assert not errors,errors
        assert w.record['kind']==kind
        r=w.record['result']
        for slider in w.sliders:slider.setValue(0)
        assert w.current_focus==r['focus'][0] and w.current_dose==r['dose'][0]
        w.best()
        assert tuple(s.value() for s in w.sliders)==tuple(r['best'])
        dest=Path(d)/kind
        dest.mkdir()
        with patch.object(main.W.QFileDialog,'getExistingDirectory',return_value=str(dest)):w.export()
        assert not errors,errors
        while w.file_task:
            q.processEvents();time.sleep(.005);assert time.time()-start<120
        assert not errors, errors
        folder=next(dest.iterdir())
        for file in folder.glob('*.json'):
            data=json.loads(file.read_text('utf8'))
            if file.name!='optimization.json':config.validate(data)
        assert (folder/'window.csv').stat().st_size>0
        print(kind,w.status.text())
w.close()
