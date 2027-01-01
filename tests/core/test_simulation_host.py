"""使用真实 spawn 管道，覆盖缓存复用、分块、取消、异常以及重启。"""
import os
import unittest

import numpy as np

from litho.core import simulation_host as host
from litho.core import precision
from litho.imaging import exposure


def _job(x, *, progress, cancel):
    progress(.1, "开始")
    if x is None:
        raise ValueError("bad input")
    if isinstance(x, str):
        import time
        while not cancel():
            time.sleep(.005)
        raise InterruptedError
    return os.getpid(), x


class HostTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        host.shutdown()

    def test_multipacket_and_reuse(self):
        x = np.arange(800000, dtype=np.float64)
        x.flags.writeable = False
        logs = []
        pid, (a, b) = host.run(_job, ((x, np.asfortranarray(x.reshape(2000,400))),),
                               lambda *args: logs.append(args), lambda: False)
        self.assertNotEqual(os.getpid(), pid)
        self.assertEqual([(.1, "开始")], logs)
        self.assertFalse(a.flags.writeable)
        self.assertTrue(b.flags.f_contiguous)
        np.testing.assert_array_equal(x,a)
        np.testing.assert_array_equal(b,x.reshape(b.shape))
        self.assertEqual(host.run(_job,(42,),lambda *_:None,lambda:False), (pid,42))

    def test_cancel_error_and_next_submission(self):
        seen=[]
        with self.assertRaises(InterruptedError):
            host.run(_job,("cancel",),lambda *args:seen.append(args),lambda:bool(seen))
        with self.assertRaisesRegex(RuntimeError,"bad input"):
            host.run(_job,(None,),lambda *_:None,lambda:False)
        self.assertEqual(host.run(_job,(7,),lambda *_:None,lambda:False)[1], 7)

    def test_exposure_and_optimization_equivalence(self):
        c=dict(precision.benchmark(),focus_steps=3,dose_mode="fixed",trace_on=False,
               tmm_on=False,rcwa_order=3,source="custom",source_points=[[0.,0.,1.],[.2,0.,1.]],
               rcwa_workers=2,compute_backend="cpu",opt_verify_top_k=0,opc_on=False,sraf_on=False,
               smo_on=True,smo_mode="locked",smo_steps=2)
        for kind in ("process","opt"):
            local=exposure.calculate(c,kind,lambda *_:None,lambda:False)
            output=host.run(exposure.execute,(c,kind),lambda *_:None,lambda:False)
            for key in ("images","cd","epe","centroid_nm","passed"):
                np.testing.assert_allclose(output["result"][key],local["result"][key],
                                           equal_nan=True,rtol=1e-10,atol=1e-10)
