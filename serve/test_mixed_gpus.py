"""serve/mixed_gpus.py: the two-GPU mode's config switch (on by itself where found), its arguments, and its fallback to one GPU."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mixed_gpus as MG  # noqa: E402

CFG = {"exe": "/x/build-hip/maya-ds4", "backend": "hip", "args": ["--pack", "/p"]}


class Base:
    """A stand-in for StrataEngine: records the command it was started with."""

    def __init__(self, exe, args, cwd=None, log=None, env=None):
        self.spawn = (exe, list(args), cwd, log, env)
        self.started = self.spawn

    def alive(self):
        return True


class TestMixedGpus(unittest.TestCase):
    def test_auto_where_found(self):
        real = (MG.nvidia_listed, MG.windows, MG.Path.is_file, MG.AUTO)
        try:
            MG.Path.is_file = lambda self: True
            MG.windows = lambda: False
            MG.nvidia_listed = lambda: False   # (no NVIDIA card: as before)
            self.assertIsNone(MG.config_of(dict(CFG)))
            MG.nvidia_listed = lambda: True    # (a card and a CUDA build: on by itself where AUTO)
            MG.AUTO = False
            self.assertIsNone(MG.config_of(dict(CFG)))   # (AUTO False: only said)
            MG.AUTO = True
            self.assertEqual(MG.config_of(dict(CFG))["layers"], "auto")
            self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=False)))   # (switched off)
            self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=6))["layers"], 6)
            self.assertIsNone(MG.config_of(dict(CFG, backend="cuda")))
            MG.windows = lambda: True           # (Windows: cross-vendor is enabled too)
            self.assertEqual(MG.config_of(dict(CFG))["layers"], "auto")
            self.assertIsNone(MG.why_not(dict(CFG)))
            # still falls back when the partner build is missing
            MG.Path.is_file = lambda self: False
            self.assertIsNone(MG.config_of(dict(CFG)))
            self.assertIn("no CUDA build", MG.why_not(dict(CFG)))
        finally:
            MG.nvidia_listed, MG.windows, MG.Path.is_file, MG.AUTO = real

    def test_off_when_not_found(self):
        real = MG.nvidia_listed
        try:
            MG.nvidia_listed = lambda: False
            self.assertIsNone(MG.config_of(dict(CFG)))
        finally:
            MG.nvidia_listed = real
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=False)))

    def test_on_and_layers(self):
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["layers"], "auto")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=8))["layers"], 8)
        self.assertTrue(MG.config_of(dict(CFG, mixed_gpus=True))["exe"].endswith(os.path.join("build-cuda", "maya-ds4")))

    def test_mode(self):
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["mode"], MG.MODE)
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="helper"))["mode"], "helper")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="split"))["mode"], "split")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="x"))["mode"], MG.MODE)
        # the helper's experts (hot: the most-routed; cold: the ones the AMD GPU's VRAM does not hold) and its CPUs
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["experts"], "hot")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_experts="cold"))["experts"], "cold")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_experts="x"))["experts"], "hot")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["cpus"], [])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus="14,15,30-31"))["cpus"], [14, 15, 30, 31])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus=[3, 2]))["cpus"], [2, 3])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus="a"))["cpus"], [])

    def test_only_hip_deepseek(self):
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=True, backend="cuda")))
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=True, exe="/x/build/maya")))

    def test_flags(self):
        a = ["--pack", "/p", "--ablate", "d.gguf", "--ablate-default", "off", "--threads", "off"]
        self.assertEqual(MG.set_flag(MG.strip_flags(a, MG.ABLATE_FLAGS), "--threads", "on"),
                         ["--pack", "/p", "--threads", "on"])
        self.assertEqual(MG.set_flag(["--prefill-chunk", "2048"], "--prefill-chunk", "4096", keep=True),
                         ["--prefill-chunk", "2048"])

    def test_no_cuda_build_runs_one_gpu(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-hip/maya-ds4", ["--pack", "/p"], mixed={"layers": "auto", "exe": "/nope/maya-ds4", "gpu": 0})
        self.assertEqual(e.started[0], "/x/build-hip/maya-ds4")   # the AMD GPU alone, its own command
        self.assertFalse(e.mixed_on)
        self.assertIn("no CUDA build", e.mixed_off)

    def test_parallel_runs_one_gpu(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-hip/maya-ds4", ["--pack", "/p", "--parallel", "2"],
                mixed={"layers": "auto", "exe": sys.executable, "gpu": 0})
        self.assertFalse(e.mixed_on)
        self.assertIn("--parallel", e.mixed_off)

    def test_nemochonk_cuda_and_hip_both_directions(self):
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        nc_sycl = {"exe": "/x/build-sycl/maya-nemochonk", "backend": "sycl", "args": ["--model", "/m.gguf"]}

        real = (MG.nvidia_listed, MG.amd_listed, MG.windows, MG.Path.is_file, MG.AUTO)
        try:
            MG.Path.is_file = lambda self: True
            MG.windows = lambda: False
            MG.AUTO = True

            # HIP lead + NVIDIA CUDA helper
            MG.nvidia_listed = lambda: True
            MG.amd_listed = lambda: False
            m1 = MG.config_of(dict(nc_hip))
            self.assertIsNotNone(m1)
            self.assertEqual(m1["engine"], "maya-nemochonk")
            self.assertEqual(m1["lead_backend"], "hip")
            self.assertEqual(m1["helper_backend"], "cuda")
            self.assertEqual(m1["mode"], "helper")
            self.assertEqual(m1["experts"], "auto")
            self.assertTrue(m1["exe"].endswith(os.path.join("build-cuda", "maya-nemochonk")))
            self.assertIsNone(MG.why_not(dict(nc_hip)))

            # CUDA lead + AMD HIP helper
            MG.nvidia_listed = lambda: False
            MG.amd_listed = lambda: True
            m2 = MG.config_of(dict(nc_cuda))
            self.assertIsNotNone(m2)
            self.assertEqual(m2["engine"], "maya-nemochonk")
            self.assertEqual(m2["lead_backend"], "cuda")
            self.assertEqual(m2["helper_backend"], "hip")
            self.assertEqual(m2["mode"], "helper")
            self.assertEqual(m2["experts"], "auto")
            self.assertTrue(m2["exe"].endswith(os.path.join("build-hip", "maya-nemochonk")))
            self.assertIsNone(MG.why_not(dict(nc_cuda)))

            # Expert placement mode override (cold / hot / invalid -> auto)
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="cold"))["experts"], "cold")
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="hot"))["experts"], "hot")
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="bogus"))["experts"], "auto")

            # Explicit mixed_gpus=False disables auto
            self.assertIsNone(MG.config_of(dict(nc_cuda, mixed_gpus=False)))

            # SYCL is NOT enabled (CUDA + AMD only)
            self.assertIsNone(MG.config_of(dict(nc_sycl, mixed_gpus=True)))
            self.assertIsNotNone(MG.why_not(dict(nc_sycl)))

            # run_env_clean strips stale NC_RHELPER vars
            cleaned = MG.run_env_clean({"MAYA_NC_RHELPER": "old", "MAYA_NC_RHELPER_SERVE": "old2",
                                        "MAYA_NC_RHELPER_MODE": "cold", "KEEP_ME": "1"})
            self.assertEqual(cleaned, {"KEEP_ME": "1"})
        finally:
            MG.nvidia_listed, MG.amd_listed, MG.windows, MG.Path.is_file, MG.AUTO = real

    def test_nemochonk_missing_helper_falls_back(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-cuda/maya-nemochonk", ["--model", "/m.gguf"],
                mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                       "layers": "auto", "exe": "/nope/maya-nemochonk", "gpu": 0, "mode": "helper", "experts": "auto"})
        self.assertEqual(e.started[0], "/x/build-cuda/maya-nemochonk")
        self.assertFalse(e.mixed_on)
        self.assertIn("no HIP build", e.mixed_off)

    def test_nemochonk_helper_env_mixed_gpu_nonzero(self):
        launched = []

        class FakeProc:
            pid = 42424

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kw):
            launched.append((list(cmd), dict(kw.get("env") or {}), dict(kw)))
            return FakeProc()

        class BaseWithInfo(Base):
            def __init__(self, exe, args, cwd=None, log=None, env=None):
                super().__init__(exe, args, cwd, log, env)
                self.info = {}

            def close(self):
                pass

        cls = MG.engine_class(BaseWithInfo, lambda pid: None)
        real = (MG.subprocess.Popen, MG.Path.is_file, MG.windows)
        try:
            MG.subprocess.Popen = fake_popen
            MG.Path.is_file = lambda self: True
            parent_env = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

            # Linux: HIP helper sets only ROCR_VISIBLE_DEVICES=1 (never HIP_VISIBLE_DEVICES)
            MG.windows = lambda: False
            e = cls("/x/build-cuda/maya-nemochonk", ["--model", "/m.gguf"], env=parent_env,
                    mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                           "layers": "auto", "exe": "/x/build-hip/maya-nemochonk", "gpu": 1,
                           "mode": "helper", "experts": "cold"})
            self.assertTrue(e.mixed_on)
            self.assertEqual(len(launched), 1)
            hcmd, henv, hkw = launched[0]
            self.assertEqual(henv.get("ROCR_VISIBLE_DEVICES"), "1")
            self.assertNotIn("HIP_VISIBLE_DEVICES", henv)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", henv)
            self.assertEqual(hcmd[hcmd.index("--gpus") + 1], "0")
            shm_name = hcmd[hcmd.index("--rhelper-serve") + 1]
            self.assertEqual(e.started[4].get("MAYA_NC_RHELPER"), shm_name)
            self.assertIsNotNone(hkw.get("preexec_fn"))
            e.close()

            # Windows: HIP helper must set HIP_VISIBLE_DEVICES=1 and drop ROCR/CUDA vars (ROCR is ignored there)
            MG.windows = lambda: True
            e_win = cls("/x/build-cuda/maya-nemochonk.exe", ["--model", "/m.gguf"], env=parent_env,
                        mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                               "layers": "auto", "exe": "/x/build-hip/maya-nemochonk.exe", "gpu": 1,
                               "mode": "helper", "experts": "cold"})
            self.assertTrue(e_win.mixed_on)
            self.assertEqual(len(launched), 2)
            hcmd2, henv2, hkw2 = launched[1]
            self.assertEqual(henv2.get("HIP_VISIBLE_DEVICES"), "1")
            self.assertNotIn("ROCR_VISIBLE_DEVICES", henv2)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", henv2)
            self.assertEqual(hcmd2[hcmd2.index("--gpus") + 1], "0")
            self.assertIsNone(hkw2.get("preexec_fn"))
            e_win.close()

            # CUDA helper with mixed_gpu=2: sets CUDA_VISIBLE_DEVICES=2 and drops both HIP/ROCR vars (both OSes)
            MG.windows = lambda: False
            e2 = cls("/x/build-hip/maya-nemochonk", ["--model", "/m.gguf"], env=parent_env,
                     mixed={"engine": "maya-nemochonk", "lead_backend": "hip", "helper_backend": "cuda",
                            "layers": "auto", "exe": "/x/build-cuda/maya-nemochonk", "gpu": 2,
                            "mode": "helper", "experts": "hot"})
            self.assertTrue(e2.mixed_on)
            self.assertEqual(len(launched), 3)
            _, henv3, _ = launched[2]
            self.assertEqual(henv3.get("CUDA_VISIBLE_DEVICES"), "2")
            self.assertEqual(henv3.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
            self.assertNotIn("HIP_VISIBLE_DEVICES", henv3)
            self.assertNotIn("ROCR_VISIBLE_DEVICES", henv3)
            e2.close()
        finally:
            MG.subprocess.Popen, MG.Path.is_file, MG.windows = real

    def test_windows_amd_igpu_skip_and_default_gpu(self):
        import setup as S
        nc_cuda = {"exe": "/x/build/maya-nemochonk.exe", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk.exe", "backend": "hip", "args": ["--model", "/m.gguf"]}
        amd = [{"index": 0, "arch": "gfx1036", "name": "AMD Radeon(TM) Graphics", "vram_gb": 1.0, "vendor": "amd"},
               {"index": 1, "arch": "gfx1201", "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "vendor": "amd"}]
        real = (MG.windows, MG.Path.is_file, MG._find_hip_info)
        try:
            MG.windows = lambda: True
            MG.Path.is_file = lambda self: True
            MG._find_hip_info = lambda: "C:/ROCm/bin/hipInfo.exe"
            with mock.patch.object(S, "amd_gpus", return_value=amd) as m_amd:
                self.assertEqual(MG.amd_gpu_indices(), [1])
                m_amd.assert_called_once_with("C:/ROCm/bin/hipInfo.exe")
            self.assertTrue(MG.amd_listed())
            # CUDA lead (NemoChonk): HIP helper defaults to the supported discrete AMD GPU (1), not 0
            m = MG.config_of(dict(nc_cuda))
            self.assertIsNotNone(m)
            self.assertEqual(m["helper_backend"], "hip")
            self.assertEqual(m["gpu"], 1)
            # Explicit mixed_gpu is honored
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_gpu=3))["gpu"], 3)
            # HIP lead (CUDA helper) keeps GPU 0
            self.assertEqual(MG.config_of(dict(nc_hip, mixed_gpus=True))["gpu"], 0)
            # Fallback to Windows adapters when hipInfo gives nothing; still filters the iGPU out
            with mock.patch.object(S, "amd_gpus", return_value=[]), \
                 mock.patch.object(S, "windows_amd_adapters", return_value=amd):
                self.assertEqual(MG.amd_gpu_indices(), [1])
            # Errors degrade gracefully to []
            with mock.patch.object(S, "amd_gpus", side_effect=OSError("boom")):
                self.assertEqual(MG.amd_gpu_indices(), [])
        finally:
            MG.windows, MG.Path.is_file, MG._find_hip_info = real

    def test_prepend_partner_lib_dirs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe_dir = root / "build-hip"
            lib1 = root / "rocm" / "bin"
            lib2 = root / "rocm" / "lib"
            for d in (exe_dir, lib1, lib2):
                d.mkdir(parents=True)
            exe = exe_dir / "maya-nemochonk.exe"
            exe.write_bytes(b"")
            (exe_dir / "MAYA-BUILD.json").write_text(
                json.dumps({"lib_dirs": [str(lib1), str(lib2), str(lib1)]}), encoding="utf-8")
            real = MG.windows
            try:
                MG.windows = lambda: True
                base = {"PATH": os.pathsep.join([str(lib2), r"C:\Windows"])}
                out = MG._prepend_partner_lib_dirs(base, str(exe))
                parts = out["PATH"].split(os.pathsep)
                self.assertEqual(parts[0], str(lib1))
                self.assertEqual(parts[1], str(lib2))
                self.assertEqual(parts[2], str(exe_dir))
                self.assertEqual(len(parts), len(set(parts)))
                self.assertNotIn("LD_LIBRARY_PATH", out)
                self.assertEqual(base["PATH"], os.pathsep.join([str(lib2), r"C:\Windows"]))   # input not mutated

                # Windows env may spell it "Path": match case-insensitively and never lose existing entries
                mixed = {"Path": os.pathsep.join([str(lib2), r"C:\Windows"])}
                out_mixed = MG._prepend_partner_lib_dirs(mixed, str(exe))
                pkeys = [k for k in out_mixed if k.upper() == "PATH"]
                self.assertEqual(pkeys, ["Path"])
                mparts = out_mixed["Path"].split(os.pathsep)
                self.assertEqual(mparts[:3], [str(lib1), str(lib2), str(exe_dir)])
                self.assertIn(r"C:\Windows", mparts)

                # both variants present: merged into one key, preserving entries from both
                both = {"PATH": str(lib1), "Path": os.pathsep.join([str(lib2), r"C:\Windows"])}
                out_both = MG._prepend_partner_lib_dirs(both, str(exe))
                bkeys = [k for k in out_both if k.upper() == "PATH"]
                self.assertEqual(len(bkeys), 1)
                bparts = out_both[bkeys[0]].split(os.pathsep)
                self.assertEqual(bparts[:3], [str(lib1), str(lib2), str(exe_dir)])
                self.assertIn(r"C:\Windows", bparts)

                MG.windows = lambda: False
                out_lin = MG._prepend_partner_lib_dirs({"LD_LIBRARY_PATH": "/opt/lib"}, str(exe))
                lparts = out_lin["LD_LIBRARY_PATH"].split(os.pathsep)
                self.assertEqual(lparts[:3], [str(lib1), str(lib2), str(exe_dir)])
                self.assertIn("/opt/lib", lparts)
                self.assertNotIn("PATH", out_lin)
            finally:
                MG.windows = real

    def test_partner_exe_falls_back_to_build_cuda_stamp_with_nvcc_only(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-hip").mkdir()
            (root / "build").mkdir()
            exe_name = "maya-nemochonk.exe"
            (root / "build-hip" / exe_name).write_bytes(b"")
            alt = root / "build" / exe_name
            alt.write_bytes(b"")
            (root / "build" / "MAYA-BUILD.json").write_text(
                json.dumps({"nvcc": "C:/CUDA/bin/nvcc.exe", "archs": [89]}), encoding="utf-8")
            cfg = {"exe": str(root / "build-hip" / exe_name), "backend": "hip",
                   "args": ["--model", "/m.gguf"]}
            self.assertEqual(MG.helper_exe(cfg), str(alt))
            self.assertEqual(MG.cuda_exe(cfg), str(alt))
            # no nvcc and no backend key: not a CUDA stamp, no fallback
            (root / "build" / "MAYA-BUILD.json").write_text(json.dumps({"archs": [89]}), encoding="utf-8")
            self.assertEqual(MG.helper_exe(cfg), str(root / "build-cuda" / exe_name))

    def test_windows_popen_preexec_none_deepseek_helper(self):
        launched = []

        class FakeProc:
            pid = 5150

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kw):
            launched.append(dict(kw))
            return FakeProc()

        class BaseWithInfo(Base):
            def __init__(self, exe, args, cwd=None, log=None, env=None):
                super().__init__(exe, args, cwd, log, env)
                self.info = {}

            def close(self):
                pass

        cls = MG.engine_class(BaseWithInfo, lambda pid: None)
        real = (MG.subprocess.Popen, MG.Path.is_file, MG.windows, MG._attach_kill_job, MG._set_win_affinity)
        try:
            MG.subprocess.Popen = fake_popen
            MG.Path.is_file = lambda self: True
            MG.windows = lambda: True
            MG._attach_kill_job = lambda p: True
            aff = []
            MG._set_win_affinity = lambda p, cpus: aff.append(list(cpus)) or True
            e = cls("/x/build-hip/maya-ds4", ["--pack", "/p"], env={"PATH": "C:/Windows"},
                    mixed={"layers": "auto", "exe": "/x/build-cuda/maya-ds4", "gpu": 0, "mode": "helper",
                           "experts": "hot", "cpus": [2, 3]})
            self.assertTrue(e.mixed_on)
            self.assertEqual(len(launched), 1)
            self.assertIsNone(launched[0].get("preexec_fn"))
            self.assertEqual(aff, [[2, 3]])
            e.close()
        finally:
            (MG.subprocess.Popen, MG.Path.is_file, MG.windows, MG._attach_kill_job, MG._set_win_affinity) = real

    def test_nemochonk_explicit_off_skips_autodetect_both_vendors(self):
        """Explicit mixed_gpus=False / 'off' must short-circuit BEFORE auto_found for both CUDA and HIP leads."""
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        probed = []
        real = (MG.auto_found, MG.nvidia_listed, MG.amd_listed)
        try:
            MG.auto_found = lambda cfg: probed.append(cfg.get("backend")) or True
            MG.nvidia_listed = lambda: probed.append("nvidia") or True
            MG.amd_listed = lambda: probed.append("amd") or True
            for cfg in (nc_hip, nc_cuda):
                for off_val in (False, 0, "off", "false", "0", ""):
                    self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=off_val)))
            self.assertEqual(probed, [], "explicit off must not invoke auto_found / vendor probes")
        finally:
            MG.auto_found, MG.nvidia_listed, MG.amd_listed = real

    def test_stale_managed_partner_skip_preserves_custom_exe_and_preference(self):
        """MAYA_MIXED_SKIP_MANAGED=1 skips stale managed partner binary for this launch
        (both auto and explicit on, both vendors) while preserving custom mixed_exe."""
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        real = (MG.windows, MG.nvidia_listed, MG.amd_listed, MG.Path.is_file, MG.AUTO)
        old_env = os.environ.get("MAYA_MIXED_SKIP_MANAGED")
        try:
            MG.windows = lambda: False
            MG.nvidia_listed = lambda: True
            MG.amd_listed = lambda: True
            MG.Path.is_file = lambda self: True
            MG.AUTO = True
            os.environ["MAYA_MIXED_SKIP_MANAGED"] = "1"
            for cfg in (nc_hip, nc_cuda):
                # Auto selection must skip stale managed binary
                self.assertFalse(MG.auto_found(cfg))
                self.assertIsNone(MG.config_of(dict(cfg)))
                # Explicit mixed_gpus=True must also skip stale managed binary for this launch
                self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=True)))
                # Custom mixed_exe must NOT be skipped by managed refresh failure
                custom = dict(cfg, mixed_gpus=True, mixed_exe="/custom/bin/maya-nemochonk")
                got = MG.config_of(custom)
                self.assertIsNotNone(got)
                self.assertEqual(got["exe"], "/custom/bin/maya-nemochonk")
        finally:
            if old_env is None:
                os.environ.pop("MAYA_MIXED_SKIP_MANAGED", None)
            else:
                os.environ["MAYA_MIXED_SKIP_MANAGED"] = old_env
            MG.windows, MG.nvidia_listed, MG.amd_listed, MG.Path.is_file, MG.AUTO = real

    def test_failed_discovery_with_stale_managed_binary_skips_in_real_launch_env(self):
        """Empty, raising, and unrecognised discovery results on both CUDA and HIP leads
        cause maya.server_command() to return MAYA_MIXED_SKIP_MANAGED=1 when the managed partner
        binary is stale, and passing that real env into MG.config_of / MG.auto_found skips the
        old binary for both explicit-on and auto selection even when the server probe succeeds."""
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        import maya

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-cuda").mkdir()
            (root / "build-hip").mkdir()
            cuda_exe = root / "build-cuda" / "maya-nemochonk"
            hip_exe = root / "build-hip" / "maya-nemochonk"
            cuda_exe.write_bytes(b"#!/bin/sh\n")
            hip_exe.write_bytes(b"#!/bin/sh\n")
            tok_dir = root / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("", encoding="utf-8")
            (root / "m.gguf").write_bytes(b"GGUF")

            for lead_be, lead_exe, partner_dir in (
                ("cuda", cuda_exe, "build-hip"),
                ("hip", hip_exe, "build-cuda"),
            ):
                stamp = root / f"build-{lead_be}" / "MAYA-BUILD.json"
                stamp.write_text(
                    json.dumps({"src": "cur-src", "archs": ["gfx1151"] if lead_be == "hip" else [86],
                                "rocm": "/opt/rocm", "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                (root / partner_dir / "MAYA-BUILD.json").write_text(
                    json.dumps({"src": "old-src", "archs": ["gfx1151"] if partner_dir == "build-hip" else [86],
                                "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                disc_cases = (
                    ("empty", lambda: []),
                    ("raising", mock.Mock(side_effect=OSError("discovery crashed"))),
                    ("unrecognised", lambda _be=lead_be: (
                        [{"index": 0, "arch": "gfx9999", "name": "UnlistedAMD", "vram_gb": 16.0}]
                        if _be == "cuda"
                        else [{"index": 0, "arch": 30, "name": "TooOldNV", "vram_gb": 4.0}]
                    )),
                )
                for case_name, disc_fn in disc_cases:
                    for mixed_val in (True, None):
                        cfg_p = root / f"cfg-{lead_be}-{case_name}-{mixed_val}.json"
                        cfg = {
                            "exe": str(lead_exe),
                            "backend": lead_be,
                            "gpu": [0],
                            "tokenizer": str(tok_dir),
                            "chat_template": str(tok_dir / "chat_template.jinja"),
                            "args": ["--serve", "--model", str(root / "m.gguf")],
                            "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                        }
                        if mixed_val is not None:
                            cfg["mixed_gpus"] = mixed_val
                        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
                        a_start = SimpleNamespace(port=8080, host="127.0.0.1", api_key=None, gpus=None, gpu=None,
                                                  no_start=False, yes=True)
                        with mock.patch.object(maya, "WIN", False), \
                             mock.patch.object(maya, "ROOT", root), \
                             mock.patch.object(maya, "STAMP", stamp), \
                             mock.patch.object(maya, "refresh_engine", lambda c: None), \
                             mock.patch.object(maya, "unattended_start", return_value="yes"), \
                             mock.patch.object(maya, "skip_start_calibrations", lambda *a: None), \
                             mock.patch.object(maya, "add_profile", return_value=False), \
                             mock.patch.object(maya, "stale_tuning", return_value=None), \
                             mock.patch.object(maya, "warn", lambda *a: None), \
                             mock.patch.object(maya, "say", lambda *a: None), \
                             mock.patch.object(maya.S, "UI", None), \
                             mock.patch.object(maya.S, "source_hash", return_value="cur-src"), \
                             mock.patch.object(maya.S, "amd_gpus", side_effect=disc_fn if lead_be == "cuda" else (lambda: [])), \
                             mock.patch.object(maya.S, "gpus", side_effect=disc_fn if lead_be == "hip" else (lambda: [])):
                            _cmd, launch_env, _info = maya.server_command(cfg_p, a_start)

                        self.assertEqual(launch_env.get("MAYA_MIXED_SKIP_MANAGED"), "1", f"{lead_be}/{case_name}/{mixed_val}")
                        with mock.patch.dict("os.environ", launch_env, clear=True), \
                             mock.patch.object(MG, "windows", return_value=False), \
                             mock.patch.object(MG, "AUTO", True), \
                             mock.patch.object(MG, "nvidia_listed", return_value=True), \
                             mock.patch.object(MG, "amd_listed", return_value=True):
                            self.assertFalse(MG.auto_found(cfg))
                            self.assertIsNone(MG.config_of(cfg))
                            # Explicit off stays off and custom mixed_exe stays usable
                            self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=False)))
                            custom = dict(cfg, mixed_gpus=True, mixed_exe="/custom/maya-nemochonk")
                            self.assertEqual(MG.config_of(custom)["exe"], "/custom/maya-nemochonk")


    def test_strata_engine_raises_engine_refused_with_note(self):
        import serve.server as SV

        class FakeProc:
            pid = 424242

            def __init__(self):
                self.stdout = iter(["INFO refused=ssd_offload\n",
                                    "NOTE SSD offload blocked: 12 GB short, use --allow-ssd\n"])

            def poll(self):
                return 0

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        real = SV.subprocess.Popen
        try:
            SV.subprocess.Popen = lambda *a, **kw: FakeProc()
            with self.assertRaises(SV.EngineRefused) as cm:
                SV.StrataEngine("/fake/maya-nemochonk", ["--model", "/m.gguf"])
            self.assertIn("SSD offload blocked: 12 GB short, use --allow-ssd", str(cm.exception))
        finally:
            SV.subprocess.Popen = real
            SV._SPAWNED[:] = [p for p in SV._SPAWNED if getattr(p, "pid", None) != 424242]

    def test_mixed_engine_engine_refused_stops_helper_without_fallback(self):
        from serve.server import EngineRefused
        launched, terminated, calls = [], [], []

        class FakeProc:
            pid = 424243

            def poll(self):
                return None

            def terminate(self):
                terminated.append(self.pid)

            def kill(self):
                terminated.append(("kill", self.pid))

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kw):
            launched.append(list(cmd))
            return FakeProc()

        class BaseRefusing(Base):
            def __init__(self, exe, args, cwd=None, log=None, env=None):
                calls.append((exe, list(args)))
                self.spawn = (exe, list(args), cwd, log, env)
                self.started = self.spawn
                self.info = {"refused": "ssd_offload"}
                raise EngineRefused("SSD offload blocked: use --allow-ssd")

            def close(self):
                pass

        cls = MG.engine_class(BaseRefusing, lambda pid: None)
        real = (MG.subprocess.Popen, MG.Path.is_file, MG._attach_kill_job)
        try:
            MG.subprocess.Popen = fake_popen
            MG.Path.is_file = lambda self: True
            MG._attach_kill_job = lambda p: True
            with self.assertRaises(EngineRefused) as cm:
                cls("/x/build-cuda/maya-nemochonk", ["--model", "/m.gguf"],
                    mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                           "layers": "auto", "exe": "/x/build-hip/maya-nemochonk", "gpu": 1,
                           "mode": "helper", "experts": "auto"})
            self.assertIn("SSD offload blocked", str(cm.exception))
            self.assertEqual(len(launched), 1)          # helper started once
            self.assertTrue(terminated)                 # helper was stopped cleanly
            self.assertEqual(len(calls), 1)             # base.__init__ only once: no single-GPU fallback
        finally:
            MG.subprocess.Popen, MG.Path.is_file, MG._attach_kill_job = real


if __name__ == "__main__":
    unittest.main()
