import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from assemble import read_tensors
from budget import check_budget
from launch import command
from adapter import engram_projection, layout, widths


class ConversionTests(unittest.TestCase):
    def test_payload(self):
        with TemporaryDirectory() as folder:
            cmd = command()
            cmd[0] = sys.executable
            actual = json.loads(subprocess.check_output(cmd,env={**os.environ,"MODE":"unpack"},cwd=folder))
            self.assertEqual(len(actual),192495)
            self.assertTrue(actual == layout())

    def test_projection(self):
        history, hidden, emb = object(), object(), object()
        params = {"capture":{}}
        layer = SimpleNamespace(head_norm=None, kv_proj=True, conv_kernel_size=0,
                                ple_embedding=SimpleNamespace(forward=lambda ids,p: emb if ids is history else None),
                                forward_streams_reference=lambda streams,val,p,cs: (streams,val,p,cs))
        self.assertEqual(engram_projection(layer,hidden,history,params),(hidden,emb,params,None))

    def test_dtype_and_marker(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"real.safetensors"
            data={"mtp.2.confidence_head.proj.weight":torch.ones((1,5376),dtype=torch.bfloat16),
                  "head.mul1":torch.tensor(0x83DCD12D,dtype=torch.uint32).view(torch.int32)}
            save_file(data,path)
            files=dict.fromkeys(data,path)
            want=layout()
            converted=read_tensors(files,list(data),want)
            self.assertEqual(converted["mtp.2.confidence_head.proj.weight"].dtype,torch.float16)
            del converted
            data["head.mul1"].zero_()
            save_file(data,path)
            with self.assertRaises(AssertionError): read_tensors(files,list(data),want)

    def test_integer_widths(self):
        planned=widths()
        self.assertEqual(len(planned),47900)
        for key, value in planned.items():
            if ".ffn.experts." in key and key.startswith("layers."):
                self.assertEqual(value,2 if 18<=int(key.split(".")[1])<=22 else 3)

    def test_budget(self):
        api=SimpleNamespace(list_jobs_hardware=lambda:[SimpleNamespace(name="test",unit_label="minute",unit_cost_micro_usd=183333)])
        with TemporaryDirectory() as folder, patch("budget.LEDGER",Path(folder)/"ledger"):
            check_budget(api,"test",260)
            with self.assertRaises(ValueError):check_budget(api,"test",273)


if __name__=="__main__":
    unittest.main()
