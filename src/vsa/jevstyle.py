"""Run the pinned model-card runtime in a separate Python environment."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock


class JevStyleProcess:
    def __init__(self, python, model_dir, device):
        self.python = python.absolute()
        self.model_dir = model_dir.absolute()
        self.device = device
        self.lock = Lock()
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [str(self.python), "-m", "vsa.jevstyle", str(self.model_dir), self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={
                **os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            },
        )
        try:
            if self._read() != {"ready": True}:
                raise RuntimeError("Unexpected Jev-Style startup message")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Jev-Style worker exited before returning a response")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def decide(self, state, instruction):
        request = json.dumps({"state": state, "instruction": instruction}, ensure_ascii=False, default=str)
        with self.lock:
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            return self._read()

    def __exit__(self, *args):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()


def _load_model(model_dir, device):
    spec = spec_from_file_location("jev_style_decision", model_dir / "jev_style_decision.py")
    runtime = module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    return runtime.JevStyleDecision(model_dir, device=device, dtype="float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("device", choices=["cuda", "cpu"])
    args = parser.parse_args()

    with redirect_stdout(sys.stderr):
        model = _load_model(args.model_dir, args.device)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with redirect_stdout(sys.stderr):
                result = model.decide(request["state"], request["instruction"], qtype="noul")
            response = {"probabilities": result["probabilities"], "input_tokens": result["input_tokens"]}
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
