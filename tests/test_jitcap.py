import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jitcap


class JitCapTests(unittest.TestCase):
    def test_preload_labels_an_ordinary_memcpy_as_a_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "copy.c"
            target = work / "copy"
            src.write_text(
                "#include <string.h>\n"
                "static unsigned char src[128], dst[128];\n"
                "int main(void) { src[0] = 42; memcpy(dst, src, sizeof dst); "
                "return dst[0] != 42; }\n"
            )
            subprocess.run(
                ["cc", "-O0", "-fno-builtin", "-o", str(target), str(src)], check=True
            )
            elf = jitcap.parse_elf(target)
            regions = jitcap.rung_preload(target, elf, [("0", [])], work, 64)
            occurrences = [occ for group in regions.values() for occ in group]
            self.assertTrue(occurrences)
            self.assertEqual({occ["source"] for occ in occurrences}, {"memcpy-candidate"})

    def test_main_runs_emu_even_when_preload_captured_a_copy(self):
        def occurrence(data, source):
            return {
                "data": data,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "input": "1",
                "source": source,
                "entry_offset": 0,
            }

        copy = occurrence(b"A" * 64, "memcpy-candidate")
        executed = occurrence(b"B" * 64, "unicorn-exec")
        preload_regions = {f"64-{copy['sha256'][:12]}": [copy]}
        emu_regions = {f"64-{executed['sha256'][:12]}": [executed]}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "target"
            target.write_bytes(b"placeholder")
            out = root / "out"
            argv = ["jitcap.py", "--target", str(target), "--out", str(out), "--inputs", "1"]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(jitcap, "parse_elf", return_value={}),
                mock.patch.object(jitcap, "rung_preload", return_value=preload_regions) as preload,
                mock.patch.object(jitcap, "rung_emu", return_value=emu_regions) as emu,
            ):
                self.assertEqual(jitcap.main(), 0)
            preload.assert_called_once()
            emu.assert_called_once()
            self.assertEqual(len(list(out.glob("candidate-*.bin"))), 2)

    def test_emu_captures_both_epochs_of_a_rewritten_code_page(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            asm = root / "mutate.s"
            target = root / "mutate"
            asm.write_text(
                ".global _start\n"
                ".section .text\n"
                "_start:\n"
                "  mov $9, %rax\n"
                "  xor %rdi, %rdi\n"
                "  mov $4096, %rsi\n"
                "  mov $7, %rdx\n"
                "  mov $0x22, %r10\n"
                "  mov $-1, %r8\n"
                "  xor %r9, %r9\n"
                "  syscall\n"
                "  mov %rax, %r12\n"
                "  lea code_a(%rip), %rsi\n"
                "  mov %r12, %rdi\n"
                "  mov $6, %ecx\n"
                "  rep movsb\n"
                "  call *%r12\n"
                "  cmp $0x539, %eax\n"
                "  jne fail\n"
                "  lea code_b(%rip), %rsi\n"
                "  mov %r12, %rdi\n"
                "  mov $6, %ecx\n"
                "  rep movsb\n"
                "  call *%r12\n"
                "  cmp $42, %eax\n"
                "  jne fail\n"
                "  xor %rdi, %rdi\n"
                "  jmp exit\n"
                "fail:\n"
                "  mov $1, %rdi\n"
                "exit:\n"
                "  mov $60, %rax\n"
                "  syscall\n"
                "code_a: .byte 0xb8, 0x39, 0x05, 0, 0, 0xc3\n"
                "code_b: .byte 0xb8, 42, 0, 0, 0, 0xc3\n"
            )
            subprocess.run(["as", "-o", str(root / "mutate.o"), str(asm)], check=True)
            subprocess.run(
                ["ld", "-static", "-o", str(target), str(root / "mutate.o")], check=True
            )
            elf = jitcap.parse_elf(target)
            regions = jitcap._emu_run(elf, ["1"], "1", 10000)
            occurrences = [occ for group in regions.values() for occ in group]
            starts = {
                occ["data"][occ["entry_offset"]:occ["entry_offset"] + 6]
                for occ in occurrences
                if occ["source"] == "unicorn-exec"
            }
            self.assertIn(bytes([0xB8, 0x39, 0x05, 0, 0, 0xC3]), starts)
            self.assertIn(bytes([0xB8, 42, 0, 0, 0, 0xC3]), starts)


if __name__ == "__main__":
    unittest.main()
