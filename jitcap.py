#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MIN_REGION = 64
MAX_INSNS = 100_000_000

def log(msg: str) -> None:
    print(msg, flush=True)

warn = fail = log

EM_NAMES = {3: "x86", 8: "mips", 40: "arm", 62: "x86-64", 183: "aarch64", 243: "riscv"}

def parse_elf(path: Path) -> dict | None:
    try:
        blob = path.read_bytes()
    except OSError:
        return None
    if blob[:4] != b"\x7fELF":
        return None
    ei_class, ei_data = blob[4], blob[5]
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        return None
    fmt = "<" if ei_data == 1 else ">"
    if ei_class == 2:
        (e_type, e_machine) = struct.unpack_from(fmt + "HH", blob, 16)
        e_entry, e_phoff = struct.unpack_from(fmt + "QQ", blob, 24)
        e_phentsize, e_phnum = struct.unpack_from(fmt + "HH", blob, 54)
        ph_fmt, ph_size = fmt + "IIQQQQQQ", 56
    else:
        (e_type, e_machine) = struct.unpack_from(fmt + "HH", blob, 16)
        (e_entry,) = struct.unpack_from(fmt + "I", blob, 24)
        e_phoff = struct.unpack_from(fmt + "I", blob, 28)[0]
        e_phentsize, e_phnum = struct.unpack_from(fmt + "HH", blob, 42)
        ph_fmt, ph_size = fmt + "IIIIIIII", 32
    segs, interp, dyn, memcpy_import = [], None, False, False
    for i in range(e_phnum):
        ph = blob[e_phoff + i * e_phentsize:][:ph_size]
        if len(ph) < ph_size:
            break
        f = struct.unpack(ph_fmt, ph)
        if ei_class == 2:
            p_type, _fl, p_off, p_vaddr, _pa, p_filesz, p_memsz, _al = f
        else:
            p_type, p_off, p_vaddr, _pa, p_filesz, p_memsz, _fl, _al = f
        if p_type == 1:
            segs.append({"off": p_off, "vaddr": p_vaddr, "data": blob[p_off:p_off + p_filesz],
                         "memsz": p_memsz})
        elif p_type == 3:
            interp = blob[p_off:p_off + p_filesz].split(b"\0")[0].decode("ascii", "replace")
        elif p_type == 2:
            dyn = True
    if dyn:
        try:
            out = subprocess.run(["readelf", "--dyn-syms", "-W", str(path)],
                                 capture_output=True, text=True, timeout=20).stdout
            memcpy_import = "memcpy" in out
        except Exception:
            pass
    phdr_vaddr = 0
    for s in segs:
        if s["off"] <= e_phoff < s["off"] + len(s["data"]):
            phdr_vaddr = s["vaddr"] + (e_phoff - s["off"])
            break
    return {"arch": EM_NAMES.get(e_machine, f"em_{e_machine}"), "e_machine": e_machine,
            "class": ei_class, "le": ei_data == 1, "type": e_type, "entry": e_entry,
            "phentsize": e_phentsize, "phnum": e_phnum, "phdr_vaddr": phdr_vaddr,
            "segs": segs, "interp": interp, "dynamic": dyn or bool(interp),
            "memcpy_import": memcpy_import}

CAPTURE_C = r"""
#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
static int seq = 0;
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    if (n >= THRESHOLD) {
        const char *dir = getenv("DUMP_DIR");
        if (dir) {
            char path[512];
            snprintf(path, sizeof(path), "%s/jit-%03d-%zu.bin", dir, seq++, n);
            long fd = syscall(SYS_openat, AT_FDCWD, path, O_WRONLY|O_CREAT|O_TRUNC, 0600);
            if (fd >= 0) {
                size_t done = 0;
                while (done < n) {
                    long w = syscall(SYS_write, fd, d + done, n - done);
                    if (w <= 0) break;
                    done += (size_t)w;
                }
                syscall(SYS_close, fd);
            }
        }
    }
    return dst;
}
"""

def rung_preload(target: Path, elf: dict, inputs: list[tuple[str, list[str]]], work: Path,
                 min_size: int) -> dict[str, list[dict]]:
    host = os.uname().machine
    arch_ok = {"x86-64": "x86_64", "aarch64": "aarch64"}.get(elf["arch"]) == host
    if not arch_ok:
        log(f"preload skip: arch {elf['arch']} != host {host}")
        return {}
    if not elf["dynamic"] or not elf["memcpy_import"]:
        log("preload skip: static/no-memcpy")
        return {}
    hook = work / "capture.so"
    src = work / "capture.c"
    src.write_text(CAPTURE_C.replace("THRESHOLD", str(min_size)))
    r = subprocess.run(["cc", "-shared", "-fPIC", "-fno-builtin", "-O1", "-o", str(hook),
                        str(src)], capture_output=True, text=True)
    if r.returncode != 0:
        warn("hook compile failed")
        return {}
    log(f"preload: {len(inputs)} inputs")
    regions: dict[str, list[dict]] = {}
    for tag, argv in inputs:
        dumpdir = work / f"run-{tag}"
        dumpdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, LD_PRELOAD=str(hook), DUMP_DIR=str(dumpdir))
        try:
            p = subprocess.run([str(target), *argv], env=env, capture_output=True,
                               text=True, timeout=120)
            x = f" exit={p.returncode}" if p.returncode else ""
            log(f"{tag}:{x} {p.stdout.strip()[:48]}")
        except subprocess.TimeoutExpired:
            warn(f"{tag}: timeout")
            continue
        for f in sorted(dumpdir.glob("jit-*.bin")):
            data = f.read_bytes()
            if len(data) < min_size:
                continue
            h = hashlib.sha256(data).hexdigest()[:12]
            regions.setdefault(f"{len(data)}-{h}", []).append(
                {"input": tag, "size": len(data), "data": data,
                 "sha256": hashlib.sha256(data).hexdigest(),
                 "source": "memcpy-candidate", "entry_offset": 0})
    return regions

PAGE = 0x1000
BASE = 0x400000
STACK, STACK_SZ = 0x7FF000000000, 0x100000
HEAP = 0x10000000

def _uc_setup(elf: dict):
    import unicorn as U
    endian = U.UC_MODE_LITTLE_ENDIAN if elf["le"] else U.UC_MODE_BIG_ENDIAN
    m = {(62, 2): (U.UC_ARCH_X86, U.UC_MODE_64), (3, 1): (U.UC_ARCH_X86, U.UC_MODE_32),
         (40, 2): (U.UC_ARCH_ARM, U.UC_MODE_ARM | endian),
         (183, 2): (U.UC_ARCH_ARM64, endian),
         (243, 2): (U.UC_ARCH_RISCV, U.UC_MODE_RISCV64 | endian),
         (8, 2): (U.UC_ARCH_MIPS, U.UC_MODE_MIPS64 | endian),
         (8, 1): (U.UC_ARCH_MIPS, U.UC_MODE_MIPS32 | endian)}
    a, mode = m.get((elf["e_machine"], elf["class"]), (None, None))
    if a is None:
        return None, None, f"unsupported arch {elf['arch']}"
    try:
        return U, U.Uc(a, mode), None
    except Exception as e:
        return None, None, f"no engine: {e}"

def _emu_run(elf: dict, argv: list[str], tag: str, max_insns: int) -> dict[str, list[dict]]:
    import unicorn as U
    from unicorn import x86_const as X86C
    U_, uc, err = _uc_setup(elf)
    if err:
        warn(f"emu: {err}")
        return {}
    del U_
    versions: dict[int, int] = {}
    epochs: dict[tuple[int, int], dict] = {}
    regions: dict[str, list[dict]] = {}
    state = {"running": True, "fetched": 0, "top": HEAP + 0x100000 - 0x1000, "brk": HEAP}

    def map_span(addr, size):
        start = addr & ~(PAGE - 1)
        end = (addr + max(size, 1) + PAGE - 1) & ~(PAGE - 1)
        for a in range(start, end, PAGE):
            try:
                uc.mem_map(a, PAGE, 7)
            except Exception:
                pass
        return start, end

    load_base = 0 if elf["type"] == 2 else BASE
    lo = min((s["vaddr"] for s in elf["segs"]), default=0)
    hi = max((s["vaddr"] + s["memsz"] for s in elf["segs"]), default=0)
    map_span(load_base + lo, hi - lo + PAGE)
    for s in elf["segs"]:
        uc.mem_write(load_base + s["vaddr"], s["data"])
    map_span(STACK, STACK_SZ)
    map_span(HEAP, 0x100000)

    sp = STACK + STACK_SZ - PAGE
    ptrs = []
    for a in argv:
        b = a.encode() + b"\0"
        sp -= len(b)
        uc.mem_write(sp, b)
        ptrs.append(sp)
    sp &= ~0xF
    words = [len(argv), *ptrs, 0, 0]
    AT = {"AT_PHDR": 3, "AT_PHENT": 4, "AT_PHNUM": 5, "AT_PAGESZ": 6, "AT_ENTRY": 9,
          "AT_UID": 11, "AT_EUID": 12, "AT_GID": 13, "AT_EGID": 14, "AT_SECURE": 23,
          "AT_RANDOM": 25, "AT_CLKTCK": 17, "AT_HWCAP": 16, "AT_NULL": 0}
    rnd = sp - 32
    words += [AT["AT_PHDR"], load_base + elf["phdr_vaddr"], AT["AT_PHENT"], elf["phentsize"],
              AT["AT_PHNUM"], elf["phnum"], AT["AT_PAGESZ"], PAGE,
              AT["AT_HWCAP"], 0, AT["AT_CLKTCK"], 100,
              AT["AT_UID"], 1000, AT["AT_EUID"], 1000, AT["AT_GID"], 1000, AT["AT_EGID"], 1000,
              AT["AT_SECURE"], 0, AT["AT_RANDOM"], rnd,
              AT["AT_ENTRY"], load_base + elf["entry"], AT["AT_NULL"], 0]
    sp = rnd & ~0xF
    sp -= 8 * len(words)
    sp &= ~0xF
    uc.mem_write(sp, b"".join(struct.pack("<Q", w) for w in words))

    def on_write(uc_, _access, address, size, _value, _user):
        for page in range(address & ~(PAGE - 1), (address + size + PAGE - 1) & ~(PAGE - 1), PAGE):
            versions[page] = versions.get(page, 0) + 1
        return True

    def save_epoch(page, version, address, size):
        key = (page, version)
        if key in epochs:
            epochs[key]["entries"].append({"pc": address, "size": size})
            return
        data = bytes(uc.mem_read(page, PAGE))
        digest = hashlib.sha256(data).hexdigest()
        epoch = {"data": data, "size": len(data), "sha256": digest,
                 "entry_offset": address - page if page <= address < page + PAGE else 0,
                 "input": tag, "source": "unicorn-exec", "address": page,
                 "version": version, "entries": [{"pc": address, "size": size}]}
        epochs[key] = epoch
        regions.setdefault(f"{len(data)}-{digest[:12]}", []).append(epoch)

    def on_code(uc_, _address, _size, _user):
        if not state["running"]:
            return
        state["fetched"] += 1
        if state["fetched"] > max_insns:
            warn(f"{tag}: insn cap")
            state["running"] = False
            uc_.emu_stop()

    def on_block(uc_, address, size, _user):
        if not state["running"]:
            return
        start = address & ~(PAGE - 1)
        end = (address + size + PAGE - 1) & ~(PAGE - 1)
        for page in range(start, end, PAGE):
            version = versions.get(page, 0)
            if version:
                save_epoch(page, version, address if page == start else page, size)

    def on_syscall(uc_, _user):
        n = uc_.reg_read(X86C.UC_X86_REG_RAX)
        rdi, rsi, rdx = (uc_.reg_read(X86C.UC_X86_REG_RDI), uc_.reg_read(X86C.UC_X86_REG_RSI),
                         uc_.reg_read(X86C.UC_X86_REG_RDX))
        ret = 0
        if n in (60, 231):
            state["running"] = False
            uc_.emu_stop()
            return
        elif n == 9:
            length = (rsi + 0xFFF) & ~0xFFF
            state["top"] -= length
            map_span(state["top"], length)
            ret = state["top"]
        elif n == 12:
            if rdi:
                state["brk"] = rdi
                map_span(HEAP, max(0, state["brk"] - HEAP))
            ret = state["brk"]
        elif n == 158:
            uc_.reg_write(X86C.UC_X86_REG_FS_BASE, rsi)
            ret = 0
        elif n == 218:
            ret = 42
        elif n == 1:
            try:
                sys.stdout.buffer.write(bytes(uc_.mem_read(rsi, rdx)))
                sys.stdout.buffer.flush()
            except Exception:
                pass
        uc_.reg_write(X86C.UC_X86_REG_RAX, ret)

    uc.hook_add(U.UC_HOOK_MEM_WRITE, on_write)
    uc.hook_add(U.UC_HOOK_CODE, on_code)
    uc.hook_add(U.UC_HOOK_BLOCK, on_block)
    uc.hook_add(U.UC_HOOK_INSN, on_syscall, None, 1, 0, X86C.UC_X86_INS_SYSCALL)

    uc.reg_write(X86C.UC_X86_REG_RSP, sp)
    try:
        uc.emu_start(load_base + elf["entry"], 0, count=max_insns)
        log(f"{tag}: {state['fetched']} insns")
    except U.UcError as e:
        pc = uc.reg_read(X86C.UC_X86_REG_RIP)
        warn(f"{tag}: stop {pc:#x} {e}")
    return regions

def rung_emu(target: Path, elf: dict, inputs: list[tuple[str, list[str]]], min_size: int,
             max_insns: int) -> dict[str, list[dict]]:
    log(f"emu: {len(inputs)} inputs")
    allr: dict[str, list[dict]] = {}
    for tag, argv in inputs:
        for k, occ in _emu_run(elf, argv, tag, max_insns).items():
            allr.setdefault(k, []).extend(occ)
    return {k: v for k, v in allr.items() if v[0]["size"] >= min_size}

def merge_regions(all_regions: dict[str, list[dict]], new_regions: dict[str, list[dict]]) -> None:
    for key, occurrences in new_regions.items():
        all_regions.setdefault(key, []).extend(occurrences)

def expand_inputs(spec: str) -> list[tuple[str, list[str]]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith("rand:"):
            for _ in range(int(tok[5:])):
                v = random.getrandbits(64)
                out.append((str(v), [str(v)]))
        else:
            out.append((tok, [tok]))
    return out or [("1", ["1"])]

def main() -> int:
    ap = argparse.ArgumentParser(description="capture JIT-generated code from a protected binary")
    ap.add_argument("--target", required=True)
    ap.add_argument("--args", default="", help="extra argv after the input value")
    ap.add_argument("--inputs", default="0,1,1234,rand:10",
                    help="comma list; 'rand:N' adds N random 64-bit values")
    ap.add_argument("--min-size", type=int, default=MIN_REGION)
    ap.add_argument("--function", default="", help="target function name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-insns", type=int, default=MAX_INSNS)
    args = ap.parse_args()

    target = Path(args.target).resolve()
    out = Path(args.out).resolve()

    elf = parse_elf(target)
    if elf is None:
        fail("not ELF")
        return 2

    inputs = expand_inputs(args.inputs)
    extra = args.args.split() if args.args else []
    inputs = [(tag, v + extra) for tag, v in inputs]

    work = Path(tempfile.mkdtemp(prefix=".jitcap-"))
    all_regions: dict[str, list[dict]] = {}
    merge_regions(all_regions, rung_preload(target, elf, inputs, work, args.min_size))
    merge_regions(all_regions, rung_emu(target, elf, inputs, args.min_size, args.max_insns))
    shutil.rmtree(work, ignore_errors=True)

    if not all_regions:
        fail("no regions captured")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    ordered = sorted(all_regions.values(), key=lambda occ: (occ[0]["size"], occ[0]["sha256"]))
    input_tags = {tag for tag, _ in inputs}
    fn = f" {args.function}" if args.function else ""
    dependent = False
    report = []
    for i, occ in enumerate(ordered):
        name = f"candidate-{i:03d}.bin"
        data = occ[0]["data"]
        independent = ({o["input"] for o in occ} == input_tags
                       and len({o["sha256"] for o in occ}) == 1)
        dependent |= not independent
        h = occ[0]["sha256"][:12]
        sources = ",".join(sorted({o["source"] for o in occ}))
        (out / name).write_bytes(data)
        flag = "stable-across-inputs" if independent else "INPUT-COVERAGE-GAP"
        log(f"{name} {len(data):>7} {h} {sources} {flag}{fn}")
        report.append({"file": name, "size": len(data), "sha256": occ[0]["sha256"],
                       "stable_across_inputs": independent,
                       "captures": [{k: v for k, v in o.items() if k != "data"} for o in occ]})
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    if dependent:
        warn("input coverage differs: compare captures per input")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
