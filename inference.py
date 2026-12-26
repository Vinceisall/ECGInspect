"""Local, annotation-free WFDB analysis. Only a validated single signal file is read."""
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from prepare import DIGEST, FEATURES, FS, ROOT, SPLIT, STEP, count, features, unmatched
from study import predict

pd.options.future.infer_string = False  # WFDB 4.3 uses object-backed annotation symbols
import wfdb
from wfdb import processing

MAX_HEADER = 64 * 1024
MAX_DATA = 48 * 1024 * 1024
MODEL_PATH = ROOT / "results" / "dev_model.json"
MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
if MODEL["features"] != FEATURES or MODEL["training_records"] != SPLIT["dev"]:
    raise RuntimeError("训练模型特征或受试者名单与当前版本不匹配")
VERSION = "fusion-11/" + hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
KNOWN = {v:k[:-4] for k,v in DIGEST.items() if k.endswith(".dat")}


class InvalidRecord(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise InvalidRecord(message)


def inspect_header(header, wave, stem):
    """Restrict WFDB to a flat file, no segments, offsets, links or external paths."""
    check(0 < len(header) <= MAX_HEADER and 0 < len(wave) <= MAX_DATA, "文件为空或超过大小限制")
    check(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", stem), "记录名只支持字母、数字、下划线和短横线")
    lines = [s.strip() for s in header.decode("utf-8-sig", errors="replace").splitlines()
             if s.strip() and not s.lstrip().startswith("#")]
    check(len(lines) >= 2, "缺少记录头或信号描述")
    main = lines[0].split()
    check(len(main) >= 4 and main[0] == stem and
          all(re.fullmatch(r"\d{1,9}", t) for t in (main[1],main[3])) and
          re.fullmatch(r"\d{1,4}(?:\.0+)?", main[2]), "文件名、导联数、采样率或采样点数不符合单记录格式")
    channels, fs, size = int(main[1]), int(float(main[2])), int(main[3])
    check(1 <= channels <= 12 and len(lines) == channels+1, "需含 1 至 12 个完整导联描述")
    check(100 <= fs <= 1000 and 30*fs <= size < 1810*fs,
          "支持 100–1000 Hz、30 秒至不足 30 分 10 秒的记录")
    fmt = None
    clean = [f"signal {channels} {fs} {size}"]
    for line in lines[1:]:
        parts = line.split()
        check(8 <= len(parts) <= 9 and parts[0] == stem+".dat", "请提供同名的单一 .dat 文件和完整导联参数")
        check(parts[1] in ("16","212") and (fmt is None or fmt == parts[1]),
              "只支持同一数据文件内的 WFDB 16 或 212 格式")
        fmt = parts[1]
        gain = re.fullmatch(r"(\d{1,7}(?:\.\d{1,8})?)(?:\(-?\d{1,6}\))?(?:/mV)?",parts[2])
        check(gain and float(gain[1]) > 0 and all(re.fullmatch(r"-?\d{1,10}",p) for p in parts[3:8]),
              "请检查增益、单位（mV）及数字信号参数")
        lead = parts[8] if len(parts)==9 else f"CH{len(clean)}"
        check(re.fullmatch(r"[\w.+-]{1,32}",lead,re.ASCII), "导联名应为简单的英文或数字标识")
        clean.append(" ".join(["signal.dat", *parts[1:8], lead]))
    n = channels*size
    expected = 2*n if fmt=="16" else (3*n+1)//2
    check(len(wave)==expected or (fmt=="212" and n%2 and len(wave)==expected+1),
          "数据字节数与记录头不一致，请检查文件是否完整、是否配对")
    return "\n".join(clean)+"\n", fs, size


def decode(clean, wave):
    with tempfile.TemporaryDirectory(prefix="ecginspect_") as folder:
        name = Path(folder)/"signal"
        name.with_suffix(".hea").write_bytes(clean.encode("ascii"))
        name.with_suffix(".dat").write_bytes(wave)
        try:
            rec = wfdb.rdrecord(str(name), channels=[0])
        except (ValueError, TypeError, IndexError, OverflowError, OSError) as exc:
            raise InvalidRecord("WFDB 无法解码该记录，请核对文件参数") from exc
    return rec.p_signal[:,0], rec.sig_name[0]


def identify(header, wave, stem):
    clean, fs, size = inspect_header(header,wave,stem)
    known = KNOWN.get(hashlib.sha256(wave).hexdigest())
    check(known not in SPLIT["test"], "此记录属于本项目独立测试集，当前开发工作台不导入该记录")
    digest = hashlib.sha256(clean.encode("ascii")+wave+VERSION.encode()).hexdigest()
    return digest, clean, fs, size, known


def analyze(clean, wave, fs, size, known):
    signal, lead = decode(clean,wave)
    check(len(signal)==size and np.isfinite(signal).all() and np.ptp(signal)>1e-6,
          "首导联存在缺失值或信号恒定，不能可靠分析")
    x = resample_poly(signal, FS, fs) if fs!=FS else signal
    windows = size//(10*fs)
    try:
        p = processing.xqrs_detect(x,FS,verbose=False)
        q = processing.gqrs_detect(sig=x,fs=FS)
    except (ValueError, IndexError, ZeroDivisionError, OverflowError, FloatingPointError) as exc:
        raise InvalidRecord("检测器无法处理这段信号，请检查数据质量与增益") from exc
    check(len(p)>=2, "主检测器得到的心搏不足，未生成复核队列")
    X = features(x,p,q,windows)
    score = predict(MODEL["models"]["fusion"],X)
    check(np.isfinite(score).all(), "无法计算有效排序分数")
    a,b = unmatched(p,q)
    a,b = count(a,windows),count(b,windows)
    rows = []
    for i in range(windows):
        def within(events):
            return events[(events>=i*STEP)&(events<(i+1)*STEP)].tolist()
        rows.append(dict(index=i, score=float(score[i]), primary=within(p), secondary=within(q),
                         only_x=int(a[i]),only_g=int(b[i]),rr_ms=round(1000*float(X[i,2]))))
    return dict(lead=lead, original_fs=fs, fs=FS, seconds=size/fs, windows=windows, model=VERSION,
                known=known, segments=rows), np.asarray(x[:windows*STEP],dtype="<f4").tobytes()
