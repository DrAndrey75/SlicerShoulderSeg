#!/usr/bin/env python3
"""geometry_and_cutoffs.py — то, что НЕ должен делать VLM: геометрия, плоскости отсечения, проверки, QC-превью.

Зависимости: numpy, nibabel, SimpleITK (DICOM), matplotlib (превью), PyYAML (опц., для чтения плоскостей).
Использование как библиотеки или CLI:
  python geometry_and_cutoffs.py selftest
  python geometry_and_cutoffs.py info  image.nii.gz
  python geometry_and_cutoffs.py dicom-order  /path/to/dicom_dir
  python geometry_and_cutoffs.py cut   labels.nii.gz ontology_and_rules.yaml planes.yaml out.nii.gz  (planes.yaml — заполненный блок cut_planes)
  python geometry_and_cutoffs.py qc    image.nii.gz labels.nii.gz out_montage.png [axis]
Система координат: плоскости задаются в ТОЙ ЖЕ физической системе, что и affine изображения (nibabel -> RAS, мм).
DICOM — LPS: переход LPS->RAS меняет знак первых двух координат (lps_to_ras).
Ничего не придумывается: плоскость со status unresolved или point/normal == null не применяется (ошибка).
"""
from __future__ import annotations
import json, sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

CLASS_IDS = {"humeral_head_to_surgical_neck": 1, "glenoid": 2, "lateral_clavicle": 3, "acromion": 4, "coracoid": 5}
CLASS_CUTOFF = {"humeral_head_to_surgical_neck": "H", "glenoid": "G", "lateral_clavicle": "M", "acromion": "A", "coracoid": "C"}

# ----------------------------------------------------------------------------- координаты

def lps_to_ras(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float).copy(); p[..., 0] *= -1; p[..., 1] *= -1; return p

ras_to_lps = lps_to_ras   # преобразование симметрично

def load_nifti(path: str):
    import nibabel as nib
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32) if img.get_data_dtype().kind == "f" else np.asarray(img.dataobj), img.affine, img.header

def geometry_report(affine: np.ndarray, shape: Sequence[int]) -> dict:
    import nibabel as nib
    A = np.asarray(affine, float)
    sp = np.linalg.norm(A[:3, :3], axis=0)
    rep = {"shape": list(shape), "spacing_mm": sp.round(4).tolist(), "axcodes": "".join(nib.aff2axcodes(A)),
           "det_sign": float(np.sign(np.linalg.det(A[:3, :3]))), "voxel_volume_mm3": float(abs(np.linalg.det(A[:3, :3])))}
    R = A[:3, :3] / sp
    rep["orthogonality_error"] = float(np.abs(R.T @ R - np.eye(3)).max())
    rep["warnings"] = []
    if rep["orthogonality_error"] > 1e-3: rep["warnings"].append("affine имеет сдвиг/наклон (shear): проверить, ресэмплировать осознанно")
    if rep["det_sign"] < 0: rep["warnings"].append("левосторонняя система (det<0) — норма для NIfTI/RAS, но проверь сторону по анатомии")
    return rep

def check_qform_sform(path: str, atol: float = 1e-3) -> dict:
    """NIfTI: сравнить qform и sform; расхождение = остановиться до разрешения."""
    import nibabel as nib
    h = nib.load(path).header
    q, qc = h.get_qform(coded=True); s, sc = h.get_sform(coded=True)
    out = {"qform_code": int(qc), "sform_code": int(sc)}
    if q is not None and s is not None:
        out["qform_sform_max_abs_diff"] = float(np.abs(q - s).max()); out["consistent"] = bool(out["qform_sform_max_abs_diff"] <= atol)
    else:
        out["consistent"] = None
    return out

# ----------------------------------------------------------------------------- DICOM: порядок срезов по IPP·n

def read_dicom_geometry(files: List[str]) -> List[dict]:
    import SimpleITK as sitk
    rows = []
    for f in files:
        r = sitk.ImageFileReader(); r.SetFileName(f); r.LoadPrivateTagsOff(); r.ReadImageInformation()
        need = ("0020|0032", "0020|0037")
        if not all(r.HasMetaDataKey(k) for k in need):
            raise ValueError("нет IPP/IOP в %s (enhanced MR: используйте покадровую геометрию)" % f)
        ipp = np.array([float(x) for x in r.GetMetaData("0020|0032").split("\\")])
        iop = np.array([float(x) for x in r.GetMetaData("0020|0037").split("\\")])
        inst = int(r.GetMetaData("0020|0013")) if r.HasMetaDataKey("0020|0013") else None
        rows.append({"file": f, "ipp": ipp, "iop": iop, "instance_number": inst})
    return rows

def sort_slices_by_ipp(rows: List[dict], tol: float = 1e-3) -> dict:
    """Сортировка по скалярному произведению IPP·n (n = r × c), НЕ по InstanceNumber. Проверка шага/дублей/IOP."""
    iop0 = rows[0]["iop"]; r, c = iop0[:3], iop0[3:]
    n = np.cross(r, c); n /= np.linalg.norm(n)
    warn = []
    for x in rows:
        if np.abs(x["iop"] - iop0).max() > 1e-4: warn.append("IOP различается: смешаны ориентации, %s" % x["file"])
    for x in rows: x["pos"] = float(np.dot(x["ipp"], n))
    rows = sorted(rows, key=lambda x: x["pos"])
    pos = np.array([x["pos"] for x in rows]); d = np.diff(pos)
    if len(d) and (d.min() <= tol): warn.append("дубли позиций срезов (шаг <= %.4g мм)" % tol)
    if len(d) and (d.max() - d.min() > 0.05 * max(abs(d.mean()), 1e-6)): warn.append("неоднородный шаг срезов: min %.3f max %.3f мм (пропуски?)" % (d.min(), d.max()))
    order_by_instance = [x["instance_number"] for x in rows]
    if None not in order_by_instance and order_by_instance != sorted(order_by_instance): warn.append("порядок IPP·n != InstanceNumber (использован IPP·n)")
    return {"ordered_files": [x["file"] for x in rows], "normal": n.tolist(), "slice_step_mm": float(np.median(d)) if len(d) else None, "warnings": warn}

def read_dicom_series_sorted(directory: str):
    """Чтение серии в SimpleITK в порядке IPP·n (через GDCM) + отчёт; координаты результата — LPS."""
    import SimpleITK as sitk, glob, os
    files = sorted(glob.glob(os.path.join(directory, "*")))
    rows = read_dicom_geometry(files); rep = sort_slices_by_ipp(rows)
    rd = sitk.ImageSeriesReader(); rd.SetFileNames(rep["ordered_files"]); img = rd.Execute()
    return img, rep

# ----------------------------------------------------------------------------- плоскости отсечения

@dataclass
class CutPlane:
    name: str
    point_mm: Tuple[float, float, float]
    normal: Tuple[float, float, float]   # указывает в сторону СОХРАНЯЕМОЙ кости
    status: str = "draft"
    def unit(self) -> np.ndarray:
        n = np.asarray(self.normal, float); return n / np.linalg.norm(n)

def plane_from_dict(name: str, d: dict) -> CutPlane:
    if d.get("status") == "unresolved" or d.get("point_mm") is None or d.get("normal") is None:
        raise ValueError("плоскость %s не определена (unresolved/null) — cutoff_unresolved; не придумывать" % name)
    return CutPlane(name, tuple(d["point_mm"]), tuple(d["normal"]), d.get("status", "draft"))

def signed_distance_map(shape: Sequence[int], affine: np.ndarray, plane: CutPlane) -> np.ndarray:
    """(x - p)·n в мм для центров вокселей; x = A·[i,j,k,1]. Без полной сетки индексов (broadcast)."""
    A = np.asarray(affine, float); n = plane.unit(); p = np.asarray(plane.point_mm, float)
    w = A[:3, :3].T @ n                      # вклад индексов i,j,k
    c = float(n @ (A[:3, 3] - p))
    i = (w[0] * np.arange(shape[0]))[:, None, None]
    j = (w[1] * np.arange(shape[1]))[None, :, None]
    k = (w[2] * np.arange(shape[2]))[None, None, :]
    return (i + j + k + c).astype(np.float32)

def cut_mask(mask: np.ndarray, affine: np.ndarray, plane: CutPlane) -> np.ndarray:
    """Оставить воксели с (x-p)·n >= 0 (точка на плоскости — в сохраняемой стороне; единое правило)."""
    return (mask.astype(bool)) & (signed_distance_map(mask.shape, affine, plane) >= 0)

def apply_cutoffs(label_map: np.ndarray, affine: np.ndarray, planes: Dict[str, CutPlane], require_approved: bool = False) -> Tuple[np.ndarray, dict]:
    """Обрезка каждого класса СВОЕЙ плоскостью (H/G/A/C/M). Возвращает новую карту и отчёт (воксели до/после)."""
    out = np.zeros_like(label_map); rep = {}
    for cname, cid in CLASS_IDS.items():
        m = label_map == cid
        if not m.any(): rep[cname] = {"before": 0, "after": 0, "note": "пустая маска"}; continue
        key = CLASS_CUTOFF[cname]
        if key not in planes: rep[cname] = {"before": int(m.sum()), "after": int(m.sum()), "note": "плоскость %s не задана: НЕ обрезано, статус максимум partial/cutoff_unresolved" % key}; out[m] = cid; continue
        pl = planes[key]
        if require_approved and pl.status != "approved": raise ValueError("плоскость %s не approved" % key)
        cm = cut_mask(m, affine, pl); out[cm] = cid
        rep[cname] = {"before": int(m.sum()), "after": int(cm.sum()), "removed": int(m.sum() - cm.sum()), "plane": key, "plane_status": pl.status}
    return out, rep

def plane_difference(p1: CutPlane, p2: CutPlane) -> dict:
    """Воспроизводимость плоскостей между экспертами: смещение вдоль нормали (мм) и угол между нормалями (градусы)."""
    n1, n2 = p1.unit(), p2.unit()
    ang = float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1, 1))))
    shift = float(abs(np.dot(np.asarray(p2.point_mm, float) - np.asarray(p1.point_mm, float), n1)))
    return {"normal_angle_deg": ang, "offset_along_normal_mm": shift}

# ----------------------------------------------------------------------------- проверки масок

def overlap_matrix(masks: Dict[str, np.ndarray]) -> Dict[str, int]:
    """Число общих вокселей для каждой пары классов (должно быть 0)."""
    names = list(masks); res = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            v = int(np.logical_and(masks[names[a]], masks[names[b]]).sum())
            if v: res[names[a] + "&" + names[b]] = v
    return res

def masks_from_label_map(label_map: np.ndarray) -> Dict[str, np.ndarray]:
    return {n: label_map == i for n, i in CLASS_IDS.items()}

def components_report(mask: np.ndarray) -> dict:
    try:
        from scipy import ndimage
    except ImportError:
        return {"components": None, "note": "scipy не установлен"}
    lab, n = ndimage.label(mask); sizes = np.bincount(lab.ravel())[1:].tolist() if n else []
    return {"components": int(n), "sizes": sorted(sizes, reverse=True)[:5]}

def volumes_mm3(label_map: np.ndarray, affine: np.ndarray) -> Dict[str, Optional[float]]:
    vv = abs(np.linalg.det(np.asarray(affine, float)[:3, :3]))
    return {n: (float((label_map == i).sum() * vv) if (label_map == i).any() else None) for n, i in CLASS_IDS.items()}

def remap_instances_to_classes(instance_map: np.ndarray, objects_json: dict) -> np.ndarray:
    """Результат save() nnInteractive Agent: instance map (id экземпляров) + objects.json (id -> name, notes).
    Возвращает карту классов 1..5 по ИМЕНАМ объектов. Неизвестные имена -> ошибка (не угадывать)."""
    out = np.zeros_like(instance_map, dtype=np.uint8)
    items = objects_json.get("objects", objects_json)
    pairs = items.items() if isinstance(items, dict) else [(o.get("id"), o) for o in items]
    for oid, meta in pairs:
        name = meta["name"] if isinstance(meta, dict) else meta
        if name not in CLASS_IDS: raise KeyError("имя объекта %r не из онтологии (coracoid_process запрещён)" % name)
        out[instance_map == int(oid)] = CLASS_IDS[name]
    return out

# ----------------------------------------------------------------------------- QC-превью

def qc_montage(image: np.ndarray, label_map: np.ndarray, out_png: str, axis: int = 1, n: int = 12, title: str = "") -> str:
    """Монтаж срезов с контурами 5 классов. Только для просмотра (обезличенное превью: БЕЗ DICOM-метаданных/текста)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    idx = np.where(np.moveaxis(label_map > 0, axis, 0).any(axis=tuple(range(1, 3))))[0]
    if idx.size == 0: raise ValueError("пустая карта меток")
    sel = np.unique(np.linspace(idx.min(), idx.max(), n).round().astype(int))
    cols = 4; rows = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), dpi=90); axs = np.atleast_1d(axs).ravel()
    colors = {1: "red", 2: "blue", 3: "magenta", 4: "orange", 5: "lime"}
    lo, hi = np.percentile(image, [1, 99.5])
    for a in axs: a.axis("off")
    for a, s in zip(axs, sel):
        im = np.take(image, s, axis=axis); lb = np.take(label_map, s, axis=axis)
        a.imshow(im.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        for cid, col in colors.items():
            if (lb == cid).any(): a.contour((lb == cid).T.astype(float), levels=[0.5], colors=col, linewidths=1)
        a.set_title("axis%d=%d" % (axis, s), fontsize=8)
    fig.suptitle(title or "QC: 1=humerus 2=glenoid 3=clavicle 4=acromion 5=coracoid", fontsize=9)
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig); return out_png

# ----------------------------------------------------------------------------- самопроверка и CLI

# ----------------------------------------------------------------------------- построение плоскостей вариантов (уточнение v3.1)

def plane_from_three_points(name: str, p1: Sequence[float], p2: Sequence[float], p3: Sequence[float],
                            keep_point: Sequence[float], status: str = "draft") -> CutPlane:
    """Плоскость по трём точкам. Вариант C [REF Gilliland 2023, рис. 1]: верхняя и нижняя точки основания клювовидного (CB_S, CB_I)
    и точка у надлопаточной вырезки (SN). Латеральная точка у верхнего края гленоида в тройку НЕ входит.
    keep_point — точка внутри сохраняемой кости (напр. верхушка отростка): нормаль ориентируется в её сторону.
    Точки в мм в той же системе, что affine. Коллинеарные точки -> ошибка (плоскость остаётся unresolved)."""
    a, b, c, k = (np.asarray(x, float) for x in (p1, p2, p3, keep_point))
    n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
    if nn < 1e-6: raise ValueError("три точки коллинеарны: плоскость %s не определена" % name)
    n = n / nn; d = float(n @ (k - a))
    if abs(d) < 1e-6: raise ValueError("keep_point лежит на плоскости %s: сторона не определена" % name)
    if d < 0: n = -n
    return CutPlane(name, tuple((a + b + c) / 3.0), tuple(n), status)

def plane_at_distance_along_axis(name: str, end_point: Sequence[float], axis_dir: Sequence[float], distance_mm: float,
                                 status: str = "draft") -> CutPlane:
    """Плоскость ⟂ оси на расстоянии distance_mm от end_point вдоль оси; сохраняется часть у end_point.
    Вариант M_10mm [REF Kim 2025]: end_point — акромиальный конец ключицы, axis_dir — направление к медиальному концу
    (напр., ось Zenker 2022: центр акромиальной суставной поверхности -> нижняя точка конусовидного бугорка), distance_mm=10.
    Это контрольная/измерительная область, а не анатомический метаэпифиз (см. atlas, раздел 5)."""
    e = np.asarray(end_point, float); u = np.asarray(axis_dir, float); nu = np.linalg.norm(u)
    if nu < 1e-9: raise ValueError("нулевая ось")
    u = u / nu
    return CutPlane(name, tuple(e + distance_mm * u), tuple(-u), status)

def plane_to_dict(pl: CutPlane, variant: str, method: str, landmarks: Sequence[str]) -> dict:
    return {"status": pl.status, "variant": variant, "point_mm": [float(x) for x in pl.point_mm],
            "normal": [float(x) for x in pl.unit()], "method": method, "landmarks": list(landmarks)}

def _selftest() -> None:
    import tempfile, os
    aff = np.diag([1.0, 1.0, 2.0, 1.0]); shp = (40, 40, 20)
    lab = np.zeros(shp, np.uint8); lab[5:35, 10:30, 3:17] = 5
    pl = CutPlane("C", (20.0, 0.0, 0.0), (1.0, 0.0, 0.0))     # x >= 20 мм остаётся
    cm = cut_mask(lab == 5, aff, pl)
    assert cm[:, :, :].any() and not cm[:20].any() and cm[20:].sum() == (lab[20:] == 5).sum()
    out, rep = apply_cutoffs(lab, aff, {"C": pl}); assert rep["coracoid"]["removed"] > 0
    assert plane_difference(pl, CutPlane("C", (22.0, 0, 0), (0, 1, 1)))["normal_angle_deg"] > 40
    assert overlap_matrix({"a": lab == 5, "b": lab == 5}) == {"a&b": int((lab == 5).sum())}
    assert np.allclose(lps_to_ras([1, 2, 3]), [-1, -2, 3])
    inst = np.zeros(shp, np.uint8); inst[1:3, 1:3, 1:3] = 7
    assert (remap_instances_to_classes(inst, {"objects": {"7": {"name": "glenoid"}}}) == 2).sum() == 8
    try: plane_from_dict("G", {"status": "unresolved", "point_mm": None, "normal": None}); raise SystemExit("must fail")
    except ValueError: pass
    rows = [{"file": "b", "ipp": np.array([0, 0, 5.0]), "iop": np.array([1, 0, 0, 0, 1, 0.0]), "instance_number": 1},
            {"file": "a", "ipp": np.array([0, 0, 0.0]), "iop": np.array([1, 0, 0, 0, 1, 0.0]), "instance_number": 2}]
    s = sort_slices_by_ipp(rows); assert s["ordered_files"] == ["a", "b"] and any("InstanceNumber" in w for w in s["warnings"])
    img = np.random.default_rng(0).normal(size=shp).astype(np.float32)
    p = qc_montage(img, lab, os.path.join(tempfile.gettempdir(), "qc_selftest.png"), axis=2); assert os.path.getsize(p) > 1000
    # варианты плоскостей v3.1
    t3 = plane_from_three_points("C", (0, 0, 0), (0, 10, 0), (0, 0, 10), keep_point=(5, 3, 3))
    assert np.allclose(t3.unit(), (1, 0, 0)), t3
    try: plane_from_three_points("C", (0, 0, 0), (1, 1, 1), (2, 2, 2), keep_point=(1, 0, 0)); raise SystemExit("must fail")
    except ValueError: pass
    m10 = plane_at_distance_along_axis("M", (0, 0, 0), (0, 0, 2.0), 10.0)
    assert np.allclose(m10.point_mm, (0, 0, 10)) and np.allclose(m10.unit(), (0, 0, -1))
    print("selftest OK")

def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"): print(__doc__); return 0
    cmd = argv[1]
    if cmd == "selftest": _selftest(); return 0
    if cmd == "info":
        data, aff, _ = load_nifti(argv[2]); print(json.dumps({**geometry_report(aff, data.shape), **check_qform_sform(argv[2])}, indent=2, ensure_ascii=False)); return 0
    if cmd == "dicom-order":
        rows = read_dicom_geometry(sorted(__import__("glob").glob(argv[2].rstrip("/") + "/*"))); print(json.dumps(sort_slices_by_ipp(rows), indent=2)); return 0
    if cmd == "cut":
        import yaml, nibabel as nib
        lab_img = nib.load(argv[2]); planes_cfg = yaml.safe_load(open(argv[4]))  # planes.yaml
        planes = {}
        for k, v in (planes_cfg.get("cut_planes", planes_cfg)).items():
            try: planes[k] = plane_from_dict(k, v)
            except ValueError as e: print("WARN:", e)
        out, rep = apply_cutoffs(np.asarray(lab_img.dataobj).astype(np.uint8), lab_img.affine, planes)
        nib.save(nib.Nifti1Image(out, lab_img.affine), argv[5]); print(json.dumps(rep, indent=2, ensure_ascii=False)); return 0
    if cmd == "qc":
        im, aff, _ = load_nifti(argv[2]); lb, _, _ = load_nifti(argv[3]); print(qc_montage(im, lb.astype(np.uint8), argv[4], int(argv[5]) if len(argv) > 5 else 1)); return 0
    print("неизвестная команда", cmd); return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv))
