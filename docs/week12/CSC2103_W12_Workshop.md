# ใบงานปฏิบัติการ (Worksheet)

| รายการ | รายละเอียด |
| --- | --- |
| **รหัสวิชา** | CSC2103 |
| **ชื่อวิชา** | วิธีการทางสถิติสำหรับวิทยาการคอมพิวเตอร์ (Statistical Method for Computer Science) |
| **ใบงานปฏิบัติการที่ 12** | แบบจำลองนี้ดีจริงหรือเปล่า (Model Evaluation Lab) |
| **สัปดาห์ / เวลา** | สัปดาห์ที่ 12 · คาบปฏิบัติ 120 นาที |
| **ผลลัพธ์รายวิชา** | CLO3, CLO4 |

| ชื่อ-นามสกุล | รหัสนักศึกษา | ชั้นปี / หมู่เรียน |
| --- | --- | --- |
| | | |

> **เงื่อนไขก่อนเริ่ม:** เรียนคาบทฤษฎี “การประเมินแบบจำลองถดถอย” แล้ว ถ้าลืมสูตรให้เปิด [เอกสารประกอบการสอนสัปดาห์ที่ 12](CSC2103_W12_Lecture.md) ควบคู่ได้

[เปิด Notebook ใน Google Colab](https://colab.research.google.com/github/reru-subjects/statistical-method-for-computer-science/blob/main/week12/CSC2103_W12_Workshop.ipynb)

---

## วัตถุประสงค์

เมื่อทำใบงานนี้เสร็จ นักศึกษาสามารถ

1. คำนวณ MAE, RMSE และ R² จากสูตรได้
2. แยกชุดฝึกกับชุดทดสอบและสร้าง baseline ได้
3. ใช้ cross-validation เปรียบเทียบแบบจำลองได้
4. อ่านกราฟเศษเหลือและบอกข้อจำกัดได้

## ทฤษฎีโดยย่อ

- e = จริง − ทำนาย · MAE = เฉลี่ยของ |e| · RMSE = √(เฉลี่ยของ e²)
- R² = 1 − Σe² ÷ Σ(y − ȳ)²
- baseline = ทาย **ค่าเฉลี่ย y ของชุดฝึก** ทุกครั้ง
- `fit` ใช้กับชุดฝึกเท่านั้น

## ตารางกำหนดเวลา (120 นาที)

| ขั้น | เวลา (นาที) | กิจกรรม | ใช้ AI ได้หรือไม่ |
| :---: | :---: | --- | :---: |
| 0 | 10 | เตรียม Notebook | ❌ |
| 1 | 10 | คิดด้วยมือก่อน | ❌ |
| 2 | 25 | รันตัวอย่างคำนวณด้วย Python | ❌ |
| 3 | 30 | โจทย์ฝึกเติมโค้ด 5 ข้อ (ทำเป็นคู่) | ❌ |
| 4 | 20 | โจทย์หลักของสัปดาห์ | ❌ |
| 5 | 15 | Prompt Lab และ AI Log | ✅ |
| 6 | 10 | แลกตรวจ ตอบคำถาม และส่งงาน | ❌ |
| **รวม** | **120** | | |

---

## ขั้นที่ 0 — เตรียม Notebook (10 นาที)

1. เปิด Google Colab แล้วสร้าง Notebook ใหม่ หรือเปิดไฟล์ `CSC2103_W12_Workshop.ipynb` ที่ให้มาคู่กัน
2. เปลี่ยนชื่อเป็น `รหัสนักศึกษา_W12.ipynb` แล้วบันทึกลง Google Drive ของตนเอง (File → Save a copy in Drive)
3. รันเซลล์เตรียมเครื่องมือสองเซลล์ด้านล่างก่อนทำข้ออื่น

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
```

**เซลล์ตัวตรวจคำตอบ** (คัดลอกแล้วรัน ไม่ต้องอ่านให้เข้าใจ)

```python
import hashlib
KEY = {
    "1": (2, "04bc0fd959"),
    "2": (2, "871ed1e251"),
    "3": (3, "b5cdccb1ad"),
    "4": (2, "f85ec5bc55"),
    "5": (2, "1b44c5afd4"),
    "M1": (3, "6c62645683"),
    "M2": (3, "c6333106db"),
    "M3": (2, "65b4064c2f"),
}
def check(q, value):
    nd, code = KEY[q]
    text = value.strip().lower() if isinstance(value, str) else f"{round(float(value), nd) + 0.0:.{nd}f}"
    ok = hashlib.sha256(f"{q}:{text}".encode()).hexdigest()[:10] == code
    print(f"ข้อ {q}:", "✅ ถูกต้อง" if ok else "❌ ยังไม่ตรง ลองตรวจสูตร หน่วย หรือลำดับข้อมูล", "| คำตอบของคุณ =", value)
```

## ขั้นที่ 1 — คิดด้วยมือก่อน (10 นาที · ห้ามเปิด AI)

1. e = 1, −1, 4 หา MAE และ RMSE

   คำตอบ: ………………………………………………
2. ชุดฝึก y = 4, 6, 8 baseline จะทายเท่าใด

   คำตอบ: ………………………………………………

## ขั้นที่ 2 — ตัวอย่างคำนวณด้วย Python (25 นาที · รันตามทีละเซลล์)

พิมพ์หรือรันตาม แล้วลองเปลี่ยนตัวเลขหนึ่งค่าในแต่ละตัวอย่างเพื่อดูว่าผลเปลี่ยนอย่างไร

### ตัวอย่างที่ 1 คำนวณตัววัดเอง

```python
y    = np.array([50, 62, 71, 80])
pred = np.array([53, 60, 70, 86])
e = y - pred
mae  = np.abs(e).mean()
rmse = (e**2).mean() ** 0.5
r2   = 1 - (e**2).sum() / ((y - y.mean())**2).sum()
print("errors:", e)
print(f"MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.3f}")
print("sklearn:", mean_absolute_error(y, pred), round(mean_squared_error(y, pred)**0.5, 2), round(r2_score(y, pred), 3))
```

ผลลัพธ์ที่ควรได้

```text
errors: [-3  2  1 -6]
MAE=3.00  RMSE=3.54  R2=0.899
sklearn: 3.0 3.54 0.899
```

### ตัวอย่างที่ 2 ฝึก ทดสอบ และเทียบ baseline

```python
Xtr = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)     # ต้องเป็นตาราง จึงใช้ reshape
ytr = np.array([12, 15, 21, 24, 28])
Xte = np.array([2.5, 4.5]).reshape(-1, 1)
yte = np.array([19, 25])
model = LinearRegression().fit(Xtr, ytr)
p_model = model.predict(Xte)
p_base  = np.full(len(yte), ytr.mean())            # ทายค่าเฉลี่ยชุดฝึกทุกครั้ง
print("model predicts   :", p_model.round(2), "MAE =", round(mean_absolute_error(yte, p_model), 2))
print("baseline predicts:", p_base, "MAE =", mean_absolute_error(yte, p_base))
```

ผลลัพธ์ที่ควรได้

```text
model predicts   : [17.95 26.15] MAE = 1.1
baseline predicts: [20. 20.] MAE = 3.0
```

### ตัวอย่างที่ 3 5-fold cross-validation

```python
rng = np.random.default_rng(2103)
X = rng.uniform(0, 10, (30, 1))
y = 3 + 2 * X[:, 0] + rng.normal(0, 1.5, 30)
cv = KFold(5, shuffle=True, random_state=1)
rmse = -cross_val_score(LinearRegression(), X, y, cv=cv, scoring="neg_root_mean_squared_error")
print("each fold:", rmse.round(2))
print("mean RMSE:", round(rmse.mean(), 2))
```

ผลลัพธ์ที่ควรได้

```text
each fold: [3.01 1.46 1.47 2.03 2.21]
mean RMSE: 2.04
```

เครื่องหมายลบหน้าคำสั่งมาจาก sklearn ที่ให้คะแนน “ยิ่งมากยิ่งดี” จึงเก็บความคลาดเคลื่อนเป็นค่าลบ

## ขั้นที่ 3 — โจทย์ฝึกเติมโค้ด (30 นาที · ทำเป็นคู่ · ห้ามเปิด AI)

เติมช่อง `___` ให้ครบแล้วรัน ตัวตรวจจะบอกทันทีว่าถูกหรือไม่ ถ้ายังมี `___` เหลืออยู่ Python จะแจ้ง error เช่น `NameError` หรือ `SyntaxError` ซึ่งเป็นเรื่องปกติ ให้เติมช่องว่างแล้วรันใหม่

#### ข้อ 1 MAE (★)

```python
y    = np.array([30, 45, 52, 60, 75])
pred = np.array([33, 43, 55, 58, 70])
e = ___
ans1 = np.___.mean()
check("1", ans1)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 2 ตำแหน่ง

#### ข้อ 2 RMSE (★)

```python
ans2 = (___.mean()) ** ___
check("2", ans2)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 2 ตำแหน่ง

#### ข้อ 3 R² (★★)

```python
ans3 = 1 - (e**2).sum() / ((y - ___)**2).___
check("3", ans3)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

#### ข้อ 4 baseline (★★)

ชุดฝึก `ytr` ชุดทดสอบ `yte` หา MAE ของ baseline

```python
ytr = np.array([20, 24, 31, 37, 43])
yte = np.array([26, 40])
base = np.full(len(yte), ___)
ans4 = mean_absolute_error(___, base)
check("4", ans4)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 2 ตำแหน่ง

#### ข้อ 5 เลือกแบบจำลองด้วย CV (★★★)

ข้อมูลเป็นเส้นโค้ง เปรียบเทียบ RMSE แบบ 5-fold ระหว่างเส้นตรงกับเส้นที่เพิ่ม x² ตอบ RMSE ของแบบที่ดีกว่า

```python
rng = np.random.default_rng(3)
x = rng.uniform(0, 10, 50)
y2 = 2 + 0.5 * x**2 + rng.normal(0, 2, 50)
cv = KFold(5, shuffle=True, random_state=1)
def cv_rmse(X):
    return -cross_val_score(LinearRegression(), X, y2, cv=___, scoring="neg_root_mean_squared_error").mean()
line  = cv_rmse(x.reshape(-1, 1))
curve = cv_rmse(np.column_stack([x, ___]))
print("line:", round(line, 2), "| curve:", round(curve, 2))
ans5 = ___(line, curve)
check("5", ans5)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 2 ตำแหน่ง

## ขั้นที่ 4 — โจทย์หลักของสัปดาห์ (20 นาที)

**RegisRERU ตอนที่ 12** โจทย์จาก[ใบงานเดิมของสัปดาห์ที่ 12](../CSC2103_Materials.md#week-12): ขนาดไฟล์ (MB) กับเวลาอัปโหลด (s) ชุดฝึก 8 รายการ ชุดทดสอบ 4 รายการ

#### ข้อ M1 MAE ของแบบจำลองบนชุดทดสอบ

```python
Xtr = np.array([2, 4, 6, 8, 10, 12, 14, 16]).reshape(-1, 1)
ytr = np.array([0.9, 1.1, 1.7, 1.8, 2.5, 2.7, 3.0, 3.7])
Xte = np.array([3, 7, 11, 15]).reshape(-1, 1)
yte = np.array([1.2, 1.6, 2.8, 3.3])
model = LinearRegression().fit(___, ___)
pred = model.predict(___)
print("predictions:", pred.round(3), "| RMSE:", round(mean_squared_error(yte, pred)**0.5, 3))
ansM1 = mean_absolute_error(yte, pred)
check("M1", ansM1)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

#### ข้อ M2 MAE ของ baseline

```python
base = np.full(len(yte), ___)
print("baseline RMSE:", round(mean_squared_error(yte, base)**0.5, 3))
ansM2 = mean_absolute_error(yte, base)
check("M2", ansM2)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

#### ข้อ M3 กราฟเศษเหลือ

ตอบเศษเหลือสัมบูรณ์ที่มากที่สุด

```python
res = ___
plt.scatter(pred, res); plt.axhline(0, color="black")
plt.xlabel("predicted time (s)"); plt.ylabel("residual (s)"); plt.show()
ansM3 = np.abs(res).max()
check("M3", ansM3)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 2 ตำแหน่ง

#### ข้อ M4 เขียนตอบ

แบบจำลองดีกว่า baseline อย่างไร และการสรุปจากชุดทดสอบ 4 รายการมีข้อจำกัดอะไร

คำตอบ: ………………………………………………………………………………………

## ขั้นที่ 5 — Prompt Lab (15 นาที · ใช้ AI ได้)

**กติกา** ใช้หลังทำขั้นที่ 3–4 เสร็จแล้วเท่านั้น · ห้ามใส่ข้อมูลส่วนบุคคล · ต้องรันโค้ดที่ AI ให้มาและตรวจกับคำตอบของตนเอง

- **รอบที่ 1 อธิบาย:** วางโค้ดของตนเองหนึ่งข้อ แล้วให้ AI อธิบายทีละบรรทัด ตรวจว่าอธิบายถูกหรือไม่
- **รอบที่ 2 ตรวจ:** ให้ AI หาจุดผิดในคำตอบหรือคำอธิบายของข้อ M ที่ไม่มั่นใจที่สุด
- **รอบที่ 3 ต่อยอด:** ใช้ prompt นี้ (ปรับได้)

```text
ตรวจโค้ดของฉันว่ามี data leakage หรือไม่
จากนั้นเขียนโค้ดที่ "จงใจ" มี leakage 1 แบบ โดยใช้ข้อมูล size/sec
ให้ฉันหาบรรทัดที่ผิดเอง แล้วค่อยเฉลย
```

**ตาราง AI Log (บังคับกรอก)**

| รอบ | เครื่องมือ AI / รุ่น | Prompt (สรุป) | ผลที่ได้ | ตรวจสอบอย่างไร | ถูก/ผิด และสิ่งที่แก้ |
| :---: | --- | --- | --- | --- | --- |
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

## ขั้นที่ 6 — แลกตรวจ ตอบคำถาม และส่งงาน (10 นาที)

แลก Notebook กับคู่ข้าง ๆ เลือก Runtime → Restart and run all แล้วดูว่าผ่านทุกข้อหรือไม่ จากนั้นตอบคำถามท้ายการทดลอง

1. ทำไม RMSE ในข้อ 2 จึงมากกว่า MAE ในข้อ 1

   คำตอบ: ………………………………………………
2. ถ้าใช้ `yte.mean()` เป็น baseline ผิดอย่างไร

   คำตอบ: ………………………………………………

---

## เงื่อนไขชิ้นงานที่ต้องส่ง (Deliverables)

- [ ] ไฟล์ `รหัสนักศึกษา_W12.ipynb` ที่รันผ่านตั้งแต่ต้นจนจบ
- [ ] ข้อ 1–5 และข้อ M ที่มีตัวตรวจขึ้น ✅ (ถ้าไม่ผ่าน ให้เขียนว่าติดตรงไหน)
- [ ] ข้อเขียนตอบและคำถามท้ายการทดลอง ตอบด้วยภาษาของตนเอง
- [ ] ตาราง AI Log ครบ 3 รอบ

## เกณฑ์การให้คะแนน (10 คะแนน)

| เกณฑ์ | รายละเอียด | คะแนน |
| --- | --- | :---: |
| คิดด้วยมือ | แสดงวิธีทำ แม้คำตอบไม่ตรงก็ได้คะแนนบางส่วน | 1 |
| โจทย์ฝึกเติมโค้ด | ผ่านตัวตรวจครบ 5 ข้อ และอธิบายโค้ดได้เมื่อผู้สอนถาม | 3 |
| โจทย์หลัก | คำนวณถูก มีหน่วย ข้อเขียนตอบมีเหตุผลจากตัวเลข | 3 |
| คำถามท้ายการทดลอง | ตอบตรงประเด็นด้วยภาษาของตนเอง | 1 |
| การใช้ AI อย่างมีวิจารณญาณ + AI Log | ครบ 3 รอบ ระบุวิธีตรวจ | 1 |
| จริยธรรมและความเรียบร้อย | รันซ้ำได้ ไม่คัดลอกงานเพื่อน ส่งตรงเวลา | 1 |
| **รวม** | | **10** |

---

<sub>CSC2103 · สัปดาห์ที่ 12 · คณะเทคโนโลยีสารสนเทศ มหาวิทยาลัยราชภัฏร้อยเอ็ด</sub>
