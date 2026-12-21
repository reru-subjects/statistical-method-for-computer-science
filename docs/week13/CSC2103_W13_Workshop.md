# ใบงานปฏิบัติการ (Worksheet)

| รายการ | รายละเอียด |
| --- | --- |
| **รหัสวิชา** | CSC2103 |
| **ชื่อวิชา** | วิธีการทางสถิติสำหรับวิทยาการคอมพิวเตอร์ (Statistical Method for Computer Science) |
| **ใบงานปฏิบัติการที่ 13** | สร้างตัวกรองสแปม (Naive Bayes Lab) |
| **สัปดาห์ / เวลา** | สัปดาห์ที่ 13 · คาบปฏิบัติ 120 นาที |
| **ผลลัพธ์รายวิชา** | CLO3 |

| ชื่อ-นามสกุล | รหัสนักศึกษา | ชั้นปี / หมู่เรียน |
| --- | --- | --- |
| | | |

> **เงื่อนไขก่อนเริ่ม:** เรียนคาบทฤษฎี “การจำแนกด้วย Naive Bayes” แล้ว ถ้าลืมสูตรให้เปิด [เอกสารประกอบการสอนสัปดาห์ที่ 13](CSC2103_W13_Lecture.md) ควบคู่ได้

[เปิด Notebook ใน Google Colab](https://colab.research.google.com/github/reru-subjects/statistical-method-for-computer-science/blob/main/week13/CSC2103_W13_Workshop.ipynb)

---

## วัตถุประสงค์

เมื่อทำใบงานนี้เสร็จ นักศึกษาสามารถ

1. นับคำและคำนวณความน่าจะเป็นแบบ Laplace smoothing ได้
2. คำนวณคะแนนของแต่ละคลาสด้วย Python ได้
3. สร้าง Pipeline และอ่าน confusion matrix ได้
4. อธิบายข้อความที่จำแนกยากจากคำที่พบได้

## ทฤษฎีโดยย่อ

- คะแนน(คลาส) = P(คลาส) × ผลคูณของ P(คำ ∣ คลาส)
- P(คำ ∣ คลาส) = (นับคำ + 1) ÷ (คำรวมในคลาส + V) โดย V = จำนวนคำไม่ซ้ำ
- Precision = TP ÷ (TP + FP) · Recall = TP ÷ (TP + FN)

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

1. เปิด Google Colab แล้วสร้าง Notebook ใหม่ หรือเปิดไฟล์ `CSC2103_W13_Workshop.ipynb` ที่ให้มาคู่กัน
2. เปลี่ยนชื่อเป็น `รหัสนักศึกษา_W13.ipynb` แล้วบันทึกลง Google Drive ของตนเอง (File → Save a copy in Drive)
3. รันเซลล์เตรียมเครื่องมือสองเซลล์ด้านล่างก่อนทำข้ออื่น

```python
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score
```

**เซลล์ตัวตรวจคำตอบ** (คัดลอกแล้วรัน ไม่ต้องอ่านให้เข้าใจ)

```python
import hashlib
KEY = {
    "1": (0, "b8eb241b0b"),
    "2": (4, "6b7df909ec"),
    "3": (4, "1b2a86a88f"),
    "4": (3, "a36b5a02f8"),
    "5": (3, "8831682694"),
    "M1": (0, "155c6d50bc"),
    "M2": (0, "1ea1e5d9db"),
    "M3": (3, "dff0791005"),
}
def check(q, value):
    nd, code = KEY[q]
    text = value.strip().lower() if isinstance(value, str) else f"{round(float(value), nd) + 0.0:.{nd}f}"
    ok = hashlib.sha256(f"{q}:{text}".encode()).hexdigest()[:10] == code
    print(f"ข้อ {q}:", "✅ ถูกต้อง" if ok else "❌ ยังไม่ตรง ลองตรวจสูตร หน่วย หรือลำดับข้อมูล", "| คำตอบของคุณ =", value)
```

## ขั้นที่ 1 — คิดด้วยมือก่อน (10 นาที · ห้ามเปิด AI)

1. คลาสหนึ่งมีคำรวม 6 คำ V = 4 คำว่า game พบ 2 ครั้ง หา P(game ∣ คลาส) หลังปรับเรียบ

   คำตอบ: ………………………………………………
2. คะแนนกีฬา 0.03 คะแนนข่าว 0.01 ความน่าจะเป็นเป็นกีฬาเท่าใด

   คำตอบ: ………………………………………………

## ขั้นที่ 2 — ตัวอย่างคำนวณด้วย Python (25 นาที · รันตามทีละเซลล์)

พิมพ์หรือรันตาม แล้วลองเปลี่ยนตัวเลขหนึ่งค่าในแต่ละตัวอย่างเพื่อดูว่าผลเปลี่ยนอย่างไร

### ตัวอย่างที่ 1 นับคำด้วย Counter

จำแนกข้อความ “กีฬา” กับ “อาหาร”

```python
sport = ["team win game", "game score"]
food  = ["sweet rice", "rice soup menu"]
c_sport = Counter(" ".join(sport).split())        # ต่อข้อความ แล้วแยกเป็นคำ
c_food  = Counter(" ".join(food).split())
V = len(set(c_sport) | set(c_food))               # คำไม่ซ้ำจากทุกคลาส
print("sport:", dict(c_sport), "total", sum(c_sport.values()))
print("food :", dict(c_food), "total", sum(c_food.values()))
print("V =", V)
```

ผลลัพธ์ที่ควรได้

```text
sport: {'team': 1, 'win': 1, 'game': 2, 'score': 1} total 5
food : {'sweet': 1, 'rice': 2, 'soup': 1, 'menu': 1} total 5
V = 8
```

### ตัวอย่างที่ 2 คำนวณคะแนนเอง

```python
def p_word(w, counts):
    return (counts[w] + 1) / (sum(counts.values()) + V)    # คำที่ไม่มี Counter ให้ค่า 0
def score(msg, counts, prior):
    s = prior
    for w in msg.split():
        s *= p_word(w, counts)
    return s
msg = "win rice game"
a, b = score(msg, c_sport, 0.5), score(msg, c_food, 0.5)
print(f"sport={a:.6f}  food={b:.6f}  P(sport)={a/(a+b):.3f}")
```

ผลลัพธ์ที่ควรได้

```text
sport=0.001365  food=0.000683  P(sport)=0.667
```

มีคำว่า rice ปนอยู่ แต่ win กับ game มีน้ำหนักรวมมากกว่า จึงยังเป็นกีฬา

### ตัวอย่างที่ 3 ใช้ scikit-learn แล้วได้ค่าเดียวกัน

```python
model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1))
model.fit(sport + food, ["sport"] * 2 + ["food"] * 2)
print("classes:", ", ".join(model.classes_))
print("P:", model.predict_proba([msg]).round(3))
```

ผลลัพธ์ที่ควรได้

```text
classes: food, sport
P: [[0.333 0.667]]
```

## ขั้นที่ 3 — โจทย์ฝึกเติมโค้ด (30 นาที · ทำเป็นคู่ · ห้ามเปิด AI)

เติมช่อง `___` ให้ครบแล้วรัน ตัวตรวจจะบอกทันทีว่าถูกหรือไม่ ถ้ายังมี `___` เหลืออยู่ Python จะแจ้ง error เช่น `NameError` หรือ `SyntaxError` ซึ่งเป็นเรื่องปกติ ให้เติมช่องว่างแล้วรันใหม่

#### ข้อ 1 นับคำ (★)

ข้อความฝึก: สแปม 2 ข้อความ ปกติ 2 ข้อความ หา V

```python
spam = ["big sale today", "sale code free"]
ham  = ["lab report today", "read the report"]
cs = Counter(" ".join(spam).split())
ch = Counter(" ".join(ham).split())
ans1 = len(set(cs) ___ set(___))
check("1", ans1)
```

> คำตอบเป็นจำนวนเต็ม

#### ข้อ 2 ปรับเรียบ (★★)

P(sale ∣ สแปม)

```python
ans2 = (cs["sale"] + ___) / (sum(cs.values()) + ___)
check("2", ans2)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 4 ตำแหน่ง

#### ข้อ 3 คำที่ไม่เคยเห็นในคลาส (★★)

P(sale ∣ ปกติ)

```python
ans3 = (___ + 1) / (sum(___.values()) + ans1)
check("3", ans3)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 4 ตำแหน่ง

#### ข้อ 4 ความน่าจะเป็นของข้อความ (★★★)

หา P(สแปม ∣ "sale today") เมื่อ prior เท่ากันคลาสละ 0.5

```python
def p(w, c): return (c[w] + 1) / (sum(c.values()) + ans1)
s = 0.5 * p("sale", cs) * ___
h = 0.5 * p("sale", ch) * ___
ans4 = s / (___)
check("4", ans4)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

#### ข้อ 5 Recall (★★)

TN = 40, FP = 4, FN = 6, TP = 24

```python
TN, FP, FN, TP = 40, 4, 6, 24
print("accuracy :", round((TP + TN) / (TP + TN + FP + FN), 3))
print("precision:", round(TP / (TP + FP), 3))
ans5 = TP / (___)
check("5", ans5)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

## ขั้นที่ 4 — โจทย์หลักของสัปดาห์ (20 นาที)

**RegisRERU ตอนที่ 13** ใช้ข้อความจาก[ใบงานเดิมของสัปดาห์ที่ 13](../CSC2103_Materials.md#week-13)

#### ข้อ M1 ฝึกและทำนาย ตอบจำนวนข้อความทดสอบที่ทำนายถูก

```python
Xtr = ["free prize", "claim reward", "win cash", "free offer",
       "team meeting", "project update", "class schedule", "send report"]
ytr = ["spam"] * 4 + ["normal"] * 4
Xte = ["free cash", "claim prize", "free class", "team update", "project meeting", "class report"]
yte = ["spam"] * 3 + ["normal"] * 3
nb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=___))
nb.fit(___, ___)                       # ฝึกจากชุดฝึกเท่านั้น
pred = nb.predict(___)
print(pd.DataFrame({"message": Xte, "actual": yte, "predicted": pred}).to_string(index=False))
ansM1 = (pred == np.array(yte)).sum()
check("M1", ansM1)
```

> คำตอบเป็นจำนวนเต็ม

#### ข้อ M2 Confusion matrix ตอบจำนวน TP ของสแปม

```python
cm = confusion_matrix(yte, pred, labels=[___, ___])
print(cm)
ansM2 = cm[1, 1]                             # แถวจริง spam, คอลัมน์ทำนาย spam
check("M2", ansM2)
```

> คำตอบเป็นจำนวนเต็ม

#### ข้อ M3 ความน่าจะเป็นสแปมของ “free class”

```python
prob = nb.predict_proba(["___"])[0]
print(dict(zip(nb.classes_.tolist(), prob.round(3).tolist())))
ansM3 = prob[1]
check("M3", ansM3)
```

> คำตอบเป็นตัวเลข ตัวตรวจจะเทียบที่ทศนิยม 3 ตำแหน่ง

#### ข้อ M4 เขียนตอบ

“free class” มีคำใดดึงไปฝ่ายใด ทำไมผลจึงมั่นใจไม่มาก และชุดข้อมูลนี้มีข้อจำกัดอะไร

คำตอบ: ………………………………………………………………………………………

## ขั้นที่ 5 — Prompt Lab (15 นาที · ใช้ AI ได้)

**กติกา** ใช้หลังทำขั้นที่ 3–4 เสร็จแล้วเท่านั้น · ห้ามใส่ข้อมูลส่วนบุคคล · ต้องรันโค้ดที่ AI ให้มาและตรวจกับคำตอบของตนเอง

- **รอบที่ 1 อธิบาย:** วางโค้ดของตนเองหนึ่งข้อ แล้วให้ AI อธิบายทีละบรรทัด ตรวจว่าอธิบายถูกหรือไม่
- **รอบที่ 2 ตรวจ:** ให้ AI หาจุดผิดในคำตอบหรือคำอธิบายของข้อ M ที่ไม่มั่นใจที่สุด
- **รอบที่ 3 ต่อยอด:** ใช้ prompt นี้ (ปรับได้)

```text
ช่วยแต่งข้อความสมมติภาษาอังกฤษสั้น ๆ 10 ข้อความ (สแปม 5 ปกติ 5)
ที่น่าจะทำให้แบบจำลองของฉันสับสน ห้ามใช้ข้อมูลบุคคลจริง
ให้ป้ายจริงมาด้วย ฉันจะทดสอบเองแล้ววิเคราะห์ข้อที่ผิด
```

**ตาราง AI Log (บังคับกรอก)**

| รอบ | เครื่องมือ AI / รุ่น | Prompt (สรุป) | ผลที่ได้ | ตรวจสอบอย่างไร | ถูก/ผิด และสิ่งที่แก้ |
| :---: | --- | --- | --- | --- | --- |
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

## ขั้นที่ 6 — แลกตรวจ ตอบคำถาม และส่งงาน (10 นาที)

แลก Notebook กับคู่ข้าง ๆ เลือก Runtime → Restart and run all แล้วดูว่าผ่านทุกข้อหรือไม่ จากนั้นตอบคำถามท้ายการทดลอง

1. ถ้าตั้ง alpha เกือบเป็น 0 จะเกิดอะไรกับข้อความที่มีคำไม่เคยเห็นในคลาส

   คำตอบ: ………………………………………………
2. ตัวกรองนี้ควรเน้น precision หรือ recall ถ้าอีเมลสำคัญห้ามหาย

   คำตอบ: ………………………………………………

---

## เงื่อนไขชิ้นงานที่ต้องส่ง (Deliverables)

- [ ] ไฟล์ `รหัสนักศึกษา_W13.ipynb` ที่รันผ่านตั้งแต่ต้นจนจบ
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

<sub>CSC2103 · สัปดาห์ที่ 13 · คณะเทคโนโลยีสารสนเทศ มหาวิทยาลัยราชภัฏร้อยเอ็ด</sub>
