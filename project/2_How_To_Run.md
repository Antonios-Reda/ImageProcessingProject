# 2) طريقة التشغيل والـ Commands (How to Run)

## الملفات المطلوبة
```
project/
├── DIP_Project.ipynb                    <- النوتبوك (الكود + الـ GUI)
├── requirements.txt                     <- المكتبات المطلوبة
├── 1_Code_Explanation_Line_by_Line.md   <- شرح كل سطر
├── 2_How_To_Run.md                      <- الملف ده
└── README.md
```
بعد ما تشغّل وتضغط **Save result** هيتعمل فولدر `output/` جنب النوتبوك فيه الصور المحفوظة.

---

## الطريقة 1 — تشغيل مباشر لوكال (الأسرع — من غير venv) ✅
تأكد إن Python 3.9 أو أحدث متثبت:
```bash
python --version
```
> **ملاحظة مهمة:** لو عندك أكتر من نسخة Python على الجهاز، استخدم دايماً `python -m pip` و `python -m notebook` بدل `pip` أو `jupyter` لوحدهم عشان كله يشتغل على نفس نسخة Python وميحصلش تعارض.

ادخل فولدر المشروع وشغّل الأمرين دول بالترتيب:
```powershell
cd "path\to\project"
python -m pip install -r requirements.txt
python -m notebook
```
*(هيفتح المتصفح تلقائياً، اضغط على `DIP_Project.ipynb`.)*

---

## الطريقة 2 — تثبيت المكتبات يدوي (من غير requirements)
لو ملف `requirements.txt` مش موجود في نفس الفولدر أو طلعلك خطأ فيه:
```bash
python -m pip install numpy opencv-python matplotlib scikit-image ipywidgets notebook
python -m notebook
```

---

## الطريقة 3 — Anaconda (لو عندك Anaconda متثبت)
1. حمّل وثبّت **Anaconda** من https://www.anaconda.com/download
2. افتح **Anaconda Prompt** واكتب:
```bash
cd path\to\project
conda create -n dip python=3.11 -y
conda activate dip
pip install -r requirements.txt
jupyter notebook
```

---

## الطريقة 4 — JupyterLab
```bash
python -m pip install jupyterlab
python -m jupyterlab
```

---

## الطريقة 5 — VS Code
1. ثبّت إضافتي **Python** و **Jupyter**.
2. افتح الفولدر `project` وبعدين `DIP_Project.ipynb`.
3. اختار الـ Kernel (فوق يمين) → نسخة Python اللي ثبّتّ فيها المكتبات.

---

## الطريقة 6 — Google Colab (من غير تثبيت)
1. ادخل https://colab.research.google.com → **File → Upload notebook** → اختار `DIP_Project.ipynb`.
2. أول خلية جديدة شغّل فيها: `!pip install -q opencv-python-headless scikit-image ipywidgets`
3. ملاحظة: الـ Upload في Colab بيشتغل، بس لو الـ widgets ماظهرتش اكتب في خلية: `from google.colab import output; output.enable_custom_widget_manager()`.

---

## تشغيل النوتبوك
1. من القائمة: **Kernel → Restart & Run All** (أو **Run → Run All Cells**).
2. أو شغّل الخلايا واحدة واحدة بـ `Shift + Enter` **بالترتيب** (مهم! الخلايا بتعتمد على بعض).
3. انزل لـ **Part 5** — هتلاقي الواجهة (Image Processing Studio).

## استخدام الـ GUI
| الخطوة | اعمل إيه |
|---|---|
| 1 | اختار صورة: **Sample image** أو **Upload image** أو اكتب **file path** واضغط **Load path** |
| 2 | (اختياري) اختار **Add noise** لتجربة الـ smoothing |
| 3 | اختار **Category** ثم **Operation** |
| 4 | حرّك الـ sliders → هتشوف **Before | After** يتحدّث فوراً |
| 5 | **Compare all in category** لمقارنة كل عمليات الفئة |
| 6 | **Save result** لحفظ الصورة في `output/` ، و**Reset** للرجوع للقيم الافتراضية |

## تشغيل من غير فتح المتصفح (اختياري)
تنفيذ كل الخلايا وحفظ نسخة فيها النتائج (HTML للتسليم):
```bash
python -m jupyter nbconvert --to notebook --execute DIP_Project.ipynb --output DIP_Project_executed.ipynb
python -m jupyter nbconvert --to html DIP_Project_executed.ipynb
python -m jupyter nbconvert --to pdf  DIP_Project_executed.ipynb     # يحتاج LaTeX، الأسهل HTML ثم Print to PDF
```
> الـ HTML بيعرض الصور والـ histograms. الـ GUI نفسه (widgets) بيشتغل بس جوه Jupyter.

---

## حل المشاكل الشائعة (Troubleshooting)
| المشكلة | الحل |
|---|---|
| `Could not open requirements file` | إنت واقف في فولدر غلط. اكتب `dir` (أو `ls`) للتأكد إن `requirements.txt` موجود، أو استخدم الطريقة 2 (تثبيت المكتبات يدوي). |
| `jupyter` is not recognized | شغّله باستخدام `python -m notebook` بدل `jupyter notebook` عشان يشتغل مباشرة من Python. |
| `ModuleNotFoundError: No module named 'cv2'` | `python -m pip install opencv-python` |
| `ModuleNotFoundError: ipywidgets` | `python -m pip install ipywidgets` ثم Restart Kernel |
| `No module named skimage` | `python -m pip install scikit-image` (الاسم مختلف عن الـ import) |
| الـ GUI بيظهر نص `VBox(children=...)` بدل الواجهة | الـ widgets مش متفعّلة: `python -m pip install --upgrade ipywidgets notebook` وريستارت. في VS Code اتأكد إن الـ Kernel هو نفس نسخة Python اللي ثبّتّ فيها المكتبات. |
| زرار Upload مش بيستجيب | استخدم **file path** (حط الصورة جنب النوتبوك واكتب اسمها مثلاً `test.jpg`) |
| `NameError: name 'camera' is not defined` | شغّلت خلية من غير ما تشغّل اللي قبلها. اعمل **Restart & Run All** |
| الصورة بتتعرض ألوان غريبة | OpenCV بيقرا BGR، الكود بيحوّلها RGB لوحده (`cvtColor`). ما تعرضش `cv2.imread` مباشرة في Matplotlib من غير تحويل. |
| `cv2.error` في `medianBlur` | حجم الـ kernel لازم يكون **فردي** (3, 5, 7...)؛ الـ slider بيضمن ده. |

## نصيحة للمناقشة 🎓
قبل الـ Presentation شغّل **Restart & Run All** مرة عشان تتأكد إن كل خلية شغّالة بالترتيب، وجرّب الـ GUI بصورة بتاعتك.