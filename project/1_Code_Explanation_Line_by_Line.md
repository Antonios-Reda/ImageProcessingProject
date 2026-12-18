# 1) شرح كل سطر في البروجيكت (Line-by-Line Explanation)

الملف ده بيشرح كل كود موجود في `DIP_Project.ipynb` بالترتيب (Cell بعد Cell).
الشرح بالمصري البسيط، والمصطلحات التقنية بالإنجليزي زي ما هي في السكاشن.

> **قبل ما نبدأ – 3 أفكار لازم تتفهم:**
> 1. الصورة (Grayscale) هي **مصفوفة NumPy** أرقامها من `0` (أسود) لـ `255` (أبيض)، نوعها `uint8`.
> 2. **Point operation**: كل بيكسل بيتغير لوحده (`s = T(r)`). **Spatial filter**: البيكسل بيتغير حسب جيرانه (kernel/mask بيعدّي على الصورة).
> 3. أي نتيجة لازم تفضل بين `0` و `255` فبنستخدم **Clipping** (`np.clip`).

## الفهرس
| الجزء | المحتوى |
|---|---|
| [Part 0](#part-0--setup-والـ-helpers) | الـ imports + دوال العرض |
| [Part 1](#part-1--الصور-والـ-3-أنواع-عمليات) | تحميل الصور + point/local/global |
| [Part 2](#part-2--point-operations) | Negative / Brightness / Contrast / Threshold / Gamma / Log |
| [Part 3](#part-3--smoothing-filters) | Noise + Mean / Gaussian / Median + المقارنة |
| [Part 4](#part-4--sharpening-filters) | Derivatives + Laplacian + Sobel + Pipeline |
| [Part 5](#part-5--الـ-gui) | الـ GUI كامل |

---

## Part 0 — Setup والـ Helpers

### Cell: الـ imports
```python
%matplotlib inline
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
from skimage import data

print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("Matplotlib:", plt.matplotlib.__version__)
print("ipywidgets:", widgets.__version__)
print("Environment ready!")
```
| السطر | الشرح |
|---|---|
| `%matplotlib inline` | أمر Jupyter بيخلي الرسومات تظهر **جوه النوتبوك** تحت الخلية. |
| `import os` | للتعامل مع الملفات والمجلدات (فحص وجود ملف، عمل فولدر `output`). |
| `import cv2` | مكتبة **OpenCV**: فيها الفلاتر الجاهزة (`blur`, `GaussianBlur`, `medianBlur`, `Laplacian`, `Sobel`, `filter2D`...). |
| `import numpy as np` | التعامل مع الصورة كمصفوفة أرقام وعمل العمليات الحسابية عليها. |
| `import matplotlib.pyplot as plt` | رسم الصور والـ histograms. |
| `import ipywidgets as widgets` | عناصر الـ GUI: زراير، sliders، قوائم. |
| `from IPython.display import display, clear_output` | `display` بيعرض الـ GUI، و`clear_output` بيمسح الرسم القديم قبل ما نرسم الجديد. |
| `from skimage import data` | مكتبة scikit-image فيها صور جاهزة (`camera`, `coins`, `moon`). |
| `print(... __version__)` (4 أسطر) | بتطبع نسخة كل مكتبة للتأكد إنها اتثبتت. |
| `print("Environment ready!")` | رسالة نجاح. |

### Cell: دوال العرض
```python
def show_pair(img1, img2, title1="Original (Before)", title2="Processed (After)"):
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1); plt.imshow(img1, cmap="gray", vmin=0, vmax=255); plt.title(title1); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(img2, cmap="gray", vmin=0, vmax=255); plt.title(title2); plt.axis("off")
    plt.tight_layout()
    plt.show()
```
| السطر | الشرح |
|---|---|
| `def show_pair(...)` | دالة بتاخد صورتين وعنوانين وتعرضهم **جنب بعض** (Before / After). العناوين ليها قيم افتراضية. |
| `plt.figure(figsize=(9, 4))` | بتعمل لوحة رسم عرضها 9 وارتفاعها 4 إنش. |
| `plt.subplot(1, 2, 1)` | تقسيم اللوحة صف واحد × عمودين، ونشتغل في **الأول** (الشمال). |
| `plt.imshow(img1, cmap="gray", vmin=0, vmax=255)` | عرض الصورة بدرجات الرمادي. `vmin/vmax` بيثبّتوا المقياس 0–255 عشان Matplotlib ما يعملش تمدد تلقائي يخدعنا في اللمعان. |
| `plt.title(title1)` | عنوان الصورة (مطلوب في المشروع: Label all figures). |
| `plt.axis("off")` | إخفاء الأرقام اللي على المحاور (للصور بس). |
| السطر التاني (`subplot(1,2,2)`) | نفس الكلام للصورة اليمين. |
| `plt.tight_layout()` | ترتيب المسافات عشان العناوين ما تتداخلش. |
| `plt.show()` | عرض الرسمة. |

```python
def show_with_hist(img1, img2, title1="Original (Before)", title2="Processed (After)"):
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for col, (image, title) in enumerate([(img1, title1), (img2, title2)]):
        ax[0, col].imshow(image, cmap="gray", vmin=0, vmax=255)
        ax[0, col].set_title(title)
        ax[0, col].axis("off")
        ax[1, col].hist(image.ravel(), bins=256, range=(0, 256), color="gray")
        ax[1, col].set_title("Histogram: " + title)
        ax[1, col].set_xlabel("Gray level (0-255)")
        ax[1, col].set_ylabel("Frequency (number of pixels)")
        ax[1, col].set_xlim([0, 255])
    plt.tight_layout()
    plt.show()

print("Helper functions defined.")
```
| السطر | الشرح |
|---|---|
| `plt.subplots(2, 2, ...)` | شبكة 2×2: الصف الأول للصور، التاني للـ histograms. `ax` مصفوفة محاور. |
| `for col, (image, title) in enumerate([...])` | لوب على (قبل، بعد). `col` = 0 أو 1 رقم العمود. |
| `ax[0, col].imshow/set_title/axis` | رسم الصورة في الصف الأول. |
| `image.ravel()` | تحويل المصفوفة 2D لقائمة واحدة طويلة من الأرقام (الـ histogram مش بيهتم بمكان البيكسل). |
| `ax[1, col].hist(..., bins=256, range=(0,256))` | رسم الـ histogram: 256 عمود (كل مستوى رمادي عمود). |
| `set_xlabel / set_ylabel` | تسمية المحاور: X = مستوى الرمادي، Y = عدد البيكسلات. |
| `set_xlim([0,255])` | تثبيت محور X من 0 لـ 255. |
| باقي الأسطر | `tight_layout` و`show` زي اللي فوق، وآخر `print` مجرد تأكيد. |

---

## Part 1 — الصور والـ 3 أنواع عمليات

### Cell: تحميل الصور
```python
camera = data.camera()
coins = data.coins()
moon = data.moon()

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, image, title in zip(ax, [camera, coins, moon],
                           ["Camera photograph", "Coins photograph", "Moon photograph"]):
    a.imshow(image, cmap="gray", vmin=0, vmax=255)
    a.set_title(f"{title}\nshape = {image.shape}")
    a.axis("off")
plt.tight_layout()
plt.show()
```
| السطر | الشرح |
|---|---|
| `camera = data.camera()` | صورة المصور (512×512). مناسبة للـ point operations والـ smoothing. |
| `coins = data.coins()` | صورة العملات (حدودها واضحة) → للـ thresholding والـ Sobel. |
| `moon = data.moon()` | صورة القمر (مش حادة) → للـ sharpening. |
| `fig, ax = plt.subplots(1, 3, ...)` | 3 محاور جنب بعض. |
| `for a, image, title in zip(ax, [...], [...])` | `zip` بيربط كل محور بصورته وعنوانها، ونلف عليهم مع بعض. |
| `a.set_title(f"{title}\nshape = {image.shape}")` | العنوان + أبعاد الصورة (f-string، و`\n` سطر جديد). |
| باقي الأسطر | `imshow` / `axis("off")` / `tight_layout` / `show` زي ما اتشرحوا. |

### Cell: Point vs Local vs Global
```python
point_op = 255 - camera
local_op = cv2.blur(camera, (5, 5))
global_op = cv2.equalizeHist(camera)
```
| السطر | الشرح |
|---|---|
| `255 - camera` | **Point**: كل بيكسل بيتحول لوحده (negative). |
| `cv2.blur(camera, (5, 5))` | **Local**: كل بيكسل = متوسط الجيران في نافذة 5×5. |
| `cv2.equalizeHist(camera)` | **Global**: بيستخدم histogram الصورة كلها عشان يوزع الإضاءة. |
| بقية الخلية | رسم 4 صور جنب بعض بنفس لوب الـ `zip` اللي فوق. |

---

## Part 2 — Point Operations

### Task 2.1 — Negative
```python
def negative(img):
    return 255 - img

neg = negative(camera)
show_pair(camera, neg, "Original", "Negative  (s = 255 - r)")
print("Pixel 35 ->", 255 - 35, "| Black 0 ->", 255 - 0, "| White 255 ->", 255 - 255)
```
| السطر | الشرح |
|---|---|
| `def negative(img)` | دالة بتاخد صورة. |
| `return 255 - img` | المعادلة `s = 255 − r`. NumPy بيطرح من **كل** بيكسل مرة واحدة. مفيش overflow لأن الناتج دايماً في 0–255. |
| `neg = negative(camera)` | تطبيق الدالة. |
| `show_pair(...)` | عرض قبل/بعد. |
| `print(...)` | مثال يدوي: 35→220، الأسود 0→255، الأبيض 255→0. |

### Task 2.2 — Brightness
```python
def adjust_brightness(img, c):
    return np.clip(img.astype(np.int16) + c, 0, 255).astype(np.uint8)

pixels = np.array([20, 100, 240])
print("Original :", pixels)
print("Add 40   :", np.clip(pixels + 40, 0, 255), "  <- 240+40=280 is clipped to 255")
print("Subtract :", np.clip(pixels - 40, 0, 255), "  <- 20-40=-20 is clipped to 0")

lighter = adjust_brightness(camera, 50)
darker = adjust_brightness(camera, -50)
```
| السطر | الشرح |
|---|---|
| `img.astype(np.int16)` | نحوّل لـ int16 **قبل الجمع**، لأن `uint8` لو جمعنا 250+10 بيلف ويبقى 4 بدل 260 (wrap-around). |
| `+ c` | المعادلة `s = r + C`. |
| `np.clip(..., 0, 255)` | **Clipping**: أي رقم أكبر من 255 يبقى 255، وأي رقم أقل من 0 يبقى 0. |
| `.astype(np.uint8)` | نرجّع النوع 8-bit عشان الصورة تتعرض صح. |
| `pixels = np.array([20,100,240])` | 3 بيكسلات لتجربة الـ clipping على الورق. |
| `print(...)` الثلاثة | بتثبت إن 280→255 و -20→0. |
| `lighter / darker` | `C = +50` يفتّح و`C = -50` يغمّق. |
| لوب الرسم | 3 صور (الأصلية / أفتح / أغمق). |

### Task 2.3 — Contrast Stretching
```python
def contrast_stretch(img, clip_percent=0):
    low, high = np.percentile(img, (clip_percent, 100 - clip_percent))
    if high <= low:
        return img.copy()
    out = (img.astype(np.float32) - low) * 255.0 / (high - low)
    return np.clip(out, 0, 255).astype(np.uint8)

low_contrast = (camera.astype(np.float32) * 0.4 + 60).astype(np.uint8)
stretched = contrast_stretch(low_contrast)

show_with_hist(low_contrast, stretched, "Low-contrast input", "After contrast stretching")
print("Before  min/max:", low_contrast.min(), low_contrast.max())
print("After   min/max:", stretched.min(), stretched.max())
```
| السطر | الشرح |
|---|---|
| `clip_percent=0` | نسبة البيكسلات اللي هنتجاهلها من كل طرف. `0` = min/max عادي زي السكشن. |
| `np.percentile(img, (p, 100-p))` | بيرجّع أقل قيمة (`low`) وأعلى قيمة (`high`) بعد تجاهل `p%` من الطرفين. لو `p=0` يبقى min و max. |
| `if high <= low: return img.copy()` | لو الصورة كلها لون واحد مفيش حاجة تتمدد (وبنمنع القسمة على صفر). |
| `(img - low) * 255 / (high - low)` | المعادلة: بنزحّح `low` على الصفر ونضرب عشان `high` يوصل 255. بنستخدم float32 عشان الكسور. |
| `np.clip(...)` | القيم اللي برا المدى (بسبب الـ percentile) تتقص. |
| `low_contrast = camera*0.4 + 60` | بنصنع صورة **ضعيفة التباين** (القيم محصورة تقريباً 60–160) عشان التأثير يبان. |
| `stretched = contrast_stretch(low_contrast)` | تطبيق التمدد. |
| `show_with_hist(...)` | عرض الصورتين + الـ histograms (هتلاقي الـ histogram اتعرّض). |
| `print(min/max)` | قبل: ≈60–162، بعد: 0–255. |

### Task 2.4 — Thresholding
```python
def threshold(img, t):
    return np.where(img > t, 255, 0).astype(np.uint8)

fig, ax = plt.subplots(1, 4, figsize=(14, 4))
ax[0].imshow(coins, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Coins: Original"); ax[0].axis("off")
for a, t in zip(ax[1:], [80, 120, 180]):
    result = threshold(coins, t)
    a.imshow(result, cmap="gray", vmin=0, vmax=255)
    a.set_title(f"T = {t}  (white = {100 * np.mean(result == 255):.0f}%)")
    a.axis("off")
```
| السطر | الشرح |
|---|---|
| `np.where(img > t, 255, 0)` | "لو البيكسل أكبر من `t` خليه 255 (أبيض) وإلا 0 (أسود)" على الصورة كلها. |
| `ax[0].imshow(coins...)` | أول محور بيعرض الأصلية. |
| `for a, t in zip(ax[1:], [80,120,180])` | 3 قيم threshold على 3 محاور. |
| `np.mean(result == 255)` | نسبة البيكسلات البيضاء (True=1) → × 100 لنسبة مئوية، وبتظهر في العنوان. |

### Task 2.5 — Gamma
```python
def gamma_correction(img, gamma):
    normalized = img.astype(np.float32) / 255.0
    return np.clip(255.0 * normalized ** gamma, 0, 255).astype(np.uint8)
```
| السطر | الشرح |
|---|---|
| `/ 255.0` | تحويل القيم لمدى 0–1 (لأن الأس بيشتغل صح على المدى ده). |
| `normalized ** gamma` | الأس: `gamma<1` يرفع القيم الغامقة (يفتّح)، `gamma>1` يخفضها (يغمّق). |
| `255.0 * ...` | رجّعنا للمدى 0–255. |
| `np.clip + astype` | أمان + رجوع لـ uint8. |

```python
fig, ax = plt.subplots(1, 4, figsize=(14, 4))
for a, g in zip(ax, [None, 0.5, 1.0, 2.0]):
    image = camera if g is None else gamma_correction(camera, g)
    a.imshow(image, cmap="gray", vmin=0, vmax=255)
    a.set_title("Original" if g is None else f"gamma = {g}")
    a.axis("off")
```
`None` معناها الصورة الأصلية، والباقي 0.5 (يفتّح)، 1.0 (مفيش تغيير)، 2.0 (يغمّق).

### Task 2.6 — Log
```python
def log_transform(img):
    c = 255.0 / np.log(1 + 255)
    return np.clip(c * np.log(1 + img.astype(np.float32)), 0, 255).astype(np.uint8)

dark_img = (camera.astype(np.float32) * 0.3).astype(np.uint8)
show_with_hist(dark_img, log_transform(dark_img), "Dark image", "After log transform")
```
| السطر | الشرح |
|---|---|
| `c = 255 / log(256)` | ثابت التطبيع عشان أكبر قيمة (255) تفضل 255. |
| `np.log(1 + r)` | الـ `1+` عشان `log(0)` مش معرّف. اللوغاريتم بيفرد القيم الصغيرة (الغامقة) ويضغط الكبيرة. |
| `dark_img = camera * 0.3` | صورة غامقة صناعية لتجربة التأثير. |
| `show_with_hist` | قبل/بعد + histogram. |

### Task 2.7 — مقارنة كل الـ point operations
```python
point_results = {"Original": camera, "Negative": negative(camera), "Brightness +50": ..., ...}
fig, ax = plt.subplots(2, 4, figsize=(15, 8))
for a, (name, image) in zip(ax.ravel(), point_results.items()):
    ...
ax.ravel()[-1].axis("off")
```
| السطر | الشرح |
|---|---|
| `point_results = {...}` | Dictionary: الاسم → الصورة الناتجة. 7 صور. |
| `ax.ravel()` | تحويل شبكة 2×4 لقائمة 8 محاور. |
| `point_results.items()` | بيرجّع (الاسم، الصورة) فنرسمهم. |
| `ax.ravel()[-1].axis("off")` | المحور الثامن فاضي (عندنا 7 صور بس) فبنخفيه. |

---

## Part 3 — Smoothing Filters

### Task 3.1 — Convolution باليد
```python
patch = np.array([[10, 10, 100, 10, 10]] * 5, dtype=np.float32)
kernel = np.ones((3, 3), np.float32) / 9
manual = round(float(np.sum(patch[1:4, 1:4] * kernel)), 2)
opencv_result = cv2.filter2D(patch, -1, kernel, borderType=cv2.BORDER_REPLICATE)[2, 2]
```
| السطر | الشرح |
|---|---|
| `[[10,10,100,10,10]] * 5` | بنكرر الصف 5 مرات = مصفوفة 5×5 فيها خط أبيض رأسي (100) على خلفية غامقة (10). |
| `np.ones((3,3))/9` | kernel الـ Mean: 9 أوزان كل واحد 1/9. |
| `patch[1:4, 1:4]` | الجيران الـ 3×3 حوالين البيكسل اللي في النص (صفوف/أعمدة 1،2،3). |
| `* kernel` ثم `np.sum` | نضرب كل بيكسل في وزنه ونجمع = **الـ convolution** يدوياً. النتيجة 40. |
| `cv2.filter2D(patch, -1, kernel, ...)` | نفس العملية بـ OpenCV على الصورة كلها. `-1` = نفس نوع البيانات. `BORDER_REPLICATE` = الحدود تتعامل بتكرار آخر بيكسل. |
| `[2, 2]` | نقرأ نتيجة البيكسل اللي في النص عشان نقارنها. |
| `print` | بيثبت إن القيمتين متساويتين (40) وإن الخط الأبيض 100 اتوزع على جيرانه. |

### Task 3.2 — إضافة Noise
```python
def add_salt_pepper(img, amount=0.05, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out
```
| السطر | الشرح |
|---|---|
| `amount` | نسبة البيكسلات التالفة (0.05 = 5%). |
| `default_rng(seed)` | مولّد أرقام عشوائية بـ seed ثابت → نفس الضوضاء كل مرة (نتائج قابلة للتكرار). |
| `out = img.copy()` | ننسخ الصورة عشان ما نبوّظش الأصلية. |
| `r = rng.random(img.shape[:2])` | رقم عشوائي من 0 لـ 1 لكل بيكسل (الارتفاع×العرض فقط، من غير القنوات). |
| `out[r < amount/2] = 0` | نص النسبة تبقى **pepper** (أسود). |
| `out[(r >= amount/2) & (r < amount)] = 255` | النص التاني **salt** (أبيض). |

```python
def add_gaussian_noise(img, sigma=20, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
```
| السطر | الشرح |
|---|---|
| `rng.normal(0, sigma, img.shape)` | ضوضاء بتوزيع جاوس: متوسطها 0 وانحرافها `sigma`، بنفس شكل الصورة. |
| `img.astype(float32) + noise` | نضيفها لكل بيكسل (float عشان القيم السالبة والكسور). |
| `np.clip(...).astype(uint8)` | نرجّع لـ 0–255. |

```python
clean = camera
noisy_sp = add_salt_pepper(clean, 0.08)
noisy_gauss = add_gaussian_noise(clean, 25)
```
`clean` هي المرجع (للمقارنة بعدين)، والاتنين التانيين نسختين بضوضاء. باقي الخلية رسم 3 صور بعناوين.

### Task 3.3 — Mean filter
```python
def mean_filter(img, k=5):
    return cv2.blur(img, (k, k))
show_pair(noisy_gauss, mean_filter(noisy_gauss, 5), "Gaussian noise", "Mean filter 5x5")
```
`cv2.blur` = متوسط كل جيران `k×k`. `k` = حجم الـ kernel (كل ما يكبر، الـ blur يزيد). خلية التانية بتعرض `None, 3, 7, 15`:
`image = clean if k is None else mean_filter(clean, k)` → أول صورة هي الأصلية والباقي بأحجام مختلفة.

### Task 3.4 — Gaussian filter
```python
def gaussian_filter(img, k=5, sigma=0):
    return cv2.GaussianBlur(img, (k, k), sigma)
print("Gaussian kernel 5x5 (1-D weights):", cv2.getGaussianKernel(5, 0).ravel().round(3))
```
| السطر | الشرح |
|---|---|
| `cv2.GaussianBlur(img, (k,k), sigma)` | Blur بأوزان جرس (الأقرب أهم). `sigma=0` يعني OpenCV يحسبها من حجم الـ kernel. |
| `cv2.getGaussianKernel(5, 0)` | بيرجّع الأوزان الأحادية البعد: `[0.062 0.25 0.375 0.25 0.062]` (النص أكبر وزن). |
| `.ravel().round(3)` | نحوّلها لقائمة ونقرّب 3 أرقام عشان الطباعة. |

### Task 3.5 — Median filter
```python
def median_filter(img, k=5):
    return cv2.medianBlur(img, k)

window = np.array([52, 55, 61, 59, 255, 63, 58, 60, 57])
print("Sorted values:", np.sort(window), "-> median =", np.median(window), "(the outlier 255 disappears)")
```
| السطر | الشرح |
|---|---|
| `cv2.medianBlur(img, k)` | كل بيكسل = **الوسيط** (القيمة اللي في نص الجيران بعد الترتيب). `k` لازم يكون فردي. |
| `window` | 9 جيران فيهم قيمة شاذة 255 (ملح). |
| `np.sort` / `np.median` | الترتيب والوسيط = 59، يعني الـ 255 اختفت. |

### Task 3.6 — مقارنة رقمية
```python
def mse(ref, test):
    return np.mean((ref.astype(np.float32) - test.astype(np.float32)) ** 2)

def psnr(ref, test):
    m = mse(ref, test)
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)
```
| السطر | الشرح |
|---|---|
| `mse` | متوسط مربع الفرق بين الصورة النظيفة والنتيجة. **أقل = أفضل**. (float عشان طرح uint8 يلف). |
| `psnr` | `10·log10(255²/MSE)` بالـ dB. **أعلى = أفضل**. لو MSE=0 (صورتين متطابقتين) نرجّع 99 بدل القسمة على صفر. |

```python
for noise_name, noisy in [("Salt & Pepper", noisy_sp), ("Gaussian noise", noisy_gauss)]:
    results = {"Noisy (no filter)": noisy, "Mean 5x5": ..., "Gaussian 5x5": ..., "Median 5x5": ...}
    print(f"{'Method':<20}{'MSE':>10}{'PSNR (dB)':>12}")
    for name, result in results.items():
        print(f"{name:<20}{mse(clean, result):>10.1f}{psnr(clean, result):>12.2f}")
    ...
```
| السطر | الشرح |
|---|---|
| اللوب الخارجي | نجرّب على نوعين ضوضاء. |
| `results` | الصورة المشوشة + نتيجة كل فلتر. |
| `{name:<20}` / `{...:>10.1f}` | تنسيق الجدول: محاذاة يسار بعرض 20، ويمين بعرض 10 برقم عشري واحد. |
| الرسم | 4 صور مع PSNR في العنوان و`plt.suptitle` بنوع الضوضاء. |

النتيجة: **Median** أحسن في Salt&Pepper، **Gaussian** أحسن في Gaussian noise.

---

## Part 4 — Sharpening Filters

### Task 4.1 — Derivatives 1-D
```python
strip = np.array([5, 5, 4, 3, 2, 1, 0, 0, 6, 0, 0, 7])
print("1st Derivative  :", np.diff(strip))
print("2nd Derivative  :", np.diff(strip, n=2))
```
`np.diff` بيطرح كل عنصر من اللي بعده = المشتقة الأولى `f(x+1)−f(x)`. `n=2` بيعملها مرتين = المشتقة الثانية. الإشارة فيها: منطقة ثابتة، ramp، نقطة معزولة (6)، وحافة (step).

### Task 4.2 — Laplacian
```python
MASK_4 = np.array([[ 0, -1,  0],
                   [-1,  5, -1],
                   [ 0, -1,  0]], np.float32)
MASK_8 = np.array([[-1, -1, -1],
                   [-1,  9, -1],
                   [-1, -1, -1]], np.float32)
```
الـ masks المركّبة (composite): مجموع أوزانها = 1 (عشان المناطق الثابتة ما تتغيرش). `MASK_4` = (original − Laplacian 4-neighbour)، و`MASK_8` بتدخل الجيران القُطر كمان فتأثيرها أقوى.

```python
def laplacian_sharpen(img, mode="two"):
    f = img.astype(np.float32)
    if mode == "two":
        lap = cv2.Laplacian(img, cv2.CV_64F)
        out = f - lap
    elif mode == "c4":
        out = cv2.filter2D(f, -1, MASK_4)
    else:
        out = cv2.filter2D(f, -1, MASK_8)
    return np.clip(out, 0, 255).astype(np.uint8)
```
| السطر | الشرح |
|---|---|
| `f = img.astype(np.float32)` | نسخة float للحساب بدون overflow. |
| `mode == "two"` | **خطوتين**: الأول Laplacian ثم نطرحه من الأصلية `g = f − ∇²f`. |
| `cv2.Laplacian(img, cv2.CV_64F)` | `CV_64F` عشان نحتفظ بالقيم **السالبة** (uint8 مش بيقدر). |
| `out = f - lap` | الطرح بيعمل التحسين (الـ Laplacian لوحده مجرد edge map). |
| `mode == "c4"` / `else` | **خطوة واحدة** بـ `filter2D` بالـ composite mask (4 أو 8 جيران). |
| `np.clip + astype` | رجوع لـ 0–255 / uint8. |

```python
lap_only = np.clip(np.abs(cv2.Laplacian(moon, cv2.CV_64F)) * 4, 0, 255).astype(np.uint8)
```
بناخد القيمة المطلقة ونضرب ×4 **للعرض فقط** عشان الـ edge map يبان (أصلاً قيمه صغيرة). بقية الخلية رسم 4 صور.

**حساب يدوي (Task-trial):**
```python
neigh = np.array([[ 50,  50,  50],
                  [ 50,  80, 100],
                  [100, 100, 100]])
lap_value = neigh[0, 1] + neigh[1, 0] + neigh[1, 2] + neigh[2, 1] - 4 * neigh[1, 1]
print("(a) Laplacian response  :", lap_value)
print("(b) Sharpened f - lap   :", neigh[1, 1] - lap_value)
print("(c) Composite (centre 5):", 5 * neigh[1, 1] - (neigh[0, 1] + neigh[1, 0] + neigh[1, 2] + neigh[2, 1]))
```
| السطر | الشرح |
|---|---|
| `neigh[0,1]` ، `[1,0]` ، `[1,2]` ، `[2,1]` | الجيران الأربعة: فوق، شمال، يمين، تحت. |
| `- 4 * neigh[1,1]` | ناقص 4× البيكسل اللي في النص (80). |
| (a) | 50+50+100+100−320 = **−20**. |
| (b) | 80 − (−20) = **100**. |
| (c) | 5·80 − 300 = **100** → نفس (b)، يعني الـ composite mask = الخطوتين في واحدة. |

### Task 4.3 — مقارنة الـ Laplacian
```python
variants = {"Original": moon, "Two-step (f - Lap)": laplacian_sharpen(moon, "two"), ...}
for a, (name, image) in zip(ax, variants.items()):
    score = cv2.Laplacian(image, cv2.CV_64F).var()
```
`cv2.Laplacian(...).var()` = **تباين** استجابة الـ Laplacian، وهو مقياس بسيط للحدة (كل ما زاد، تفاصيل أكتر / حواف أقوى). بنكتبه في عنوان كل صورة.

### Task 4.4 — Sobel
```python
D2 = np.array([[20, 20, 80],
               [20, 50, 80],
               [20, 20, 80]])
gx_hand = (D2[0, 2] + 2 * D2[1, 2] + D2[2, 2]) - (D2[0, 0] + 2 * D2[1, 0] + D2[2, 0])
gy_hand = (D2[2, 0] + 2 * D2[2, 1] + D2[2, 2]) - (D2[0, 0] + 2 * D2[0, 1] + D2[0, 2])
```
| السطر | الشرح |
|---|---|
| `gx_hand` | Sobel الأفقي: (عمود يمين بأوزان 1-2-1) − (عمود شمال بأوزان 1-2-1) = (80+160+80) − (20+40+20) = **240**. |
| `gy_hand` | Sobel الرأسي: (صف تحت) − (صف فوق) = 140 − 140 = **0**. |
| `abs(gx)+abs(gy)` | الـ magnitude = 240 → حافة **رأسية**. |

```python
def sobel_edges(img, mode="mag"):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    if mode == "gx":
        result = np.abs(gx)
    elif mode == "gy":
        result = np.abs(gy)
    else:
        result = np.abs(gx) + np.abs(gy)
    return np.clip(result, 0, 255).astype(np.uint8)
```
| السطر | الشرح |
|---|---|
| `cv2.Sobel(img, CV_64F, 1, 0, ksize=3)` | `1,0` = اشتقاق في اتجاه x → بيطلّع **الحواف الرأسية**. `ksize=3` يعني mask 3×3. |
| `cv2.Sobel(img, CV_64F, 0, 1, ...)` | اشتقاق في y → **الحواف الأفقية**. |
| `np.abs` | القيمة المطلقة لأن الاشتقاق ممكن يطلع سالب (نزول من فاتح لغامق). |
| `abs(gx)+abs(gy)` | تقريب سريع لـ magnitude (بدل الجذر التربيعي). |
| `np.clip` | تقصير على 255. |

### Task 4.5 — Sobel Sharpening
```python
def sobel_sharpen(img, alpha=1.0):
    edges = sobel_edges(img, "mag").astype(np.float32)
    return np.clip(img.astype(np.float32) + alpha * edges, 0, 255).astype(np.uint8)
```
بنجيب الحواف وبنضيفها للأصلية بقوة `alpha`: `g = f + α·edges`. `alpha=0` = من غير تغيير.

### Task 4.7 — Combined Pipeline
```python
def combined_pipeline(img):
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    sharpened = cv2.filter2D(blurred.astype(np.float32), -1, MASK_4)
    sharpened = np.clip(sharpened, 0, 255)
    out = 255.0 * (sharpened / 255.0) ** 0.7
    return np.clip(out, 0, 255).astype(np.uint8)
```
| السطر | الشرح |
|---|---|
| `GaussianBlur(img,(3,3),0)` | **Step 1**: تنعيم خفيف يقلل الضوضاء (لأن الـ sharpening بيكبّرها). |
| `filter2D(..., MASK_4)` | **Step 2**: sharpening بالـ composite mask. |
| `np.clip(sharpened, 0, 255)` | لازم قبل الأس، لأن رفع رقم سالب لأس كسري يطلع NaN. |
| `255 * (x/255) ** 0.7` | **Step 3**: Gamma = 0.7 يفتّح التفاصيل. |

```python
noisy_camera = add_gaussian_noise(camera, 10)
direct = laplacian_sharpen(noisy_camera, "c4")
pipeline = combined_pipeline(noisy_camera)
```
نقارن: sharpen على طول (الضوضاء بتزيد) مقابل الـ pipeline (blur الأول).

---

## Part 5 — الـ GUI

### Cell: الـ Registry
```python
CATEGORIES = {"Point Operations": [...], "Smoothing Filters": [...], "Sharpening Filters": [...], "Combined Pipeline": [...]}
OP_PARAMS = {"Negative": [], "Brightness": ["c"], ...}
INFO = {"Negative": "<b>s = 255 - r.</b> ...", ...}
```
| المتغير | الشرح |
|---|---|
| `CATEGORIES` | Dictionary: اسم الفئة → قائمة العمليات اللي فيها (بتملى قائمة Operation). |
| `OP_PARAMS` | كل عملية محتاجة أنهي sliders (مفاتيح بتشاور على قاموس `params`). مثلاً Gaussian محتاجة `ksize` و`sigma`. القائمة الفاضية = من غير sliders. |
| `INFO` | شرح قصير بـ HTML بيظهر تحت النتيجة (جزء الـ Analysis). |
| `print(len(sum(CATEGORIES.values(), [])), ...)` | `sum(..., [])` بيدمج القوائم كلها في قائمة واحدة، نعدّها = 13 عملية. |

### Cell: الـ Widgets
```python
style = {"description_width": "150px"}
wide = widgets.Layout(width="520px")
```
`style` بيوسّع مكان اسم كل عنصر عشان النص ما يتقصش، و`wide` عرض موحد للعناصر.

| العنصر | الشرح |
|---|---|
| `sample_dd = widgets.Dropdown(options=[...], value="camera", ...)` | قائمة اختيار الصورة النموذجية. |
| `upload = widgets.FileUpload(accept="image/*", multiple=False, ...)` | زرار رفع صورة من الجهاز (صور فقط، ملف واحد). |
| `path_txt`, `path_btn` | مربع نص لكتابة مسار صورة + زرار تحميلها. |
| `gray_cb = widgets.Checkbox(value=True, ...)` | تحويل لـ grayscale (مفعّل افتراضياً زي السكاشن). |
| `noise_dd`, `noise_sl` | اختيار نوع الضوضاء وقوتها (لتجربة الـ smoothing). |
| `cat_dd`, `op_dd` | قائمة الفئة وقائمة العملية. |
| `params = {...}` | قاموس بكل الـ sliders: `c`, `clip`, `thresh`, `gamma`, `ksize` (من 3 بخطوة 2 → دايماً فردي)، `sigma`, `lap_mode`, `sobel_mode`, `alpha`. |
| `options=[("اسم يظهر", "قيمة داخلية"), ...]` | في `lap_mode` و`sobel_mode`: الأول بيظهر للمستخدم والتاني هو اللي بيوصل للكود (`"two"`, `"c4"`...). |
| `DEFAULTS = {name: w.value ...}` | نحفظ القيم الابتدائية عشان زرار Reset. |
| `hist_cb` | إظهار/إخفاء الـ histograms. |
| `compare_btn`, `save_btn`, `reset_btn` | الزراير الثلاثة (`icon` أيقونة، `button_style` لون). |
| `status`, `info_box` | مربعين HTML: الإحصائيات والشرح. |
| `output = widgets.Output()` | منطقة بيترسم فيها الشكل (بنمسحها ونرسم تاني كل مرة). |

### Cell: منطق الـ GUI
```python
state = {"source": camera, "name": "camera (sample)", "result": None, "busy": False}
```
قاموس "ذاكرة" التطبيق: الصورة الحالية، اسمها، آخر نتيجة، و`busy` علم (flag) بيمنع التحديث المتكرر لما نغيّر أكتر من widget مرة واحدة.

```python
def limit_size(img, max_side=900):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img
```
لو الصورة أكبر من 900 بكسل في أطول ضلع بنصغّرها بنفس النسبة (عشان الـ GUI يفضل سريع). `INTER_AREA` أفضل طريقة للتصغير.

```python
def set_source(img, name):
    state["source"] = limit_size(img)
    state["name"] = name
    update()
```
بتخزّن الصورة الجديدة وتحدّث الشاشة.

```python
def decode_image(raw_bytes):
    bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The file is not a valid image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
```
| السطر | الشرح |
|---|---|
| `np.frombuffer(raw_bytes, np.uint8)` | تحويل بايتات الملف المرفوع لمصفوفة. |
| `cv2.imdecode(..., IMREAD_COLOR)` | فك ضغط الصورة (jpg/png) لمصفوفة ملونة. OpenCV بيرجّعها **BGR**. |
| `if bgr is None: raise` | لو الملف مش صورة نطلع خطأ مفهوم. |
| `cvtColor(BGR2RGB)` | Matplotlib بيتوقع **RGB** فنبدّل ترتيب القنوات. |

```python
def on_sample(change):
    set_source(getattr(data, change["new"])(), f"{change['new']} (sample)")
```
`change["new"]` = الاسم المختار ("coins" مثلاً). `getattr(data, "coins")` بتجيب الدالة `data.coins` ونستدعيها `()`.

```python
def on_upload(change):
    try:
        value = upload.value
        item = list(value.values())[0] if isinstance(value, dict) else value[0]
        set_source(decode_image(bytes(item["content"])), item["name"])
    except Exception as error:
        status.value = f"<span style='color:red'>Upload failed: {error}</span>"
```
`upload.value` في ipywidgets 7 قاموس وفي 8 قائمة، فالسطر التاني بيشتغل مع الاتنين. بناخد محتوى الملف `content` ونفكّه. أي خطأ بيظهر بالأحمر في `status` بدل ما يبوّظ الـ GUI.

```python
def on_path(_):
    path = path_txt.value.strip().strip('"')
    if not os.path.isfile(path): ...
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None: ...
    set_source(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), os.path.basename(path))
```
بنشيل المسافات وعلامات التنصيص (لو اتنسخ المسار من Windows)، نتأكد الملف موجود، نقراه بـ `imread`، نحوله RGB، ونستخدم اسم الملف فقط (`basename`).

```python
def get_input_image():
    img = state["source"].copy()
    if gray_cb.value and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if noise_dd.value == "Salt & Pepper":
        img = add_salt_pepper(img, noise_sl.value * 0.3)
    elif noise_dd.value == "Gaussian Noise":
        img = add_gaussian_noise(img, noise_sl.value * 80)
    return img
```
بتجهّز "صورة الدخل": نسخة، تحويل لرمادي لو مطلوب (`ndim == 3` يعني ملونة)، وإضافة الضوضاء (القوة 0.05–1 بتتحول لنسبة حتى 30% أو sigma حتى 80).

```python
def run_op(img, op):
    p = {name: w.value for name, w in params.items()}
    if op == "Negative": return negative(img)
    ...
    raise ValueError("Unknown operation: " + op)
```
`p` = قاموس بقيم الـ sliders الحالية. بعدين سلسلة `if` بتنادي الدالة المناسبة للعملية (نفس الدوال اللي اختبرناها في Parts 2–4). ده يخلي الـ GUI والتحليل بيستخدموا **نفس الكود**.

```python
def draw_image(ax, img, title): ...
def draw_hist(ax, img, title): ...
```
`draw_image` = imshow + عنوان. `draw_hist`: لو رمادي → histogram رمادي؛ لو ملون → 3 histograms (أحمر/أخضر/أزرق) شفافية `alpha=0.5` عشان يتشافوا فوق بعض. وبيحط أسماء المحاور (Intensity / Frequency).

```python
def update(_=None):
    if state["busy"]:
        return
    op = op_dd.value
    for name, widget in params.items():
        widget.layout.display = None if name in OP_PARAMS[op] else "none"
    noise_sl.layout.display = None if noise_dd.value != "None" else "none"
    before = get_input_image()
    after = run_op(before, op)
    state["result"], state["op"] = after, op
    with output:
        clear_output(wait=True)
        rows = 2 if hist_cb.value else 1
        fig, ax = plt.subplots(rows, 2, figsize=(11, 4.6 * rows))
        ax = np.atleast_2d(ax)
        draw_image(ax[0, 0], before, "BEFORE (input)")
        draw_image(ax[0, 1], after, f"AFTER: {op}")
        if hist_cb.value:
            draw_hist(ax[1, 0], before, "Histogram: before")
            draw_hist(ax[1, 1], after, "Histogram: after")
        plt.tight_layout()
        plt.show()
    status.value = ...
    info_box.value = ...
```
| السطر | الشرح |
|---|---|
| `def update(_=None)` | الدالة الرئيسية. `_` بتستقبل الـ event من الـ widget (مش بنستخدمه). |
| `if state["busy"]: return` | لو إحنا في نص تغيير جماعي (Reset/تغيير الفئة) نتجاهل. |
| `widget.layout.display = None / "none"` | **نظهر** الـ slider لو العملية محتاجاه (`None` = الافتراضي) و**نخفيه** (`"none"`) لو لأ. |
| `noise_sl.layout.display...` | slider الضوضاء يظهر بس لما نختار نوع ضوضاء. |
| `before = get_input_image()` | الصورة قبل. |
| `after = run_op(before, op)` | الصورة بعد. |
| `state["result"] = after` | نخزّنها لزرار Save. |
| `with output:` | كل اللي بنرسمه يروح لمنطقة `output` بس. |
| `clear_output(wait=True)` | يمسح القديم **بعد** ما الجديد يجهز (من غير وميض). |
| `rows = 2 if hist_cb.value else 1` | صف واحد للصور، أو 2 لو الـ histograms مفعّلة. |
| `np.atleast_2d(ax)` | لما `rows=1` الـ `ax` بيبقى 1D، فبنحوّله 2D عشان نستخدم `ax[0,0]` في الحالتين. |
| `draw_image(... "BEFORE")` / `"AFTER"` | الصورتين **جنب بعض** (المطلوب الأساسي). |
| `status.value = ...` | سطر معلومات: اسم الصورة، الأبعاد، و min/max/mean قبل وبعد. |
| `info_box.value = ...` | مربع أزرق فيه شرح تأثير العملية. |

```python
def compare_category(_=None):
    before = get_input_image()
    ops = CATEGORIES[cat_dd.value]
    n = len(ops) + 1
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    ...
        ax = np.atleast_1d(ax).ravel()
        draw_image(ax[0], before, "BEFORE (input)")
        for a, op in zip(ax[1:], ops):
            draw_image(a, run_op(before, op), op)
        for a in ax[n:]:
            a.axis("off")
```
| السطر | الشرح |
|---|---|
| `n = len(ops) + 1` | عدد الصور = كل عمليات الفئة + الأصلية. |
| `cols = min(n, 4)` / `rows = ceil(n/cols)` | حد أقصى 4 أعمدة، والصفوف بالتقريب لفوق. |
| `np.atleast_1d(ax).ravel()` | نضمن قائمة محاور مسطّحة حتى لو في محور واحد. |
| `ax[0]` الأصلية، و`zip(ax[1:], ops)` | كل عملية في محور (بقيم الـ sliders الحالية). |
| `for a in ax[n:]: a.axis("off")` | نخفي المحاور الزيادة الفاضية. |

```python
def save_result(_=None):
    if state["result"] is None:
        return
    os.makedirs("output", exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in state["op"])
    path = os.path.join("output", f"{safe}.png")
    result = state["result"]
    cv2.imwrite(path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR) if result.ndim == 3 else result)
    status.value = ...
```
نعمل فولدر `output` (لو موجود مفيش خطأ `exist_ok`)، ونحوّل اسم العملية لاسم ملف صالح (أي حرف مش حرف/رقم يبقى `_`)، ونحفظ PNG. `cv2.imwrite` بيتوقع BGR فنحوّل من RGB لو الصورة ملونة.

```python
def reset_all(_=None):
    state["busy"] = True
    for name, widget in params.items():
        widget.value = DEFAULTS[name]
    noise_dd.value = "None"
    gray_cb.value = True
    hist_cb.value = True
    state["busy"] = False
    update()
```
نقفل التحديث (`busy=True`) وإحنا بنرجّع كل القيم، وبعدين نفتحه ونعمل `update()` **مرة واحدة** بدل ما نرسم 10 مرات.

```python
def on_category(change):
    state["busy"] = True
    op_dd.options = CATEGORIES[change["new"]]
    op_dd.value = CATEGORIES[change["new"]][0]
    state["busy"] = False
    update()
```
لما الفئة تتغير: نملى قائمة العمليات بعمليات الفئة الجديدة ونختار أول واحدة، ونحدّث.

### Cell: ربط الأحداث وتشغيل الواجهة
```python
sample_dd.observe(on_sample, names="value")
upload.observe(on_upload, names="value")
path_btn.on_click(on_path)
cat_dd.observe(on_category, names="value")
for widget in [op_dd, gray_cb, noise_dd, noise_sl, hist_cb] + list(params.values()):
    widget.observe(update, names="value")
compare_btn.on_click(compare_category)
save_btn.on_click(save_result)
reset_btn.on_click(reset_all)
```
| السطر | الشرح |
|---|---|
| `.observe(func, names="value")` | "لما **قيمة** الـ widget تتغير نادي الدالة دي". |
| `.on_click(func)` | للزراير: لما يتضغط. |
| اللوب | كل widget ليه تأثير مباشر (العملية، الـ sliders، الضوضاء...) يستدعي `update`. |

```python
def section(title, children):
    return widgets.VBox([widgets.HTML(f"<h4 style='margin:8px 0 2px'>{title}</h4>")] + children)

ui = widgets.VBox([ ...الأقسام الخمسة... status, info_box, output ])
display(ui)
update()
```
| السطر | الشرح |
|---|---|
| `section(...)` | دالة صغيرة بتعمل عنوان + عناصر القسم فوق بعض (`VBox` = ترتيب رأسي، `HBox` = أفقي). |
| `ui = widgets.VBox([...])` | الواجهة الكاملة: Load → Input options → Operation → Display & actions → status → info → النتيجة. |
| `display(ui)` | **بيعرض الواجهة** في النوتبوك. |
| `update()` | بيرسم أول نتيجة فوراً بدل ما الشاشة تبقى فاضية. |

---

## ملخص: مين بيستخدم مين؟
```
GUI (update / run_op)
  ├─ Point:     negative, adjust_brightness, contrast_stretch, threshold, gamma_correction, log_transform
  ├─ Smoothing: mean_filter (cv2.blur), gaussian_filter (cv2.GaussianBlur), median_filter (cv2.medianBlur)
  ├─ Sharpen:   laplacian_sharpen (MASK_4 / MASK_8), sobel_edges, sobel_sharpen
  ├─ Pipeline:  combined_pipeline
  └─ Noise:     add_salt_pepper, add_gaussian_noise
```
