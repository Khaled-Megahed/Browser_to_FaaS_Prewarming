# دليل النشر عن بُعد واستلام البيانات (مكتبة الورّاق — `v3_remote_realistic`)

يوضح هذا الدليل طريقتين مضمونتين لنشر تطبيق الدراسة للوصول العام عبر HTTPS بدون فقدان البيانات:
1. **الخيار أ — Railway (المُوصى به 24/7):** استضافة مستمرة مع قرص دائم (`/data`).
2. **الخيار ب — Docker محلي + Cloudflare Tunnel (`cloudflared`):** تشغيل مجاني وسريع من جهازك مع حفظ البيانات مباشرة على قرصك.

---

## الخيار أ: النشر على Railway مع Volume دائم (المُوصى به 24/7)

### 1. تأكد قبل الرفع إلى GitHub أن ملفات البيانات والأسرار مستبعدة
من مجلد `bookstore/` في PowerShell:
```powershell
git status --short data/ .env
```
يجب ألا يظهر أي ملف `.jsonl` أو `.env` في نتائج التتبع (`.gitignore` يستبعد `data/`، `data/*.jsonl`، `data/_deleted/`، `out/`، `.env`، و`*.zip`).

### 2. إنشاء الخدمة على Railway وتفعيل القرص الدائم
1. ادفع المستودع إلى GitHub ثم أنشئ مشروعاً جديداً على **Railway** (`Deploy from GitHub repo`) وحدد مجلد المشروع (أو الجذر إن كان `bookstore/` هو الجذر).
2. سيتعرف Railway على `Dockerfile` تلقائياً.
3. أضف **Persistent Volume** للخدمة واجعل نقطة التركيب (**Mount Path**):
   ```text
   /data
   ```
4. في تبويب **Variables** أضف المتغيرات التالية (انسخها كما هي مع توليد `ADMIN_TOKEN` عشوائي قوي من جهازك):
   - أنشئ رمزاً عشوائياً في PowerShell:
     ```powershell
     node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
     ```
   - عيّن في Railway Variables:
     ```env
     HOST=0.0.0.0
     DATA_DIR=/data
     TRUST_PROXY=1
     RAILWAY_RUN_UID=0
     ADMIN_TOKEN=<الصق_الرمز_العشوائي_المولّد_هنا>
     ```
   > **أذونات الحجم الدائم على Railway (`/data`):** لا يستخدم `Dockerfile` تعليمة `USER` غير جذرية (ويضبط `chmod 777 /data`)، وإضافة `RAILWAY_RUN_UID=0` إلى Variables تضمن أن يكون مجلد `/data` المربوط على Railway قابلاً للكتابة دائماً حتى يعيد `/health` الرمز `200` وليس `503`.
   > **لا تضبط `PORT` يدوياً** ما لم يطلبه Railway — الخادم يقرأ متغير `PORT` المحقون من Railway تلقائياً.

5. من تبويب **Settings → Networking** اضغط **Generate Domain** لتحصل على رابط HTTPS عام مثل `https://your-app.up.railway.app`.
6. تحقّق من عمل الخادم قبل إرسال الرابط للمشاركين:
   ```powershell
   curl.exe -s https://your-app.up.railway.app/health
   # المتوقع: {"ok":true,"uptime_s":...}
   ```

### 3. سحب الجلسات من Railway وتشغيل التصدير والتدقيق (Windows PowerShell)
استبدل `<URL>` برابطك و`<TOKEN>` برمز `ADMIN_TOKEN`:

```powershell
$env:REMOTE_URL = "https://your-app.up.railway.app"
$env:ADMIN_TOKEN = "<الصق_الرمز_العشوائي_هنا>"

# 1. تنزيل الأرشيف المضغوط (التوكن عبر الهيدر فقط، لا عبر الرابط)
curl.exe -fL -H "Authorization: Bearer $env:ADMIN_TOKEN" "$env:REMOTE_URL/api/admin/export" -o remote_sessions.zip

# 2. فك الضغط إلى مجلد منفصل (بدون لمس data/ المحلية الخاصة بـ P01-P07)
New-Item -ItemType Directory -Force -Path remote_data | Out-Null
Expand-Archive -Path remote_sessions.zip -DestinationPath remote_data -Force

# 3. التدقيق والتصدير إلى out_remote/
node tools/audit_sessions.js --data remote_data
node tools/export.js --data remote_data --out out_remote
node tools/eval_rule_baseline.js --data remote_data --out out_remote
```

---

## الخيار ب: Docker محلي + Cloudflare Quick Tunnel (`cloudflared`)

مناسب إن أردت بقاء كافة ملفات `.jsonl` على قرص جهازك مباشرة بدون رفع سحابي:

1. ابنِ الصورة وشغّل الحاوية مع ربط مجلد محلي بـ`/data` **ودون تعيين `ADMIN_TOKEN`** (فيُعطَّل التصدير عبر الإنترنت طالما ملفاتك معك محلياً):
   ```powershell
   docker build -t bookstore-study .
   New-Item -ItemType Directory -Force -Path .\remote_local_data | Out-Null
   docker run --rm -p 127.0.0.1:3000:3000 `
     -e HOST=0.0.0.0 -e PORT=3000 -e DATA_DIR=/data -e TRUST_PROXY=1 `
     -v "${PWD}\remote_local_data:/data" bookstore-study
   ```
2. في نافذة PowerShell أخرى، أنشئ نفق HTTPS عام:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:3000
   ```
3. شارك رابط `https://*.trycloudflare.com` الظاهر، وبعد الانتهاء شغّل:
   ```powershell
   node tools/audit_sessions.js --data remote_local_data
   node tools/export.js --data remote_local_data --out out_remote
   ```

> [!WARNING]
> **تحذير أمني بخصوص `TRUST_PROXY=1`:** لا تفعّل `TRUST_PROXY=1` إلا إذا كان التطبيق خلف وكيل عكسي موثوق (مثل **Railway** أو **Cloudflare Tunnel**) يعيد كتابة ترويستَي `CF-Connecting-IP` و`X-Forwarded-For`. تعريض الخادم مباشرةً للإنترنت مع `TRUST_PROXY=1` يسمح بتزييف عنوان IP وتجاوز حدود المعدّل.
