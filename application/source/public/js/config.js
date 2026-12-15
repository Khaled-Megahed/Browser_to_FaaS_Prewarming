// إعدادات الموقع. عدّل قسم firebase فقط قبل النشر (انظر README).
export const CONFIG = {
  appVersion: '6.0.0',
  consentVersion: 'v3',
  protocolVersion: 'v2_auto',
  studyVersion: 'v3_remote_realistic',

  // بيانات الباحث الاختيارية (اتركها فارغة لعدم عرض أي معلومات شخصية على الموقع).
  researcher: {
    name: '',
    email: '',
    institution: '',
    // فقرة اختيارية تُعرض في الموافقة (مثلاً رقم موافقة أخلاقية أو إعفاء إن طلبته الجامعة). اتركها فارغة إن لم يوجد.
    ethicsNote: '',
    retention: 'تُحفظ البيانات المجهولة لأغراض البحث الأكاديمي فقط',
  },
  minHardViewportW: 768, // أقل عرض مقبول لبدء الجلسة (أصغر من ذلك = هاتف/لوحي صغير)
  minViewportW: 1024,    // العرض الموصى به (768..1023 يعرض شريطاً لطيفاً للتكبير دون حجب)

  // 'shadow': المتنبئ يسجّل فقط ولا يرسل أي طلب. 'live': يرسل طلبات prewarm فعلية.
  mode: 'shadow',
  // يُستخدم في الوضع الحي فقط. {fn} تُستبدل باسم الدالة. مثال: https://{fn}.default.example.com
  liveBase: '',

  firebase: {
    apiKey: 'PUT_API_KEY',
    authDomain: 'PUT_PROJECT_ID.firebaseapp.com',
    projectId: 'PUT_PROJECT_ID',
    appId: 'PUT_APP_ID',
  },

  sampleMs: 25,        // فاصل العينات أثناء الحركة (40 Hz)
  idleSampleMs: 500,   // فاصل العينات عند سكون المؤشر
  flushMs: 5000,       // رفع الدفعات كل 5 ثوانٍ
  maxSamplesPerChunk: 200,
  maxChunkBytes: 45000, // حد أقصى آمن لحجم الدفعة (< 64 KiB لـ sendBeacon)
  freePhaseMs: 120000, // مدة التصفح الحر الاختياري بعد المهام (0 لإلغائه)
  horizonMs: 5000,     // أفق الـlabel (يُستخدم في التصدير)

  // تقدير زمن البداية الباردة لكل دالة (ms). استبدله بالقيم المقاسة من تجربتك على Knative.
  coldStartMs: {
    'fn-home': 1800, 'fn-catalog': 2000, 'fn-search': 2400, 'fn-book': 1900,
    'fn-reviews': 1900, 'fn-cart': 1800, 'fn-checkout': 2100, 'fn-invoice': 2500,
  },
  keepAliveMs: 90000,  // عمر الـpod الخامل في Knative (60s window + 30s grace)

  predictor: {
    threshold: 0.5,
    deltaMs: 300,      // هامش الموعد النهائي
    marginMs: 5000,    // لا إطلاق قبل (keepAlive - margin)
    maxWarm: 2,        // الميزانية: أقصى عدد دوال دافئة معاً
    weights: { approach: 0.4, closeness: 0.35, dwell: 0.2, scroll: 0.05 },
  },
};
export const FUNCTIONS = ['fn-home','fn-catalog','fn-search','fn-book','fn-reviews','fn-cart','fn-checkout','fn-invoice'];
