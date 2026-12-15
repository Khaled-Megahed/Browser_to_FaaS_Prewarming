// محرك المهام التلقائي (v2_auto): تعريفات المهام الـ 5، شروط الإنجاز الحتمية، مهلة 1500ms، ومنع التكرار.
// دوال نقية بلا DOM، تعمل في المتصفح وفي Node للاختبار.

export const PROTOCOL_VERSION = 'v2_auto';
export const GRACE_DELAY_MS = 1500;

export const TASK_DEFS = [
  {
    num: 1,
    id: 'T1_catalog_add',
    text: 'تخيّل أنك تريد كتاباً تقرؤه في عطلة نهاية الأسبوع. تصفّح قسم «الكتب» (أو اختر تصنيفاً)، افتح كتاباً يعجبك، وأضفه للسلة.',
    triggerSummary: 'fn-catalog + fn-cart(add)',
  },
  {
    num: 2,
    id: 'T2_search_reviews_add',
    text: 'استخدم خانة البحث في الأعلى للبحث عن موضوع يثير فضولك (مثل: تاريخ أو برمجة أو علوم)، ثم افتح كتاباً واضغط على «آراء القرّاء» وأضفه للسلة.',
    triggerSummary: 'fn-search + fn-reviews + fn-cart(add)',
  },
  {
    num: 3,
    id: 'T3_compare_books_add',
    text: 'اقترب عيد ميلاد صديق لك. افتح كتابين مختلفين على الأقل للمقارنة بينهما، ثم أضف اختيارك للسلة.',
    triggerSummary: '>=2 distinct fn-book + fn-cart(add)',
  },
  {
    num: 4,
    id: 'T4_checkout_invoice',
    text: 'افتح السلة (عدّل الكمية أو احذف إن أردت)، ثم اضغط «إتمام الطلب» واملأ النموذج التجريبي وأكّد الطلب لمشاهدة الفاتورة.',
    triggerSummary: 'fn-checkout + fn-invoice',
  },
  {
    num: 5,
    id: 'T5_browse_abandon',
    text: 'تجوّل في الرئيسية، افتح أي كتاب يلفت انتباهك وتفحّصه دون إضافته للسلة، ثم تراجع وعُد إلى الرئيسية أو قسم «الكتب».',
    triggerSummary: 'fn-book then back-out to fn-home or fn-catalog (no fn-cart required)',
  },
];

export const TASK_BY_NUM = Object.fromEntries(TASK_DEFS.map(t => [t.num, t]));

export function taskDef(num) {
  return TASK_BY_NUM[num] || null;
}

export function taskSubSteps(taskNum, progress = {}) {
  switch (taskNum) {
    case 1:
      return [
        { label: 'تصفّح الكتب', done: !!progress.sawCatalog },
        { label: 'أضف للسلة', done: !!progress.addedCart },
      ];
    case 2:
      return [
        { label: 'البحث', done: !!progress.sawSearch },
        { label: 'آراء القرّاء', done: !!progress.sawReviews },
        { label: 'أضف للسلة', done: !!progress.addedCart },
      ];
    case 3: {
      const n = Math.min(2, (progress.books || []).length);
      return [
        { label: `كتابين مختلفين (${n}/2)`, done: n >= 2 },
        { label: 'أضف للسلة', done: !!progress.addedCart },
      ];
    }
    case 4:
      return [
        { label: 'إتمام الطلب', done: !!progress.sawCheckout },
        { label: 'تأكيد الطلب', done: !!progress.sawInvoice },
      ];
    case 5:
      return [
        { label: 'افتح كتاباً', done: !!progress.inspectedBook },
        { label: 'عُد للرئيسية أو الكتب', done: false },
      ];
    default:
      return [];
  }
}

export function emptyTaskProgress() {
  return {
    sawCatalog: false,
    sawSearch: false,
    sawReviews: false,
    sawCheckout: false,
    sawInvoice: false,
    addedCart: false,
    inspectedBook: false,
    books: [],
  };
}

export function isModeratorSkipKey(e, activeTagName = '') {
  if (!e) return false;
  const tag = String(activeTagName || e.target?.tagName || '').toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return false;
  return !!(e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey && e.key === 'ArrowRight');
}

// يحدّث تقدم المهمة عند وقوع نداء دالة فعلي ويُرجع true عند تحقق شرط إنجازها الحتمي.
export function applyTaskEvent(taskNum, progress, ev = {}) {
  const fn = ev.fn || '';
  const act = ev.act || ev.params?.action || (ev.params?.create ? 'create' : '');
  const bookId = ev.bookId || ev.params?.id || '';

  if (fn === 'fn-catalog') progress.sawCatalog = true;
  if (fn === 'fn-search') progress.sawSearch = true;
  if (fn === 'fn-reviews') progress.sawReviews = true;
  if (fn === 'fn-checkout') progress.sawCheckout = true;
  if (fn === 'fn-invoice') progress.sawInvoice = true;
  if (fn === 'fn-cart' && act === 'add') progress.addedCart = true;
  if (fn === 'fn-book') {
    progress.inspectedBook = true;
    const key = bookId ? String(bookId) : `book#${progress.books.length + 1}`;
    if (!progress.books.includes(key)) progress.books.push(key);
  }

  switch (taskNum) {
    case 1:
      return progress.sawCatalog && progress.addedCart;
    case 2:
      return progress.sawSearch && progress.sawReviews && progress.addedCart;
    case 3:
      return progress.books.length >= 2 && progress.addedCart;
    case 4:
      return progress.sawCheckout && progress.sawInvoice;
    case 5:
      return progress.inspectedBook && (fn === 'fn-home' || fn === 'fn-catalog');
    default:
      return false;
  }
}

// وحدة تحكم مستقلة في انتقال المهام مع مهلة 1500ms ومنع الإطلاق المزدوج وتخطي المشرف.
export function createTaskController({
  order = [1, 2, 3, 4, 5],
  taskIdx = 0,
  progress = null,
  graceMs = GRACE_DELAY_MS,
  schedule = (fn, ms) => setTimeout(fn, ms),
  cancelSchedule = id => clearTimeout(id),
  onTaskEnd = () => {},
  onTaskStart = () => {},
  onFinish = () => {},
  onStateChange = () => {},
} = {}) {
  let idx = taskIdx;
  let prog = progress ? { ...emptyTaskProgress(), ...progress, books: [...(progress.books || [])] } : emptyTaskProgress();
  let locked = false;
  let finished = idx >= order.length;
  let bannerState = null; // null | { kind: 'done' | 'skip', final: boolean, taskNum, taskId, taskIndex }
  let timer = null;

  const snapshot = () => ({
    order: [...order],
    taskIdx: idx,
    taskNum: order[idx] ?? null,
    task: order[idx] ? taskDef(order[idx]) : null,
    progress: { ...prog, books: [...prog.books] },
    locked,
    finished,
    bannerState,
  });

  function complete(reason) {
    if (locked || finished || idx >= order.length) return false;
    locked = true;
    const taskNum = order[idx];
    const def = taskDef(taskNum);
    const isFinal = idx + 1 >= order.length;
    const extra = {
      task: taskNum,
      task_index: idx,
      task_id: def ? def.id : `T${taskNum}`,
      reason,
    };
    if (taskNum === 5) extra.abandoned_clean = prog.addedCart ? 0 : 1;

    bannerState = {
      kind: reason === 'moderator_skip' ? 'skip' : 'done',
      final: isFinal,
      taskNum,
      taskId: extra.task_id,
      taskIndex: idx,
    };

    onTaskEnd(extra);
    onStateChange(snapshot());

    timer = schedule(() => {
      timer = null;
      bannerState = null;
      if (isFinal) {
        finished = true;
        locked = false;
        onStateChange(snapshot());
        onFinish();
        return;
      }
      idx++;
      prog = emptyTaskProgress();
      locked = false;
      const nextNum = order[idx];
      const nextDef = taskDef(nextNum);
      onTaskStart({
        task: nextNum,
        task_index: idx,
        task_id: nextDef ? nextDef.id : `T${nextNum}`,
      });
      onStateChange(snapshot());
    }, graceMs);

    return true;
  }

  return {
    getState: snapshot,
    onFnCall(ev) {
      if (locked || finished || idx >= order.length) return false;
      const taskNum = order[idx];
      const met = applyTaskEvent(taskNum, prog, ev);
      if (met) return complete('auto');
      onStateChange(snapshot());
      return false;
    },
    skip() {
      return complete('moderator_skip');
    },
    destroy() {
      if (timer !== null) { cancelSchedule(timer); timer = null; }
    },
  };
}
