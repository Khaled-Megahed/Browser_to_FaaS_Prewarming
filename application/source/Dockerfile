FROM node:22-alpine

WORKDIR /app

# نسخ ملفات التشغيل الأساسية فقط (tools/serve.js يعمل دون أي حزم خارجية)
COPY package.json ./
COPY public ./public
COPY tools/serve.js ./tools/serve.js

# مجلد البيانات الدائم مع أذونات مناسبة للأحجام (Volumes)
RUN mkdir -p /data && chmod 777 /data

ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=3000 \
    DATA_DIR=/data \
    TRUST_PROXY=1

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 3000) + '/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "tools/serve.js"]
