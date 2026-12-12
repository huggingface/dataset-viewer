# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

{{- define "containerRows" -}}
- name: "{{ include "name" . }}-rows"
  image: {{ include "services.rows.image" . }}
  imagePullPolicy: {{ .Values.images.pullPolicy }}
  env:
  {{ include "envAssets" . | nindent 2 }}
  {{ include "envCachedAssets" . | nindent 2 }}
  {{ include "envS3" . | nindent 2 }}
  {{ include "envCloudfront" . | nindent 2 }}
  {{ include "envCache" . | nindent 2 }}
  {{ include "envParquetMetadata" . | nindent 2 }}
  {{ include "envQueue" . | nindent 2 }}
  {{ include "envSecrets" . | nindent 2 }}
  {{ include "envCommon" . | nindent 2 }}
  {{ include "envHf" . | nindent 2 }}
  {{ include "envLog" . | nindent 2 }}
  {{ include "envNumba" . | nindent 2 }}
  - name: HF_HOME
    value: "/tmp/hf"
    # ^ensure the temporary files are created in /tmp, which is writable
  # service
  - name: API_MAX_AGE_LONG
    value: {{ .Values.rows.maxAgeLong | quote }}
  - name: API_MAX_AGE_SHORT
    value: {{ .Values.rows.maxAgeShort | quote }}
  # prometheus
  - name: PROMETHEUS_MULTIPROC_DIR
    value:  {{ .Values.rows.prometheusMultiprocDirectory | quote }}
  # uvicorn
  - name: API_UVICORN_HOSTNAME
    value: {{ .Values.rows.uvicornHostname | quote }}
  - name: API_UVICORN_NUM_WORKERS
    value: {{ .Values.rows.uvicornNumWorkers | quote }}
  - name: API_UVICORN_PORT
    value: {{ .Values.rows.uvicornPort | quote }}
  - name: ROWS_INDEX_MAX_ARROW_DATA_IN_MEMORY
    value: {{ .Values.rowsIndex.maxArrowDataInMemory | quote }}
  - name: ROWS_INDEX_MAX_CONCURRENT_QUERIES
    value: {{ .Values.rowsIndex.maxConcurrentQueries | quote }}
  - name: ROWS_INDEX_MAX_ARROW_DATA_PER_WORKER
    value: {{ .Values.rowsIndex.maxArrowDataPerWorker | quote }}
  # mimalloc, the default Arrow memory pool, keeps the freed pages of the large tables: each uvicorn worker held 4 to
  # 6 GiB between requests. The system allocator gives them back.
  - name: ARROW_DEFAULT_MEMORY_POOL
    value: "system"
  # glibc gives each thread of a worker its own arena (15 Python threads, 7 tokio threads), and keeps their freed pages:
  # a worker still held 6.5 GiB between requests. 2 arenas keep a third of it, for the same CPU time.
  - name: MALLOC_ARENA_MAX
    value: "2"
  volumeMounts:
    {{ include "datasetsServer.csi.volumeMount" . | nindent 2 }}
  {{ include "volumeMountParquetMetadataRO" . | nindent 2 }}
  securityContext:
    allowPrivilegeEscalation: false
  readinessProbe:
    failureThreshold: 30
    periodSeconds: 5
    httpGet:
      path: /healthcheck
      port: {{ .Values.rows.uvicornPort }}
  livenessProbe:
    failureThreshold: 30
    periodSeconds: 5
    httpGet:
      path: /healthcheck
      port: {{ .Values.rows.uvicornPort }}
  ports:
  - containerPort: {{ .Values.rows.uvicornPort }}
    name: http
    protocol: TCP
  resources:
    {{ toYaml .Values.rows.resources | nindent 4 }}
{{- end -}}
