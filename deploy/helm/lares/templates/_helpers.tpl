{{- define "lares.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "lares.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := include "lares.name" . -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "lares.labels" -}}
app.kubernetes.io/name: {{ include "lares.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/part-of: lares
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- end -}}

{{- define "lares.selectorLabels" -}}
app.kubernetes.io/name: {{ include "lares.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "lares.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "lares.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{- define "lares.image" -}}
{{- $repository := required "image.repository is required" .Values.image.repository -}}
{{- if .Values.image.digest -}}
{{- printf "%s@%s" $repository .Values.image.digest -}}
{{- else -}}
{{- printf "%s:%s" $repository (default .Chart.AppVersion .Values.image.tag) -}}
{{- end -}}
{{- end -}}

{{- define "lares.secretName" -}}
{{- required "existingSecret is required: create the Secret, then set existingSecret" .Values.existingSecret -}}
{{- end -}}

{{- define "lares.env" -}}
{{- $secret := include "lares.secretName" . -}}
- name: LARES_DATABASE_URL
  valueFrom:
    secretKeyRef:
      name: {{ $secret }}
      key: {{ required "existingSecretKeys.databaseUrl is required" .Values.existingSecretKeys.databaseUrl }}
- name: LARES_AUTH_SECRET
  valueFrom:
    secretKeyRef:
      name: {{ $secret }}
      key: {{ required "existingSecretKeys.authSecret is required" .Values.existingSecretKeys.authSecret }}
{{- if .Values.existingSecretKeys.modelApiKey }}
- name: LARES_MODEL_API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ $secret }}
      key: {{ .Values.existingSecretKeys.modelApiKey }}
{{- end }}
{{- with .Values.env }}
{{ toYaml . }}
{{- end }}
{{- end -}}

{{- define "lares.probes" -}}
{{- $probes := .Values.probes -}}
livenessProbe:
  httpGet:
    path: {{ required "probes.liveness.path is required" $probes.liveness.path }}
    port: http
  initialDelaySeconds: {{ $probes.liveness.initialDelaySeconds }}
  periodSeconds: {{ $probes.liveness.periodSeconds }}
  timeoutSeconds: {{ $probes.liveness.timeoutSeconds }}
  failureThreshold: {{ $probes.liveness.failureThreshold }}
readinessProbe:
  httpGet:
    path: {{ required "probes.readiness.path is required" $probes.readiness.path }}
    port: http
  initialDelaySeconds: {{ $probes.readiness.initialDelaySeconds }}
  periodSeconds: {{ $probes.readiness.periodSeconds }}
  timeoutSeconds: {{ $probes.readiness.timeoutSeconds }}
  failureThreshold: {{ $probes.readiness.failureThreshold }}
startupProbe:
  httpGet:
    path: {{ required "probes.startup.path is required" $probes.startup.path }}
    port: http
  periodSeconds: {{ $probes.startup.periodSeconds }}
  timeoutSeconds: {{ $probes.startup.timeoutSeconds }}
  failureThreshold: {{ $probes.startup.failureThreshold }}
  successThreshold: {{ $probes.startup.successThreshold }}
{{- end -}}
