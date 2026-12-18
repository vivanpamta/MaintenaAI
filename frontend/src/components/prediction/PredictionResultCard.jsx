import { Activity, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  LoadingState,
  StatusBadge,
} from "../ui";

export function PredictionResultCard({
  result,
  submitting,
  machinesById,
  referenceMeta,
}) {
  const isFailure = result?.prediction === "Failure" || result?.predicted_label === 1;
  const probPct = result ? Math.min(100, Math.max(0, result.failure_probability * 100)) : 0;
  const thresholdPct = result
    ? Math.min(100, Math.max(0, result.threshold_used * 100))
    : null;

  const linkedMachine =
    result?.machine_id != null ? machinesById.get(result.machine_id) || null : null;

  return (
    <Card className="lg:col-span-5 flex flex-col">
      <CardHeader>
        <div>
          <CardTitle>Prediction Output</CardTitle>
          <CardDescription>
            {referenceMeta
              ? `${referenceMeta.model_name} · Threshold ${formatPercent(referenceMeta.classification_threshold, 1)}`
              : "Probability, label, and threshold comparison"}
          </CardDescription>
        </div>
        {result && (
          <StatusBadge variant={isFailure ? "failure" : "healthy"}>
            {result.prediction}
          </StatusBadge>
        )}
      </CardHeader>

      <CardContent className="flex-1 space-y-5">
        {submitting && !result ? (
          <LoadingState message="Evaluating sensor readings..." />
        ) : !result ? (
          <EmptyState
            icon={Activity}
            title="Ready for prediction"
            description="Enter valid operating readings for all six sensor inputs and run a prediction to view failure probability and interpretation."
          />
        ) : (
          <>
            {submitting && (
              <div className="rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-800 font-medium">
                Evaluating updated sensor readings...
              </div>
            )}

            <div
              className={`rounded-xl border p-4 ${
                isFailure
                  ? "border-rose-200 bg-rose-50/60"
                  : "border-emerald-200 bg-emerald-50/60"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-600">
                    Estimated Failure Probability
                  </p>
                  <p className="mt-1 text-3xl font-semibold text-slate-900 tabular-nums">
                    {formatPercent(result.failure_probability, 1)}
                  </p>
                </div>
                <div
                  className={`w-10 h-10 rounded-lg flex items-center justify-center shrink-0 ${
                    isFailure
                      ? "bg-rose-100 text-rose-600"
                      : "bg-emerald-100 text-emerald-600"
                  }`}
                >
                  {isFailure ? (
                    <AlertTriangle className="w-5 h-5" aria-hidden="true" />
                  ) : (
                    <CheckCircle2 className="w-5 h-5" aria-hidden="true" />
                  )}
                </div>
              </div>

              <div className="mt-4">
                <div className="relative h-2.5 w-full rounded-full bg-slate-200 overflow-visible">
                  <div
                    className={`h-full rounded-full transition-all ${
                      isFailure ? "bg-rose-500" : "bg-emerald-500"
                    }`}
                    style={{ width: `${probPct}%` }}
                  />
                  {thresholdPct !== null && (
                    <div
                      className="absolute -top-1 w-0.5 h-4.5 bg-slate-800"
                      style={{ left: `${thresholdPct}%` }}
                      title={`Decision threshold: ${formatPercent(result.threshold_used, 1)}`}
                    />
                  )}
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-600">
                  <span>0%</span>
                  <span>Decision threshold: {formatPercent(result.threshold_used, 1)}</span>
                  <span>100%</span>
                </div>
              </div>
            </div>

            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5">
                <dt className="text-xs text-slate-500">Model</dt>
                <dd className="mt-0.5 font-medium text-slate-900">{result.model_name}</dd>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5">
                <dt className="text-xs text-slate-500">Threshold Used</dt>
                <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                  {result.threshold_used} ({formatPercent(result.threshold_used, 1)})
                </dd>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5">
                <dt className="text-xs text-slate-500">Registered Machine</dt>
                <dd className="mt-0.5 font-medium text-slate-900 truncate">
                  {linkedMachine
                    ? `${linkedMachine.machine_code} — ${linkedMachine.name}`
                    : result.machine_id != null
                      ? `Machine #${result.machine_id}`
                      : "Ad-hoc input (unlinked)"}
                </dd>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5">
                <dt className="text-xs text-slate-500">Record & Timestamp</dt>
                <dd className="mt-0.5 font-medium text-slate-900 text-xs">
                  {result.prediction_id != null ? `#${result.prediction_id} · ` : ""}
                  {result.predicted_at ? formatDateTime(result.predicted_at) : "Just now"}
                </dd>
              </div>
            </dl>

            {result.engineered_features && (
              <div className="rounded-lg border border-slate-200 p-3">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Derived Pipeline Features
                </p>
                <div className="mt-2 grid grid-cols-2 gap-3 text-xs">
                  <div>
                    <span className="text-slate-500">temp_diff_k: </span>
                    <span className="font-mono font-medium text-slate-900">
                      {result.engineered_features.temp_diff_k} K
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">power_proxy_w: </span>
                    <span className="font-mono font-medium text-slate-900">
                      {Number(result.engineered_features.power_proxy_w).toLocaleString()} Nm·rpm
                    </span>
                  </div>
                </div>
              </div>
            )}

            <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Interpretation
              </p>
              <p className="text-sm text-slate-700 leading-relaxed">{result.interpretation}</p>
              <p className="pt-1 flex items-start gap-1.5 text-xs text-slate-500 border-t border-slate-200/80">
                <Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-slate-400" aria-hidden="true" />
                <span>
                  This output is an ML-based probability estimate from the submitted sensor readings, not a confirmed physical fault or hardware diagnosis.
                </span>
              </p>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
