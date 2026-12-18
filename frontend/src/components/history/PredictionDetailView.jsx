import { ArrowLeft, Info } from "lucide-react";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorState,
  LoadingState,
  StatusBadge,
} from "../ui";

export function PredictionDetailView({
  record,
  loading,
  error,
  onBack,
  onRetry,
}) {
  const isFailure = record?.predicted_label === 1;

  return (
    <div className="space-y-4">
      <div>
        <Button variant="outline" size="sm" onClick={onBack}>
          <ArrowLeft className="w-4 h-4" aria-hidden="true" />
          Back to Prediction History
        </Button>
      </div>

      <Card>
        {loading ? (
          <CardContent>
            <LoadingState message="Loading prediction record..." />
          </CardContent>
        ) : error ? (
          <CardContent>
            <ErrorState title="Could not load prediction record" message={error} onRetry={onRetry} />
          </CardContent>
        ) : !record ? null : (
          <>
            <CardHeader>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle>Prediction #{record.id}</CardTitle>
                  <StatusBadge variant={isFailure ? "failure" : "healthy"}>
                    {record.prediction}
                  </StatusBadge>
                </div>
                <CardDescription className="mt-1">
                  Evaluated on {formatDateTime(record.predicted_at)}
                </CardDescription>
              </div>
              <StatusBadge variant="info" showDot={false}>
                {record.model_name}
              </StatusBadge>
            </CardHeader>

            <CardContent className="space-y-6">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Failure Probability</p>
                  <p className="mt-1 text-2xl font-semibold text-slate-900 tabular-nums">
                    {formatPercent(record.failure_probability, 1)}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Decision Threshold</p>
                  <p className="mt-1 text-2xl font-semibold text-slate-900 tabular-nums">
                    {record.classification_threshold}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    ({formatPercent(record.classification_threshold, 1)})
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Model</p>
                  <p className="mt-1 text-base font-semibold text-slate-900">
                    {record.model_name}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">Label: {record.predicted_label}</p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Machine Association</p>
                  <p className="mt-1 text-sm font-semibold text-slate-900 truncate">
                    {record.machine_code
                      ? `${record.machine_code}${record.machine_name ? ` — ${record.machine_name}` : ""}`
                      : "Ad-hoc prediction"}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Type {record.machine_type}
                    {record.machine_id != null ? ` · ID #${record.machine_id}` : ""}
                  </p>
                </div>
              </div>

              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                  Stored Sensor Inputs (Original 6 Features)
                </h3>
                <dl className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-sm">
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Machine Type</dt>
                    <dd className="mt-0.5 font-medium text-slate-900">Type {record.machine_type}</dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Air temperature</dt>
                    <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {record.air_temperature} K
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Process temperature</dt>
                    <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {record.process_temperature} K
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Rotational speed</dt>
                    <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {record.rotational_speed} rpm
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Torque</dt>
                    <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {record.torque} Nm
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Tool wear</dt>
                    <dd className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {record.tool_wear} min
                    </dd>
                  </div>
                </dl>
              </div>

              {record.engineered_features && (
                <div className="rounded-lg border border-slate-200 p-3.5">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Engineered Features
                  </p>
                  <pre className="mt-1 text-xs text-slate-700 font-mono whitespace-pre-wrap">
                    {JSON.stringify(record.engineered_features, null, 2)}
                  </pre>
                </div>
              )}

              {record.interpretation && (
                <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Interpretation
                  </p>
                  <p className="mt-1 text-sm text-slate-700">{record.interpretation}</p>
                </div>
              )}

              <div className="rounded-lg border border-slate-200 bg-slate-50/60 px-3.5 py-2.5 text-xs text-slate-600 flex items-start gap-2">
                <Info className="w-4 h-4 mt-0.5 shrink-0 text-slate-400" aria-hidden="true" />
                <span>
                  This record represents a persisted ML-based failure prediction evaluated from the submitted sensor readings, not a confirmed physical failure or maintenance inspection result.
                </span>
              </div>
            </CardContent>
          </>
        )}
      </Card>
    </div>
  );
}
